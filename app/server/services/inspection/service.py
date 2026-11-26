# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from string import ascii_uppercase
from threading import Lock
from typing import Any, Literal

from common.exceptions import ServiceConflictError, ServiceValidationError
from common.paths import VECTOR_DB_PATH
from repositories.agent_repository import AgentRepository
from services.agents import AgentService
from common.embedding.manifest import read_active_collection_name
from common.embedding.config import CANONICAL_EMBEDDING_CONFIG
from common.utils.logger import logger
from configurations.startup import get_server_settings
from domain.agents import AgentExecutionContext
from domain.inspection import InspectionJobPhase
from repositories.clinical_session_repository import (
    ClinicalSessionRepository,
    SessionStateConflictError,
)
from repositories.database.session import unit_of_work
from repositories.context import RepositoryContext
from repositories.values import ACTIVE_SESSION_STATUSES
from repositories.dilirank_repository import DiliRankRepository
from repositories.terminology_repository import TerminologyRepository
from repositories.drug_catalog_repository import DrugCatalogRepository
from repositories.knowledge_repository import KnowledgeRepository
from repositories.session_revision_repository import (
    SessionLineageConflictError,
    SessionRevisionRepository,
    StaleReportVersionError,
)
from services.inspection.attachment_policy import validate_upload
from repositories.session_timeline_repository import SessionTimelineRepository
from repositories.serialization.document_serializer import DocumentSerializer
from repositories.serialization.session_result_data import ProtectedMetadataError
from repositories.vectors import LanceVectorDatabase
from services.retrieval.settings import build_effective_rag_settings
from services.clinical.timeline import PatientTimelineExtractor
from services.inspection.terminology import InspectionTerminologyMixin
from services.inspection.timeline import InspectionTimelineMixin
from services.inspection.update_jobs import DataInspectionUpdateJobRunner
from services.inspection.update_config import InspectionUpdateConfigMixin
from services.inspection.revision_scaffold import InspectionRevisionScaffoldMixin
from services.inspection.revision_agent import RevisionAgentRunner
from services.runtime.jobs import JobManager

PhaseStep = tuple[InspectionJobPhase, int, int, str]
UpdateTarget = Literal["rxnav", "livertox", "terminology", "dilirank", "rag"]


###############################################################################
class DataInspectionService(
    InspectionUpdateConfigMixin,
    InspectionRevisionScaffoldMixin,
    InspectionTimelineMixin,
    InspectionTerminologyMixin,
):
    RXNAV_JOB_TYPE = "rxnav_update"
    LIVERTOX_JOB_TYPE = "livertox_update"
    DILIRANK_JOB_TYPE = "dilirank_update"
    TERMINOLOGY_JOB_TYPE = "terminology_update"
    STRUCTURED_SOURCES_JOB_TYPE = "structured_sources_update"
    RAG_JOB_TYPE = "rag_update"
    STRUCTURED_SOURCE_JOB_TYPES = frozenset(
        {RXNAV_JOB_TYPE, LIVERTOX_JOB_TYPE, TERMINOLOGY_JOB_TYPE, DILIRANK_JOB_TYPE}
    )
    STRUCTURED_SOURCES_SCOPE_KEY = "catalog:structured_sources"
    REVISION_JOB_TYPE = "session_revision"
    SESSION_TIMELINE_JOB_TYPE = "session_timeline"
    RAG_MANIFEST_FILE_NAME = "rag_index_manifest.json"
    UPDATE_PHASES: dict[UpdateTarget, list[PhaseStep]] = {
        "rxnav": [
            ("configuration_accepted", 1, 7, "Configuration accepted"),
            ("update_started", 2, 7, "Update started"),
            ("source_data_loading", 3, 7, "Downloading RxNorm Prescribable Content"),
            ("processing_extraction", 4, 7, "Parsing RxNorm concepts and relations"),
            ("persistence_indexing", 5, 7, "Reconciling and persisting terminology"),
            ("finalization", 6, 7, "Finalizing RxNorm update"),
            ("completed", 7, 7, "RxNorm update completed"),
        ],
        "terminology": [
            ("configuration_accepted", 1, 7, "Configuration accepted"),
            ("update_started", 2, 7, "Terminology enrichment started"),
            ("source_data_loading", 3, 7, "Fetching DrugCentral, ChEMBL and Swissmedic"),
            ("processing_extraction", 4, 7, "Staging concepts, aliases and products"),
            ("persistence_indexing", 5, 7, "Reconciling and persisting terminology"),
            ("finalization", 6, 7, "Rebuilding LiverTox links"),
            ("completed", 7, 7, "Terminology enrichment completed"),
        ],
        "livertox": [
            ("configuration_accepted", 1, 7, "Configuration accepted"),
            ("update_started", 2, 7, "Update started"),
            ("source_data_loading", 3, 7, "Loading archive and source metadata"),
            ("processing_extraction", 4, 7, "Extracting and processing monographs"),
            ("persistence_indexing", 5, 7, "Persisting extracted LiverTox data"),
            ("finalization", 6, 7, "Finalizing LiverTox update"),
            ("completed", 7, 7, "LiverTox update completed"),
        ],
        "dilirank": [
            ("configuration_accepted", 1, 7, "Configuration accepted"),
            ("update_started", 2, 7, "DILIrank update started"),
            ("source_data_loading", 3, 7, "Loading FDA DILIrank 2.0 source"),
            ("processing_extraction", 4, 7, "Validating and linking DILIrank records"),
            ("persistence_indexing", 5, 7, "Persisting DILIrank snapshot"),
            ("finalization", 6, 7, "Finalizing update"),
            ("completed", 7, 7, "Completed"),
        ],
        "rag": [
            ("configuration_accepted", 1, 7, "Configuration accepted"),
            ("update_started", 2, 7, "Update started"),
            ("source_data_loading", 3, 7, "Loading RAG source documents"),
            ("processing_extraction", 4, 7, "Chunking and embedding documents"),
            ("persistence_indexing", 5, 7, "Persisting embeddings and index state"),
            ("finalization", 6, 7, "Finalizing vector store update"),
            ("completed", 7, 7, "RAG embeddings update completed"),
        ],
    }

    # -------------------------------------------------------------------------
    def __init__(
        self,
        *,
        clinical_session_repository: ClinicalSessionRepository,
        drug_catalog_repository: DrugCatalogRepository,
        knowledge_repository: KnowledgeRepository,
        session_timeline_repository: SessionTimelineRepository,
        session_revision_repository: SessionRevisionRepository,
        timeline_extractor: PatientTimelineExtractor | None = None,
        jobs: JobManager,
        agent_service: AgentService | None = None,
    ) -> None:
        self.clinical_session_repository = clinical_session_repository
        self.drug_catalog_repository = drug_catalog_repository
        self.knowledge_repository = knowledge_repository
        context = getattr(self.knowledge_repository, "context", None)
        self.dilirank_repository = (
            DiliRankRepository(context)
            if isinstance(context, RepositoryContext)
            else None
        )
        self.session_timeline_repository = session_timeline_repository
        self.session_revision_repository = session_revision_repository
        revision_context = getattr(session_revision_repository, "context", None)
        self.agent_service = agent_service or (
            AgentService(AgentRepository(revision_context))
            if isinstance(revision_context, RepositoryContext)
            else AgentService()
        )
        self.timeline_extractor = timeline_extractor or PatientTimelineExtractor()
        self.jobs = jobs
        self.timeline_generation_lock = Lock()
        self.job_start_lock = Lock()
        self.timeline_generation_inflight: set[int] = set()
        self.timeline_generation_cooldown_until: dict[int, float] = {}
        self.update_job_runner = DataInspectionUpdateJobRunner(
            drug_catalog_repository=self.drug_catalog_repository,
            knowledge_repository=self.knowledge_repository,
            dilirank_repository=self.dilirank_repository,
            terminology_repository=(
                TerminologyRepository(context) if isinstance(context, RepositoryContext) else None
            ),
            jobs=self.jobs,
            report_phase_by_target=self._report_phase_by_target_for_runner,
            report_job_progress=self._report_job_progress_for_runner,
            write_rag_manifest=self._write_rag_manifest_for_runner,
        )
        self.revision_agent_runner = RevisionAgentRunner(
            clinical_session_repository=self.clinical_session_repository,
            session_revision_repository=self.session_revision_repository,
            knowledge_repository=self.knowledge_repository,
        )

    # -------------------------------------------------------------------------
    def list_sessions(
        self,
        *,
        search: str | None,
        offset: int,
        limit: int,
        statuses: Sequence[str] | None = None,
        date_field: str = "created",
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        created_before: datetime | None = None,
        sort: str | None = None,
    ) -> dict[str, Any]:
        items, total = self.clinical_session_repository.list_sessions(
            search=search,
            statuses=statuses,
            date_field=date_field,
            date_from=date_from,
            date_to=date_to,
            created_before=created_before,
            offset=offset,
            limit=limit,
            sort=sort,
        )
        return {
            "items": items,
            "total": total,
            "offset": max(int(offset), 0),
            "limit": max(int(limit), 1),
        }

    # -------------------------------------------------------------------------
    def get_session_detail(self, session_id: int) -> dict[str, Any] | None:
        return self._session_detail_with_manual_edit_history(session_id)

    # -------------------------------------------------------------------------
    def _session_detail_with_manual_edit_history(
        self, session_id: int
    ) -> dict[str, Any] | None:
        detail = self.clinical_session_repository.get_session_detail(session_id)
        if detail is None:
            return None
        enriched = dict(detail)
        enriched["manual_edit_history"] = (
            self.session_revision_repository.list_manual_report_edits(session_id)
        )
        return enriched

    # -------------------------------------------------------------------------
    def list_session_versions(self, session_id: int) -> list[dict[str, Any]]:
        return self.session_revision_repository.list_session_versions(session_id)

    # -------------------------------------------------------------------------
    def get_session_version_detail(
        self,
        session_id: int,
        *,
        version_id: int,
    ) -> dict[str, Any] | None:
        detail = self.session_revision_repository.get_session_version_detail(
            session_id,
            version_id=version_id,
        )
        if detail is None:
            return None
        detail["session"] = self._session_detail_with_manual_edit_history(session_id)
        return detail

    # -------------------------------------------------------------------------
    def list_manual_report_edits(self, session_id: int) -> list[dict[str, Any]]:
        return self.session_revision_repository.list_manual_report_edits(session_id)

    # -------------------------------------------------------------------------
    def update_session(
        self,
        session_id: int,
        *,
        report_text: str | None = None,
        edited_fields: list[str] | None = None,
        reviewer_note: str | None = None,
        edited_by: str | None = None,
        expected_version: int | None = None,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        resolved_report_text = str(report_text or "").strip() or None
        if resolved_report_text is not None:
            if expected_version is None:
                raise ServiceConflictError(
                    "The report version is required to edit a report."
                )
            updated = self._save_manual_report_edit(
                session_id,
                expected_version=expected_version,
                report_text=resolved_report_text,
                edited_fields=edited_fields,
                reviewer_note=reviewer_note,
                edited_by=edited_by,
                metadata=metadata,
            )
            if updated is None:
                return None
            return self._session_detail_with_manual_edit_history(session_id)
        try:
            updated = self.clinical_session_repository.update_session_metadata(
                session_id,
                metadata=metadata,
            )
        except ProtectedMetadataError as exc:
            raise ServiceValidationError(str(exc)) from exc
        if updated is None:
            return None
        return self._session_detail_with_manual_edit_history(session_id)

    # -------------------------------------------------------------------------
    def _save_manual_report_edit(
        self, session_id: int, **edit: Any
    ) -> dict[str, Any] | None:
        try:
            return self.session_revision_repository.update_current_report_text_with_manual_audit(
                session_id, **edit
            )
        except StaleReportVersionError as exc:
            raise ServiceConflictError(str(exc)) from exc
        except ProtectedMetadataError as exc:
            raise ServiceValidationError(str(exc)) from exc

    # -------------------------------------------------------------------------
    def manual_edit_report(
        self,
        session_id: int,
        *,
        expected_version: int,
        report_text: str,
        edited_fields: list[str] | None,
        reviewer_note: str | None,
        edited_by: str | None,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        state = self.clinical_session_repository.get_session_state(session_id)
        if state is not None and not state["has_report"]:
            raise ServiceConflictError("Only a session with a report can be edited.")
        updated = self._save_manual_report_edit(
            session_id,
            expected_version=expected_version,
            report_text=report_text,
            edited_fields=edited_fields,
            reviewer_note=reviewer_note,
            edited_by=edited_by,
            metadata=metadata,
        )
        if updated is None:
            return None
        session = self._session_detail_with_manual_edit_history(session_id)
        if session is None:
            return None
        return {"session": session, "audit": updated["audit"]}

    # -------------------------------------------------------------------------
    def list_session_attachments(self, session_id: int) -> list[dict[str, Any]]:
        return self.clinical_session_repository.list_attachments(session_id)

    # -------------------------------------------------------------------------
    def add_session_attachment(
        self,
        session_id: int,
        *,
        file_name: str,
        content: bytes,
    ) -> dict[str, Any] | None:
        version = self.session_revision_repository.get_version_record_for_session(
            session_id
        )
        if version is None:
            return None
        policy = validate_upload(file_name, content)
        return self.clinical_session_repository.add_attachment(
            session_id,
            version_id=int(version["version_id"]),
            kind=policy.kind,
            file_name=policy.file_name,
            media_type=policy.media_type,
            content=content,
        )

    # -------------------------------------------------------------------------
    def get_session_attachment_content(
        self, session_id: int, attachment_id: int
    ) -> tuple[dict[str, Any], bytes] | None:
        return self.clinical_session_repository.get_attachment_content(
            session_id, attachment_id
        )

    # -------------------------------------------------------------------------
    def delete_session_attachment(self, session_id: int, attachment_id: int) -> bool:
        return self.clinical_session_repository.delete_attachment(
            session_id, attachment_id
        )

    # -------------------------------------------------------------------------
    def delete_session(self, session_id: int) -> bool:
        state = self.clinical_session_repository.get_session_state(session_id)
        if state is not None and state["status"] in ACTIVE_SESSION_STATUSES:
            raise ServiceConflictError(
                "Cancel this analysis before deleting its session."
            )
        try:
            with unit_of_work(
                session_factory=self.clinical_session_repository.session_factory,
                immediate=True,
            ) as db_session:
                self.session_revision_repository.delete_session_revisions(
                    db_session, session_id
                )
                return self.clinical_session_repository.delete_session(
                    session_id, db_session=db_session
                )
        except (SessionLineageConflictError, SessionStateConflictError) as exc:
            raise ServiceConflictError(str(exc)) from exc

    # -------------------------------------------------------------------------
    def list_rxnav_catalog(
        self,
        *,
        search: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        items, total = self.drug_catalog_repository.list_rxnav_catalog(
            search=search,
            offset=offset,
            limit=limit,
        )
        return {
            "items": items,
            "total": total,
            "offset": max(int(offset), 0),
            "limit": max(int(limit), 1),
        }

    # -------------------------------------------------------------------------
    def get_rxnav_alias_groups(self, drug_id: int) -> dict[str, Any] | None:
        return self.drug_catalog_repository.get_rxnav_alias_groups(drug_id)

    # -------------------------------------------------------------------------
    def update_rxnav_drug_name(
        self,
        drug_id: int,
        *,
        drug_name: str,
    ) -> dict[str, Any] | None:
        return self.drug_catalog_repository.update_rxnav_drug_name(
            drug_id,
            drug_name=drug_name,
        )

    # -------------------------------------------------------------------------
    def list_livertox_catalog(
        self,
        *,
        search: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        items, total = self.knowledge_repository.list_livertox_catalog(
            search=search,
            offset=offset,
            limit=limit,
        )
        return {
            "items": items,
            "total": total,
            "offset": max(int(offset), 0),
            "limit": max(int(limit), 1),
        }

    # -------------------------------------------------------------------------
    def get_livertox_excerpt(self, drug_id: int) -> dict[str, Any] | None:
        return self.knowledge_repository.get_livertox_excerpt(drug_id)

    # -------------------------------------------------------------------------
    def list_dilirank_catalog(
        self,
        *,
        search: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        if self.dilirank_repository is None:
            raise RuntimeError("DILIrank repository is unavailable.")
        items, total = self.dilirank_repository.list_catalog(
            search=search,
            offset=offset,
            limit=limit,
        )
        return {
            "items": items,
            "total": total,
            "offset": max(int(offset), 0),
            "limit": max(int(limit), 1),
        }

    # -------------------------------------------------------------------------
    def get_dilirank_records(self, drug_id: int) -> dict[str, Any] | None:
        if self.dilirank_repository is None:
            raise RuntimeError("DILIrank repository is unavailable.")
        records = self.dilirank_repository.get_records_for_drug(drug_id)
        if not records:
            return None
        return {
            "drug_id": int(drug_id),
            "drug_name": records[0]["drug_name"],
            "records": records,
        }

    # -------------------------------------------------------------------------
    def delete_drug(self, drug_id: int) -> bool:
        return self.drug_catalog_repository.delete_drug_with_cleanup(drug_id)

    # -------------------------------------------------------------------------
    def list_rag_documents(
        self,
        *,
        search: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        serializer = DocumentSerializer(self.get_effective_rag_documents_path())
        available_paths = serializer.collect_file_paths()
        supported_paths = [
            path
            for path in available_paths
            if Path(path).suffix.lower() in serializer.SUPPORTED_EXTENSIONS
        ]
        deduplication_index = serializer.build_content_deduplication_index(
            supported_paths
        )
        vector_model_by_file: dict[str, str] = {}
        vector_model_by_path: dict[str, str] = {}
        try:
            rag_settings = build_effective_rag_settings()
            vector_db = LanceVectorDatabase(
                database_path=str(VECTOR_DB_PATH),
                collection_name=read_active_collection_name(
                    str(rag_settings.vector_collection_name)
                ),
                metric=rag_settings.vector_index_metric,
                index_type=rag_settings.vector_index_type,
                stream_batch_size=rag_settings.vector_stream_batch_size,
            )
            if vector_db.has_collection():
                for row in vector_db.read_columns(
                    [
                        "file_name",
                        "metadata",
                        "vector_model_provider",
                        "vector_model_name",
                    ]
                ):
                    file_name = str(row.get("file_name") or "")
                    relative_path = ""
                    metadata = row.get("metadata")
                    if isinstance(metadata, str):
                        try:
                            parsed_metadata = json.loads(metadata)
                        except json.JSONDecodeError:
                            parsed_metadata = {}
                        if isinstance(parsed_metadata, dict):
                            relative_path = str(
                                parsed_metadata.get("source_relative_path") or ""
                            ).strip()
                    provider = str(row.get("vector_model_provider") or "").strip()
                    model_name = str(row.get("vector_model_name") or "").strip()
                    if not file_name and not relative_path:
                        continue
                    model = ""
                    if provider and model_name:
                        model = f"{provider}:{model_name}"
                    elif model_name:
                        model = model_name
                    if not model:
                        continue
                    if file_name:
                        vector_model_by_file[file_name.casefold()] = model
                    if relative_path:
                        vector_model_by_path[relative_path.casefold()] = model
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Unable to load vector metadata for inspection listing (%s): %s",
                type(exc).__name__,
                exc,
            )
            vector_model_by_file = {}
        items: list[dict[str, Any]] = []
        for path in available_paths:
            metadata = serializer.build_listing_metadata(
                path,
                deduplication_metadata=deduplication_index.get(str(Path(path).resolve())),
            )
            items.append(
                {
                    **metadata,
                    "vector_model": vector_model_by_path.get(
                        str(metadata["source_relative_path"]).casefold()
                    )
                    or vector_model_by_file.get(
                        str(metadata["file_name"]).casefold()
                    ),
                }
            )
        items.sort(key=lambda item: str(item["path"]).casefold())
        normalized_search = (search or "").strip().casefold()
        if normalized_search:
            items = [
                item
                for item in items
                if normalized_search in str(item["file_name"]).casefold()
                or normalized_search in str(item["path"]).casefold()
                or normalized_search in str(item["extension"]).casefold()
            ]

        total = len(items)
        bounded_offset = max(int(offset), 0)
        bounded_limit = max(int(limit), 1)
        paged = items[bounded_offset : bounded_offset + bounded_limit]
        return {
            "items": paged,
            "total": total,
            "offset": bounded_offset,
            "limit": bounded_limit,
        }

    # -------------------------------------------------------------------------
    def browse_rag_directories(self, path: str | None = None) -> dict[str, Any]:
        if not get_server_settings().rag.allow_local_filesystem_access:
            raise PermissionError("Local filesystem browsing is disabled.")

        requested_path = str(path or "").strip()
        drives = self._rag_filesystem_roots()
        if not requested_path:
            return {
                "current_path": "",
                "parent_path": None,
                "items": [
                    {"name": root.name or str(root), "path": str(root), "is_dir": True}
                    for root in drives
                ],
                "drives": [str(root) for root in drives],
            }

        directory = Path(requested_path)
        if not directory.is_absolute():
            raise ValueError("RAG browse path must be absolute.")
        try:
            directory = directory.resolve(strict=True)
        except FileNotFoundError:
            raise
        except (OSError, RuntimeError) as exc:
            raise OSError("The selected folder cannot be read.") from exc
        if not directory.is_dir():
            raise NotADirectoryError("RAG browse path is not a directory.")

        try:
            entries: list[Path] = []
            for entry in directory.iterdir():
                try:
                    if entry.is_dir():
                        entries.append(entry.resolve(strict=True))
                except (FileNotFoundError, OSError, RuntimeError):
                    # A protected or concurrently removed child must not make
                    # an otherwise readable parent folder unusable.
                    continue
            entries.sort(key=lambda entry: entry.name.casefold())
        except FileNotFoundError as exc:
            raise FileNotFoundError("The selected folder was not found.") from exc
        except PermissionError as exc:
            raise PermissionError("The selected folder cannot be read.") from exc
        except (OSError, RuntimeError) as exc:
            raise OSError("The selected folder cannot be read.") from exc

        parent = directory.parent
        parent_path = None if parent == directory else str(parent)
        return {
            "current_path": str(directory),
            "parent_path": parent_path,
            "items": [
                {"name": entry.name, "path": str(entry), "is_dir": True}
                for entry in entries
            ],
            "drives": [str(root) for root in drives],
        }

    # -------------------------------------------------------------------------
    @staticmethod
    def _rag_filesystem_roots() -> list[Path]:
        if os.name == "nt":
            return [
                Path(f"{letter}:\\")
                for letter in ascii_uppercase
                if Path(f"{letter}:\\").exists()
            ]
        return [Path("/")]

    # -------------------------------------------------------------------------
    def get_rag_vector_store_summary(self) -> dict[str, Any]:
        documents_path = self.get_effective_rag_documents_path()
        rag_settings = build_effective_rag_settings()
        collection_name = read_active_collection_name(
            str(rag_settings.vector_collection_name)
        )
        vector_db = LanceVectorDatabase(
            database_path=str(VECTOR_DB_PATH),
            collection_name=collection_name,
            metric=rag_settings.vector_index_metric,
            index_type=rag_settings.vector_index_type,
            stream_batch_size=rag_settings.vector_stream_batch_size,
        )
        exists = vector_db.has_collection()
        manifest = self.read_rag_manifest()
        manifest_source = manifest.get("source")
        if not isinstance(manifest_source, dict):
            manifest_source = {}
        embedding_count = 0
        distinct_document_count = 0
        embedding_dimension: int | None = None
        if exists:
            try:
                vector_db.get_table()
                embedding_count = vector_db.count_embeddings()
                distinct_document_count = vector_db.count_distinct_documents()
                embedding_dimension = vector_db.read_embedding_dimension()
                if embedding_count > 0:
                    vector_db.ensure_vector_index()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Unable to load LanceDB inspection summary: %s", exc)
        return {
            "source_documents_path": documents_path,
            "vector_db_path": str(VECTOR_DB_PATH),
            "collection_name": collection_name,
            "collection_exists": exists,
            "embedding_count": embedding_count,
            "distinct_document_count": distinct_document_count,
            "embedding_dimension": embedding_dimension,
            "index_ready": bool(vector_db.index_ready) if exists else False,
            "configured_metric": rag_settings.vector_index_metric,
            "configured_index_type": rag_settings.vector_index_type,
            "embedding_model": CANONICAL_EMBEDDING_CONFIG.model_id,
            "embedding_revision": CANONICAL_EMBEDDING_CONFIG.revision,
            "index_status": str(manifest.get("status") or "reindex_required"),
            "embedding_fingerprint": manifest.get("embedding_fingerprint"),
            "built_at": manifest.get("built_at"),
            "physical_supported_file_count": int(
                manifest_source.get("physical_supported_file_count", 0) or 0
            ),
            "unique_ingested_document_count": int(
                manifest_source.get("unique_ingested_document_count", 0) or 0
            ),
            "duplicate_file_count": int(
                manifest_source.get("duplicate_file_count", 0) or 0
            ),
        }

    # -------------------------------------------------------------------------
    def patch_job_result(self, *, job_id: str, patch: dict[str, Any]) -> None:
        self.jobs.update_result(job_id, patch)

    # -------------------------------------------------------------------------
    def report_job_progress(
        self, *, job_id: str, progress: float, message: str
    ) -> None:
        bounded_progress = min(100.0, max(0.0, float(progress)))
        self.jobs.update_progress(job_id, bounded_progress)
        self.patch_job_result(job_id=job_id, patch={"progress_message": message})

    # -------------------------------------------------------------------------
    def report_phase(
        self,
        *,
        job_id: str,
        phase: InspectionJobPhase,
        step_index: int,
        step_count: int,
        progress: float,
        message: str,
    ) -> None:
        self.jobs.update_progress(job_id, min(100.0, max(0.0, float(progress))))
        self.patch_job_result(
            job_id=job_id,
            patch={
                "phase": phase,
                "step_index": step_index,
                "step_count": step_count,
                "progress_message": message,
            },
        )

    # -------------------------------------------------------------------------
    def report_phase_by_target(
        self,
        *,
        job_id: str,
        target: UpdateTarget,
        phase: InspectionJobPhase,
        progress: float,
        fallback_message: str,
    ) -> None:
        step = next(
            (entry for entry in self.UPDATE_PHASES[target] if entry[0] == phase),
            None,
        )
        if step is None:
            self.report_job_progress(
                job_id=job_id, progress=progress, message=fallback_message
            )
            return
        self.report_phase(
            job_id=job_id,
            phase=step[0],
            step_index=step[1],
            step_count=step[2],
            progress=progress,
            message=step[3] or fallback_message,
        )

    # -------------------------------------------------------------------------
    def _report_phase_by_target_for_runner(
        self, job_id: str, target: str, progress: int, message: str
    ) -> None:
        phase = "update_started"
        for entry in self.UPDATE_PHASES[target]:  # type: ignore[index]
            if entry[3] == message:
                phase = entry[0]
                break
        self.report_phase_by_target(
            job_id=job_id,
            target=target,  # type: ignore[arg-type]
            phase=phase,  # type: ignore[arg-type]
            progress=float(progress),
            fallback_message=message,
        )

    # -------------------------------------------------------------------------
    def _report_job_progress_for_runner(
        self,
        job_id: str,
        progress: float,
        message: str,
        extra: Any | None = None,
    ) -> None:
        _ = extra
        self.report_job_progress(job_id=job_id, progress=progress, message=message)

    # -------------------------------------------------------------------------
    def _write_rag_manifest_for_runner(
        self, report: dict[str, Any], documents_path: str
    ) -> Path:
        self.write_rag_manifest(documents_path=documents_path, summary=report)
        return self.rag_manifest_path()

    # -------------------------------------------------------------------------
    def run_rxnav_update_job(
        self, job_id: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.update_job_runner.run_rxnav_update_job(job_id, overrides)

    # -------------------------------------------------------------------------
    def run_livertox_update_job(
        self, job_id: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.update_job_runner.run_livertox_update_job(job_id, overrides)

    # -------------------------------------------------------------------------
    def run_terminology_update_job(
        self, job_id: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.update_job_runner.run_terminology_update_job(job_id, overrides)

    # -------------------------------------------------------------------------
    def run_dilirank_update_job(
        self, job_id: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.update_job_runner.run_dilirank_update_job(job_id, overrides)

    # -------------------------------------------------------------------------
    def run_structured_sources_update_job(
        self, job_id: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.update_job_runner.run_structured_sources_update_job(
            job_id, overrides
        )

    # -------------------------------------------------------------------------
    def run_rag_update_job(
        self, job_id: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        override_values = dict(overrides or {})
        if not str(override_values.get("documents_path") or "").strip():
            override_values["documents_path"] = self.get_effective_rag_documents_path()
        return self.update_job_runner.run_rag_update_job(job_id, override_values)

    # -------------------------------------------------------------------------
    def start_update_job(
        self, job_type: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        scope_key = (
            self.STRUCTURED_SOURCES_SCOPE_KEY
            if job_type == self.STRUCTURED_SOURCES_JOB_TYPE
            else f"catalog:{job_type}"
        )
        if job_type in self.STRUCTURED_SOURCE_JOB_TYPES or job_type == self.STRUCTURED_SOURCES_JOB_TYPE:
            structured_scopes = [
                f"catalog:{candidate}"
                for candidate in self.STRUCTURED_SOURCE_JOB_TYPES
            ]
            structured_scopes.append(self.STRUCTURED_SOURCES_SCOPE_KEY)
            if any(
                self.jobs.is_job_running(scope_key=candidate_scope)
                for candidate_scope in structured_scopes
            ):
                raise ValueError("A structured catalog update is already running")
        elif self.jobs.is_job_running(job_type, scope_key=scope_key):
            raise ValueError(f"Job type '{job_type}' is already running")
        override_values = dict(overrides or {})
        if job_type == self.RXNAV_JOB_TYPE:
            runner = partial(self.run_rxnav_update_job, overrides=override_values)
        elif job_type == self.LIVERTOX_JOB_TYPE:
            runner = partial(self.run_livertox_update_job, overrides=override_values)
        elif job_type == self.TERMINOLOGY_JOB_TYPE:
            runner = partial(self.run_terminology_update_job, overrides=override_values)
        elif job_type == self.DILIRANK_JOB_TYPE:
            runner = partial(self.run_dilirank_update_job, overrides=override_values)
        elif job_type == self.STRUCTURED_SOURCES_JOB_TYPE:
            runner = partial(
                self.run_structured_sources_update_job, overrides=override_values
            )
        elif job_type == self.RAG_JOB_TYPE:
            runner = partial(self.run_rag_update_job, overrides=override_values)
        else:
            raise ValueError(f"Unsupported job type: {job_type}")
        job_id = self.jobs.start_job(
            job_type=job_type,
            runner=runner,
            scope_key=scope_key,
        )
        status_payload = self.jobs.get_job_status(job_id)
        if status_payload is None:
            raise RuntimeError(f"Failed to initialize {job_type} job")
        status_payload["poll_interval"] = get_server_settings().jobs.polling_interval
        return status_payload

    # -------------------------------------------------------------------------
    def _report_timeline_progress(
        self,
        job_id: str,
        session_id: int,
        progress: float,
        message: str,
    ) -> None:
        self.jobs.update_progress(job_id, progress)
        self.jobs.update_result(
            job_id,
            {"session_id": int(session_id), "progress_message": message},
        )

    # -------------------------------------------------------------------------
    def run_session_timeline_job(
        self,
        session_id: int,
        *,
        force_regenerate: bool,
        source: dict[str, Any],
        agent_context: AgentExecutionContext,
        job_id: str,
    ) -> dict[str, Any]:
        timeline = self.generate_session_timeline(
            session_id,
            force_regenerate=force_regenerate,
            source=source,
            agent_context=agent_context,
            stop_check=lambda: self.jobs.should_stop(job_id),
            progress_callback=lambda p, m: self._report_timeline_progress(
                job_id, session_id, p, m
            ),
        )
        if timeline is None:
            raise RuntimeError("Session not found.")
        return {
            "session_id": int(session_id),
            "timeline_id": timeline.timeline_id,
            "generation_status": timeline.generation_status,
            # The job center shows this message, so a fallback must say so.
            "progress_message": (
                "Timeline saved with fallback chronology."
                if timeline.generation_status == "fallback"
                else "Timeline saved."
            ),
        }

    # -------------------------------------------------------------------------
    def start_session_timeline_job(
        self,
        session_id: int,
        *,
        force_regenerate: bool = False,
        agent_id: str | None = None,
        agent_revision: int | None = None,
    ) -> dict[str, Any]:
        safe_session_id = int(session_id)
        source = self.session_timeline_repository.get_session_timeline_source(
            safe_session_id
        )
        if source is None:
            raise KeyError(safe_session_id)
        agent_context = self.agent_service.resolve_for_execution(
            capability="timeline",
            agent_id=agent_id,
            expected_revision=agent_revision,
        )
        readiness_issues = self.agent_service.collect_context_issues(agent_context)
        if readiness_issues:
            raise ServiceValidationError(
                " ".join(issue.message for issue in readiness_issues)
            )
        scope_key = f"session_timeline:{safe_session_id}"
        runner = partial(
            self.run_session_timeline_job,
            safe_session_id,
            force_regenerate=force_regenerate,
            source=source,
            agent_context=agent_context,
        )
        with self.job_start_lock:
            if self.jobs.is_job_running(
                self.SESSION_TIMELINE_JOB_TYPE, scope_key=scope_key
            ):
                raise ValueError(
                    "Timeline regeneration is already in progress for this session."
                )
            job_id = self.jobs.start_job(
                job_type=self.SESSION_TIMELINE_JOB_TYPE,
                runner=runner,
                scope_key=scope_key,
            )
        payload = self.jobs.get_job_status(job_id)
        if payload is None:
            raise RuntimeError("Failed to initialize session timeline job")
        payload["poll_interval"] = get_server_settings().jobs.polling_interval
        return payload

    # -------------------------------------------------------------------------
    def get_session_timeline_job_status(
        self, session_id: int, job_id: str
    ) -> dict[str, Any] | None:
        payload = self.get_job_status(
            job_id, expected_type=self.SESSION_TIMELINE_JOB_TYPE
        )
        if payload is None:
            return None
        # Ownership is the job's admission scope, known from creation onward.
        if payload.get("scope_key") != f"session_timeline:{int(session_id)}":
            return None
        return payload

    # -------------------------------------------------------------------------
    def get_job_status(
        self, job_id: str, *, expected_type: str
    ) -> dict[str, Any] | None:
        payload = self.jobs.get_job_status(job_id)
        if payload is None:
            return None
        job_type = str(payload.get("job_type") or "")
        if job_type != expected_type:
            logger.warning(
                "Job type mismatch for %s: expected %s, got %s",
                job_id,
                expected_type,
                job_type,
            )
            return None
        return payload

    # -------------------------------------------------------------------------
    def list_update_jobs(self) -> list[dict[str, Any]]:
        supported_types = {
            self.RXNAV_JOB_TYPE,
            self.LIVERTOX_JOB_TYPE,
            self.TERMINOLOGY_JOB_TYPE,
            self.DILIRANK_JOB_TYPE,
            self.STRUCTURED_SOURCES_JOB_TYPE,
            self.RAG_JOB_TYPE,
        }
        latest_by_type: dict[str, dict[str, Any]] = {}
        for payload in self.jobs.list_jobs():
            job_type = str(payload.get("job_type") or "")
            if job_type not in supported_types:
                continue
            current = latest_by_type.get(job_type)
            incoming_key = (
                float(payload.get("created_at") or 0),
                int(payload.get("version") or 0),
            )
            current_key = (
                (
                    float(current.get("created_at") or 0),
                    int(current.get("version") or 0),
                )
                if current
                else (-1.0, -1)
            )
            if incoming_key > current_key:
                latest_by_type[job_type] = payload
        return list(latest_by_type.values())

    # -------------------------------------------------------------------------
    def cancel_job(self, job_id: str, *, expected_type: str) -> bool:
        payload = self.get_job_status(job_id, expected_type=expected_type)
        if payload is None:
            return False
        return self.jobs.cancel_job(job_id) is not None
