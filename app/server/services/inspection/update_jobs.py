# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Literal

from common.paths import ARCHIVES_PATH
from domain.inspection import InspectionJobPhase
from repositories.dilirank_repository import DiliRankRepository
from repositories.drug_catalog_repository import DrugCatalogRepository
from repositories.knowledge_repository import KnowledgeRepository
from services.runtime.jobs import JobManager
from services.updater.dilirank import DiliRankUpdater
from services.updater.embeddings import RagEmbeddingUpdater
from repositories.terminology_repository import TerminologyRepository
from services.terminology.index import get_terminology_index_cache
from services.updater.livertox_core import LiverToxUpdater
from services.updater.terminology.factory import (
    build_international_sources,
    build_rxnorm_sources,
)
from services.updater.terminology.ingestor import TerminologyIngestor
from services.updater.terminology.snapshot import TerminologySource

UpdateTarget = Literal["rxnav", "livertox", "terminology", "dilirank", "rag"]
STRUCTURED_TARGETS: tuple[UpdateTarget, ...] = ("rxnav", "livertox", "terminology", "dilirank")


###############################################################################
def _override_float(values: Mapping[str, object], key: str) -> float | None:
    value = values.get(key)
    return float(value) if isinstance(value, int | float) else None


###############################################################################
def _override_int(values: Mapping[str, object], key: str) -> int | None:
    value = values.get(key)
    return int(value) if isinstance(value, int | float) else None


###############################################################################
def _override_str(values: Mapping[str, object], key: str) -> str | None:
    value = values.get(key)
    return value if isinstance(value, str) else None


###############################################################################
def _override_bool(values: Mapping[str, object], key: str) -> bool | None:
    value = values.get(key)
    return value if isinstance(value, bool) else None


###############################################################################
def _structured_child_overrides(
    override_values: Mapping[str, object], target: str
) -> dict[str, object]:
    payload = override_values.get(target)
    return dict(payload) if isinstance(payload, Mapping) else {}


###############################################################################
def _mark_pending_cancelled(
    targets: tuple[str, ...],
    source_state: dict[str, dict[str, Any]],
    start_index: int,
) -> None:
    for target in targets[start_index:]:
        if source_state[target]["status"] == "pending":
            source_state[target].update(
                status="cancelled",
                message="Cancellation requested.",
            )


###############################################################################
def _report_structured_child_progress(
    patch_job: Callable[[float, str], None],
    source_state: dict[str, dict[str, Any]],
    target_count: int,
    index: int,
    target: str,
    progress: float,
    message: str,
) -> None:
    bounded = min(100.0, max(0.0, float(progress)))
    source_state[target].update(progress=bounded, message=message)
    patch_job(((index + bounded / 100.0) / target_count) * 100.0, message)


###############################################################################
class DataInspectionProgressReporter:

    # -------------------------------------------------------------------------
    def __init__(
        self,
        jobs: JobManager,
        job_id: str,
        base_progress: float,
        scale: float,
    ) -> None:
        self.jobs = jobs
        self.job_id = job_id
        self.base_progress = float(base_progress)
        self.scale = float(scale)

    # -------------------------------------------------------------------------
    def __call__(self, progress: float, message: str) -> None:
        self.emit(progress, message)

    # -------------------------------------------------------------------------
    def emit(self, progress: float, message: str) -> None:
        bounded = min(
            100.0, max(0.0, self.base_progress + float(progress) * self.scale)
        )
        self.jobs.update_progress(self.job_id, bounded)
        payload = self.jobs.get_job_status(self.job_id) or {}
        result = dict(payload.get("result") or {})
        result["progress_message"] = message
        self.jobs.update_result(self.job_id, result)


###############################################################################
class RagUpdateStopped(RuntimeError):
    """Raised inside the embedding loop once a stop has been requested."""


###############################################################################
class DataInspectionUpdateJobRunner:

    # -------------------------------------------------------------------------
    def __init__(
        self,
        *,
        drug_catalog_repository: DrugCatalogRepository,
        knowledge_repository: KnowledgeRepository,
        dilirank_repository: DiliRankRepository | None,
        terminology_repository: TerminologyRepository | None,
        jobs: JobManager,
        report_phase: Callable[[str, InspectionJobPhase, float, str], None],
        report_job_progress: Callable[
            [str, float, str, Mapping[str, object] | None], None
        ],
        write_rag_manifest: Callable[[dict[str, Any], str], Path],
    ) -> None:
        self.drug_catalog_repository = drug_catalog_repository
        self.knowledge_repository = knowledge_repository
        self.dilirank_repository = dilirank_repository
        self.terminology_repository = terminology_repository
        self.jobs = jobs
        self.report_phase = report_phase
        self.report_job_progress = report_job_progress
        self.write_rag_manifest = write_rag_manifest

    # -------------------------------------------------------------------------
    def run_rxnav_update_job(
        self,
        job_id: str,
        overrides: Mapping[str, object] | None = None,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        announce_phases: bool = True,
    ) -> dict[str, Any]:
        stop_check = partial(self.jobs.should_stop, job_id)
        progress_callback = progress_callback or DataInspectionProgressReporter(
            self.jobs, job_id, 20.0, 0.68
        )
        phase_reporter: Callable[[str, InspectionJobPhase, float, str], None] = (
            self.report_phase if announce_phases else lambda *_args: None
        )
        override_values = dict(overrides or {})
        phase_reporter(job_id, "configuration_accepted", 1, "Configuration accepted")
        if stop_check():
            return {}
        phase_reporter(job_id, "update_started", 4, "RxNorm terminology update started")
        result = self._run_terminology_sources(
            build_rxnorm_sources(),
            override_values,
            progress_callback=progress_callback,
            should_stop=stop_check,
        )
        return self._finish_terminology_job(
            job_id, phase_reporter, result, "RxNorm update completed"
        )

    # -------------------------------------------------------------------------
    def run_terminology_update_job(
        self,
        job_id: str,
        overrides: Mapping[str, object] | None = None,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        announce_phases: bool = True,
    ) -> dict[str, Any]:
        stop_check = partial(self.jobs.should_stop, job_id)
        progress_callback = progress_callback or DataInspectionProgressReporter(
            self.jobs, job_id, 5.0, 0.90
        )
        phase_reporter: Callable[[str, InspectionJobPhase, float, str], None] = (
            self.report_phase if announce_phases else lambda *_args: None
        )
        override_values = dict(overrides or {})
        phase_reporter(job_id, "configuration_accepted", 1, "Configuration accepted")
        if stop_check():
            return {}
        phase_reporter(job_id, "update_started", 4, "Terminology enrichment started")
        result = self._run_terminology_sources(
            build_international_sources(override_values),
            override_values,
            progress_callback=progress_callback,
            should_stop=stop_check,
        )
        return self._finish_terminology_job(
            job_id, phase_reporter, result, "Terminology enrichment completed"
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def _finish_terminology_job(
        job_id: str,
        phase_reporter: Callable[[str, InspectionJobPhase, float, str], None],
        summary: dict[str, Any],
        message: str,
    ) -> dict[str, Any]:
        """Complete the job, naming any source that failed while others worked."""
        failed = summary.get("failed_sources") or []
        warning = (
            f"{message} with failed sources: {', '.join(failed)}." if failed else None
        )
        phase_reporter(job_id, "completed", 100, warning or message)
        return {"summary": summary, **({"warning": warning} if warning else {})}

    # -------------------------------------------------------------------------
    def _run_terminology_sources(
        self,
        sources: list[TerminologySource],
        overrides: Mapping[str, object],
        *,
        progress_callback: Callable[[float, str], None],
        should_stop: Callable[[], bool],
    ) -> dict[str, Any]:
        if self.terminology_repository is None:
            raise RuntimeError("Terminology repository is unavailable.")
        ingestor = TerminologyIngestor(
            self.terminology_repository,
            sources,
            on_change=get_terminology_index_cache().invalidate,
        )
        result = ingestor.run(
            force_full=bool(_override_bool(overrides, "force_full") or False),
            progress=progress_callback,
            should_stop=should_stop,
        )
        failed = result.get("failed_sources") or []
        if failed and len(failed) == len(sources):
            raise RuntimeError(f"Terminology refresh failed for: {', '.join(failed)}")
        return result

    # -------------------------------------------------------------------------
    def run_livertox_update_job(
        self,
        job_id: str,
        overrides: Mapping[str, object] | None = None,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        announce_phases: bool = True,
    ) -> dict[str, Any]:
        stop_check = partial(self.jobs.should_stop, job_id)
        progress_callback = progress_callback or DataInspectionProgressReporter(
            self.jobs, job_id, 20.0, 0.68
        )
        phase_reporter: Callable[[str, InspectionJobPhase, float, str], None] = (
            self.report_phase if announce_phases else lambda *_args: None
        )
        override_values = dict(overrides or {})
        phase_reporter(job_id, "configuration_accepted", 1, "Configuration accepted")
        if stop_check():
            return {}
        phase_reporter(job_id, "update_started", 4, "LiverTox update started")
        updater = LiverToxUpdater(
            str(ARCHIVES_PATH),
            redownload=bool(_override_bool(override_values, "redownload") or False),
            knowledge_repository=self.knowledge_repository,
            archive_name=_override_str(override_values, "livertox_archive"),
            monograph_max_workers=_override_int(
                override_values, "livertox_monograph_max_workers"
            ),
        )
        phase_reporter(job_id, "source_data_loading", 10, "Loading source archive")
        result = updater.update_from_livertox(
            progress_callback=progress_callback, should_stop=stop_check
        )
        phase_reporter(job_id, "persistence_indexing", 88, "Persisting extracted data")
        if self.terminology_repository is not None and not stop_check():
            result = {
                **(result if isinstance(result, dict) else {"result": result}),
                "livertox_links": self.terminology_repository.rebuild_livertox_links(),
            }
            get_terminology_index_cache().invalidate()
        phase_reporter(job_id, "finalization", 96, "Finalizing update")
        phase_reporter(job_id, "completed", 100, "LiverTox update completed")
        return {"summary": result}

    # -------------------------------------------------------------------------
    def run_dilirank_update_job(
        self,
        job_id: str,
        overrides: Mapping[str, object] | None = None,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        announce_phases: bool = True,
    ) -> dict[str, Any]:
        if self.dilirank_repository is None:
            raise RuntimeError("DILIrank repository is unavailable.")
        stop_check = partial(self.jobs.should_stop, job_id)
        progress_callback = progress_callback or DataInspectionProgressReporter(
            self.jobs, job_id, 10.0, 0.80
        )
        phase_reporter: Callable[[str, InspectionJobPhase, float, str], None] = (
            self.report_phase if announce_phases else lambda *_args: None
        )
        override_values = dict(overrides or {})
        phase_reporter(job_id, "configuration_accepted", 1, "Configuration accepted")
        if stop_check():
            return {}
        phase_reporter(job_id, "update_started", 4, "DILIrank update started")
        phase_reporter(
            job_id, "source_data_loading", 10, "Loading FDA DILIrank 2.0 source"
        )
        updater = DiliRankUpdater(
            repository=self.dilirank_repository,
            redownload=bool(_override_bool(override_values, "redownload") or False),
        )
        phase_reporter(
            job_id, "processing_extraction", 20, "Validating and linking DILIrank records"
        )
        result = updater.update_from_fda(
            progress_callback=progress_callback,
            should_stop=stop_check,
        )
        phase_reporter(
            job_id, "persistence_indexing", 90, "Persisting DILIrank snapshot"
        )
        phase_reporter(job_id, "finalization", 96, "Finalizing update")
        phase_reporter(job_id, "completed", 100, "DILIrank update completed")
        return {"summary": result}

    # -------------------------------------------------------------------------
    def _patch_structured_job(
        self,
        job_id: str,
        source_state: dict[str, dict[str, Any]],
        summaries: dict[str, Any],
        progress: float,
        message: str,
    ) -> None:
        self.jobs.update_progress(job_id, progress)
        self.jobs.update_result(
            job_id,
            {
                "sources": {
                    target: dict(payload) for target, payload in source_state.items()
                },
                "summaries": dict(summaries),
                "progress_message": message,
            },
        )

    # -------------------------------------------------------------------------
    def run_structured_sources_update_job(
        self, job_id: str, overrides: Mapping[str, object] | None = None
    ) -> dict[str, Any]:
        """Run the dependent structured sources in one cancellable job."""

        override_values = dict(overrides or {})
        include_terminology = override_values.get("include_terminology") is not False
        targets = tuple(
            target
            for target in STRUCTURED_TARGETS
            if include_terminology or target != "terminology"
        )
        source_state: dict[str, dict[str, Any]] = {
            target: {
                "status": "pending",
                "progress": 0.0,
                "message": "Waiting to start.",
                "error": None,
            }
            for target in targets
        }
        if not include_terminology:
            source_state["terminology"] = {
                "status": "skipped",
                "progress": 0.0,
                "message": "Excluded from this run.",
                "error": None,
            }
        summaries: dict[str, Any] = {}
        warnings: list[str] = []

        patch_job = partial(
            self._patch_structured_job, job_id, source_state, summaries
        )
        child_overrides = partial(_structured_child_overrides, override_values)
        mark_cancelled = partial(_mark_pending_cancelled, targets, source_state)

        patch_job(0.0, "Structured source updates queued.")
        for index, target in enumerate(targets):
            if self.jobs.should_stop(job_id):
                mark_cancelled(index)
                patch_job(
                    (index / len(targets)) * 100.0,
                    "Cancellation requested for the structured source updates.",
                )
                return {"sources": source_state, "summaries": summaries}

            source_state[target].update(
                status="running",
                message=f"{target.capitalize()} update running.",
            )
            patch_job(
                (index / len(targets)) * 100.0,
                f"Running {target.capitalize()} update.",
            )

            report_child_progress = partial(
                _report_structured_child_progress,
                patch_job,
                source_state,
                len(targets),
                index,
                target,
            )

            try:
                if target == "rxnav":
                    child_result = self.run_rxnav_update_job(
                        job_id,
                        child_overrides(target),
                        progress_callback=report_child_progress,
                        announce_phases=False,
                    )
                elif target == "livertox":
                    child_result = self.run_livertox_update_job(
                        job_id,
                        child_overrides(target),
                        progress_callback=report_child_progress,
                        announce_phases=False,
                    )
                elif target == "terminology":
                    child_result = self.run_terminology_update_job(
                        job_id,
                        child_overrides(target),
                        progress_callback=report_child_progress,
                        announce_phases=False,
                    )
                else:
                    child_result = self.run_dilirank_update_job(
                        job_id,
                        child_overrides(target),
                        progress_callback=report_child_progress,
                        announce_phases=False,
                    )
            except Exception:
                if self.jobs.should_stop(job_id):
                    source_state[target].update(
                        status="cancelled",
                        message="Cancellation requested.",
                    )
                    mark_cancelled(index + 1)
                    patch_job(
                        (
                            index
                            + source_state[target]["progress"] / 100.0
                        )
                        / len(targets)
                        * 100.0,
                        "Cancellation requested for the structured source updates.",
                    )
                    return {"sources": source_state, "summaries": summaries}
                source_state[target].update(
                    status="failed",
                    message=f"{target.capitalize()} update failed.",
                    error=f"{target.capitalize()} update failed.",
                )
                for remaining in targets[index + 1 :]:
                    source_state[remaining].update(
                        status="failed",
                        message="Skipped because an earlier source update failed.",
                        error="Skipped because an earlier source update failed.",
                    )
                patch_job(
                    ((index + source_state[target]["progress"] / 100.0) / len(targets))
                    * 100.0,
                    f"{target.capitalize()} update failed.",
                )
                raise

            if self.jobs.should_stop(job_id):
                source_state[target].update(
                    status="cancelled",
                    message="Cancellation requested.",
                )
                mark_cancelled(index + 1)
                patch_job(
                    ((index + source_state[target]["progress"] / 100.0) / len(targets))
                    * 100.0,
                    "Cancellation requested for the structured source updates.",
                )
                return {"sources": source_state, "summaries": summaries}

            message = f"{target.capitalize()} update completed."
            if child_result.get("warning"):
                message = str(child_result["warning"])
                warnings.append(message)
            source_state[target].update(
                status="completed", progress=100.0, message=message
            )
            if isinstance(child_result.get("summary"), Mapping):
                summaries[target] = dict(child_result["summary"])
            patch_job(((index + 1) / len(targets)) * 100.0, message)

        return {
            "sources": source_state,
            "summaries": summaries,
            **({"warning": " ".join(warnings)} if warnings else {}),
        }

    # -------------------------------------------------------------------------
    def run_rag_update_job(
        self, job_id: str, overrides: Mapping[str, object] | None = None
    ) -> dict[str, Any]:
        stop_check = partial(self.jobs.should_stop, job_id)
        override_values = dict(overrides or {})
        reporter = DataInspectionProgressReporter(self.jobs, job_id, 30.0, 0.60)

        def progress_callback(progress: float, message: str) -> None:
            # Called after every embedding batch, so a stop takes effect there.
            if stop_check():
                raise RagUpdateStopped
            reporter(progress, message)

        self.report_phase(job_id, "configuration_accepted", 1, "Configuration accepted")
        if stop_check():
            return {}
        self.report_phase(job_id, "update_started", 4, "RAG update started")
        updater = RagEmbeddingUpdater(
            documents_path=_override_str(override_values, "documents_path"),
            chunk_size=_override_int(override_values, "chunk_size"),
            chunk_overlap=_override_int(override_values, "chunk_overlap"),
            embedding_batch_size=_override_int(override_values, "embedding_batch_size"),
            vector_stream_batch_size=_override_int(
                override_values, "vector_stream_batch_size"
            ),
            progress_callback=progress_callback,
        )
        self.report_phase(job_id, "source_data_loading", 12, "Loading source documents")
        if stop_check():
            return {}
        updater.prepare_vector_database()
        try:
            if stop_check():
                raise RagUpdateStopped
            self.report_phase(
                job_id, "processing_extraction", 30, "Generating embeddings"
            )
            result = updater.refresh_embeddings()
        except RagUpdateStopped:
            # Drop the temporary build collection so a cancelled update leaves
            # no partial vector state behind.
            updater.vector_database.clear_collection()
            return {}
        documents_count = int(result.get("documents", 0) or 0)
        chunks_count = int(result.get("chunks", 0) or 0)
        supported_files = int(result.get("supported_files", 0) or 0)
        if chunks_count <= 0:
            sample_paths = result.get("sample_supported_paths", [])
            sample_details = ""
            if isinstance(sample_paths, list) and sample_paths:
                rendered = ", ".join(str(entry) for entry in sample_paths[:3])
                sample_details = f" Sample files: {rendered}."
            if supported_files > 0:
                raise ValueError(
                    f"RAG update produced zero chunks from {supported_files} supported files. "
                    "Verify document text extraction support and source contents."
                    f"{sample_details}"
                )
            raise ValueError(
                "RAG update found zero supported files in the selected folder."
            )
        # Writing the manifest publishes the new index: the point of no return.
        if not self.jobs.try_commit(job_id):
            updater.vector_database.clear_collection()
            return {}
        self.report_phase(
            job_id, "persistence_indexing", 90, "Persisting embeddings and index"
        )
        self._write_rag_manifest(result, updater.documents_path)
        self.report_phase(job_id, "finalization", 96, "Finalizing update")
        self.report_phase(job_id, "completed", 100, "RAG embeddings update completed")
        backend = "onnxruntime"
        model_spec = getattr(getattr(updater, "serializer", None), "model_spec", None)
        vector_model = None
        if model_spec is not None:
            provider = str(getattr(model_spec, "provider", "") or "").strip()
            model_name = str(getattr(model_spec, "model_name", "") or "").strip()
            vector_model = (
                f"{provider}:{model_name}"
                if provider and model_name
                else model_name or None
            )
        return {
            "summary": {
                **result,
                "backend": backend,
                "vector_model": vector_model,
                "documents": documents_count,
                "chunks": chunks_count,
                "supported_files": supported_files,
            }
        }

    # -------------------------------------------------------------------------
    def _write_rag_manifest(self, report: dict[str, Any], documents_path: str) -> Path:
        return self.write_rag_manifest(report, documents_path)
