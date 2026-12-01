# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from inspect import signature
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest
import services.inspection.service as inspection_service_module
from common.exceptions import ServiceValidationError
from domain.patient_timeline import (
    PatientTimeline,
    PatientTimelineEvent,
    PatientTimelineExtraction,
)
from domain.agents import AgentDuplicateRequest
from common.utils.clinical_dates import case_date_order
from domain.timeline_dates import find_evidence_dates
from domain.agents import AgentConfig
from repositories.agent_seed import default_agent_config, ensure_default_agent
from repositories.schemas.base import Base
from repositories.schemas.clinical import ClinicalDrugMention, ClinicalSession
from repositories.schemas.knowledge import (
    Drug,
    DrugAlias,
    DrugRxnormCode,
    KbMatchCache,
    LiverToxMonograph,
)
from repository_fixtures import agent_test_config, build_repository_graph
from services.clinical.knowledge import ClinicalKnowledgeComposer
from services.clinical.preparation import ClinicalKnowledgePreparation
from services.clinical.timeline import PatientTimelineExtractor
from services.inspection import DataInspectionService
from services.inspection.timeline import (
    InspectionTimelineMixin,
    TimelineGenerationCancelled,
)
from services.llm.runtime_config import LLMRuntimeConfig
from services.llm.cloud import LLMError
from services.runtime.jobs import JobManager
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


###############################################################################
def build_repository_graph_for_test(
    agent_config: AgentConfig | None = None,
) -> tuple[Any, Any]:
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    graph = build_repository_graph(engine=engine)
    # Timelines run the session's DILI agent (default for pre-agent sessions).
    ensure_default_agent(
        graph.agent_repository,
        agent_config or default_agent_config(),
    )
    return graph, engine


###############################################################################
def build_service(
    repository_graph: Any, *, jobs: JobManager, timeline_extractor: Any | None = None
) -> DataInspectionService:
    graph = build_repository_graph(
        engine=repository_graph.context.engine,
        session_factory=repository_graph.context.session_factory,
    )
    return DataInspectionService(
        clinical_session_repository=graph.clinical_session_repository,
        drug_catalog_repository=graph.drug_catalog_repository,
        knowledge_repository=graph.knowledge_repository,
        session_timeline_repository=graph.session_timeline_repository,
        session_revision_repository=graph.session_revision_repository,
        timeline_extractor=timeline_extractor,
        jobs=jobs,
    )


###############################################################################
def save_session(
    repository_graph: Any,
    *,
    patient_name: str,
    timestamp: datetime,
    status: str | None,
    report: str,
    anamnesis: str,
    drugs: str = "acetaminophen",
    laboratory_analysis: str = "",
    payload: dict[str, Any] | None = None,
) -> None:
    repository_graph.clinical_session_repository.save_clinical_session(
        {
            "patient_name": patient_name,
            "session_timestamp": timestamp,
            "session_status": status,
            "anamnesis": anamnesis,
            "drugs": drugs,
            "laboratory_analysis": laboratory_analysis,
            "final_report": report,
            "detected_drugs": ["acetaminophen"],
            "session_result_payload": payload
            or {
                "report": report,
                "issues": [],
            },
        }
    )


###############################################################################
def test_clinical_services_receive_only_their_repository_capabilities() -> None:
    repository_graph, _ = build_repository_graph_for_test()

    composer = ClinicalKnowledgeComposer(
        knowledge_repository=repository_graph.knowledge_repository
    )
    preparation = ClinicalKnowledgePreparation(
        knowledge_repository=repository_graph.knowledge_repository,
    )

    assert composer.knowledge_repository is repository_graph.knowledge_repository
    assert preparation.knowledge_repository is repository_graph.knowledge_repository
    assert set(signature(ClinicalKnowledgeComposer).parameters) == {
        "knowledge_repository",
    }
    assert set(signature(ClinicalKnowledgePreparation).parameters) == {
        "knowledge_repository",
    }


###############################################################################
def test_session_list_filters_and_search() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    save_session(
        repository_graph,
        patient_name="Alice Example",
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="Alpha report",
        anamnesis="Mild alpha finding",
    )
    save_session(
        repository_graph,
        patient_name="Bob Failure",
        timestamp=datetime(2025, 1, 2, 8, 30),
        status="failed",
        report="Failure report",
        anamnesis="Critical warning",
    )
    save_session(
        repository_graph,
        patient_name="Carol Archive",
        timestamp=datetime(2025, 1, 3, 8, 30),
        status=None,
        report="Archive report",
        anamnesis="Unremarkable",
    )

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search="bob",
        offset=0,
        limit=10,
    )
    assert total == 1
    assert items[0]["patient_name"] == "Bob Failure"
    assert items[0]["status"] == "failed"

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search=None,
        statuses=["completed"],
        offset=0,
        limit=10,
    )
    assert total == 2
    assert {item["patient_name"] for item in items} == {
        "Alice Example",
        "Carol Archive",
    }

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search="failure report",
        offset=0,
        limit=10,
    )
    assert total == 1
    assert items[0]["patient_name"] == "Bob Failure"

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search=None,
        date_from=datetime(2025, 1, 2, tzinfo=timezone.utc),
        date_to=datetime(2025, 1, 3, tzinfo=timezone.utc),
        offset=0,
        limit=10,
    )
    assert total == 1
    assert items[0]["patient_name"] == "Bob Failure"

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search=None,
        date_to=datetime(2025, 1, 2, tzinfo=timezone.utc),
        offset=0,
        limit=10,
    )
    assert total == 1
    assert items[0]["patient_name"] == "Alice Example"

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search=None,
        date_from=datetime(2025, 1, 3, tzinfo=timezone.utc),
        offset=0,
        limit=10,
    )
    assert total == 1
    assert items[0]["patient_name"] == "Carol Archive"

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search=None,
        statuses=["failed", "completed"],
        offset=0,
        limit=10,
    )
    assert total == 3

    items, total = repository_graph.clinical_session_repository.list_sessions(
        search=None,
        created_before=datetime(2025, 1, 2, tzinfo=timezone.utc),
        offset=0,
        limit=10,
    )
    assert [item["patient_name"] for item in items] == ["Alice Example"]

    session_id = items[0]["session_id"]
    items, total = repository_graph.clinical_session_repository.list_sessions(
        search=str(session_id),
        offset=0,
        limit=10,
    )
    assert session_id in {item["session_id"] for item in items}

    for statuses, expected_total in ((["failed"], 1), (["completed"], 0)):
        _, total = repository_graph.clinical_session_repository.list_sessions(
            search="bob",
            statuses=statuses,
            date_from=datetime(2025, 1, 2, tzinfo=timezone.utc),
            date_to=datetime(2025, 1, 3, tzinfo=timezone.utc),
            offset=0,
            limit=10,
        )
        assert total == expected_total


###############################################################################
def test_session_report_and_text_use_result_payload_only() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    repository_graph.clinical_session_repository.save_clinical_session(
        {
            "patient_name": "Payload Only",
            "session_timestamp": datetime(2025, 1, 1, 8, 30),
            "anamnesis": "Original anamnesis",
            "drugs": "acetaminophen",
            "final_report": "Section report",
            "session_result_payload": {
                "report": "Payload report",
                "original_session_text": "Payload session text",
            },
        }
    )
    repository_graph.clinical_session_repository.save_clinical_session(
        {
            "patient_name": "Payload Missing Text",
            "session_timestamp": datetime(2025, 1, 2, 8, 30),
            "anamnesis": "Section anamnesis",
            "drugs": "ibuprofen",
            "final_report": "Section report",
            "session_result_payload": {},
        }
    )

    items, _ = repository_graph.clinical_session_repository.list_sessions(
        search=None,
        offset=0,
        limit=10,
    )
    items_by_name = {item["patient_name"]: item for item in items}
    assert items_by_name["Payload Only"]["has_report"] is True
    assert items_by_name["Payload Missing Text"]["has_report"] is False

    payload_detail = repository_graph.clinical_session_repository.get_session_detail(
        int(items_by_name["Payload Only"]["session_id"])
    )
    assert payload_detail is not None
    assert payload_detail["report"] == "Payload report"
    assert payload_detail["session_text"] == "Payload session text"

    missing_text_detail = (
        repository_graph.clinical_session_repository.get_session_detail(
            int(items_by_name["Payload Missing Text"]["session_id"])
        )
    )
    assert missing_text_detail is not None
    assert missing_text_detail["report"] is None
    assert missing_text_detail["session_text"] == ""
    assert missing_text_detail["sections"]["anamnesis"] == "Section anamnesis"


###############################################################################
def test_inspection_detail_exposes_persisted_manual_edit_history() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    session_id = repository_graph.clinical_session_repository.save_clinical_session(
        {
            "patient_name": "Audit Patient",
            "session_timestamp": datetime(2025, 1, 4, 8, 30, tzinfo=timezone.utc),
            "session_status": "completed",
            "anamnesis": "Original anamnesis",
            "drugs": "acetaminophen",
            "final_report": "Original report",
            "session_result_payload": {"report": "Original report"},
        }
    )
    assert session_id is not None
    session_id = int(session_id)
    updated = repository_graph.session_revision_repository.update_current_report_text_with_manual_audit(
        session_id,
        expected_version=1,
        report_text="Corrected report",
        edited_fields=["report_text"],
        reviewer_note="Corrected chronology.",
        edited_by="Reviewer",
        metadata={"source": "unit-test"},
    )
    assert updated is not None

    service = build_service(repository_graph, jobs=JobManager())
    detail = service.get_session_detail(session_id)
    assert detail is not None
    assert len(detail["manual_edit_history"]) == 1
    audit = detail["manual_edit_history"][0]
    assert audit["edited_by"] == "Reviewer"
    assert audit["reviewer_note"] == "Corrected chronology."
    assert audit["current_version_id"] == updated["audit"]["current_version_id"]

    version_detail = service.get_session_version_detail(
        session_id,
        version_id=int(audit["current_version_id"]),
    )
    assert version_detail is not None
    assert (
        version_detail["session"]["manual_edit_history"]
        == detail["manual_edit_history"]
    )


###############################################################################
def test_manual_report_edit_without_metadata_preserves_session_metadata() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    session_id = repository_graph.clinical_session_repository.save_clinical_session(
        {
            "patient_name": "Metadata Patient",
            "session_timestamp": datetime(2025, 1, 4, 8, 30, tzinfo=timezone.utc),
            "session_status": "completed",
            "anamnesis": "Original anamnesis",
            "drugs": "acetaminophen",
            "final_report": "Original report",
            "session_result_payload": {"report": "Original report"},
            "metadata": {"reviewer": "Dr. Keep"},
        }
    )
    assert session_id is not None

    service = build_service(repository_graph, jobs=JobManager())
    result = service.manual_edit_report(
        int(session_id),
        expected_version=1,
        report_text="Corrected report",
        edited_fields=["report_text"],
        reviewer_note=None,
        edited_by="Reviewer",
        metadata=None,
    )

    assert result is not None
    assert result["session"]["metadata"] == {"reviewer": "Dr. Keep"}


###############################################################################
def test_metadata_update_cannot_change_run_provenance() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    provenance = {
        "evidence_sources": ["livertox"],
        "agent": {"agent_name": "Default", "agent_revision": 1},
    }
    session_id = repository_graph.clinical_session_repository.save_clinical_session(
        {
            "patient_name": "Provenance Patient",
            "session_timestamp": datetime(2025, 1, 4, 8, 30, tzinfo=timezone.utc),
            "session_status": "completed",
            "anamnesis": "Original anamnesis",
            "drugs": "acetaminophen",
            "final_report": "Original report",
            "session_result_payload": {"report": "Original report"},
            "metadata": {**provenance, "reviewer": "Dr. Keep"},
        }
    )
    assert session_id is not None
    session_id = int(session_id)
    service = build_service(repository_graph, jobs=JobManager())

    tampered = [
        {**provenance, "evidence_sources": ["dilirank"]},
        {**provenance, "agent": {"agent_name": "Renamed", "agent_revision": 1}},
    ]
    for metadata in tampered:
        with pytest.raises(ServiceValidationError, match="provenance"):
            service.update_session(session_id, metadata=metadata)
        with pytest.raises(ServiceValidationError, match="provenance"):
            service.manual_edit_report(
                session_id,
                expected_version=1,
                report_text="Corrected report",
                edited_fields=["report_text"],
                reviewer_note=None,
                edited_by="Reviewer",
                metadata=metadata,
            )

    # Editors send only user-owned keys; provenance is kept by the server.
    detail = service.update_session(session_id, metadata={"manual_metadata": {"a": 1}})
    assert detail is not None
    assert detail["metadata"] == {**provenance, "manual_metadata": {"a": 1}}
    unchanged = service.update_session(
        session_id, metadata={**provenance, "reviewer": "Dr. New"}
    )
    assert unchanged is not None
    assert unchanged["metadata"] == {**provenance, "reviewer": "Dr. New"}


###############################################################################
def test_manual_report_edit_missing_session_returns_none() -> None:
    repository_graph, _ = build_repository_graph_for_test()

    updated = repository_graph.session_revision_repository.update_current_report_text_with_manual_audit(
        999999,
        expected_version=1,
        report_text="Missing session report",
        edited_fields=["report_text"],
        reviewer_note=None,
        edited_by=None,
        metadata=None,
    )

    assert updated is None


###############################################################################
def test_catalog_search_and_drug_delete_cleanup() -> None:
    repository_graph, engine = build_repository_graph_for_test()
    session_factory = sessionmaker(bind=engine, future=True)
    with session_factory() as db_session:
        drug = Drug(
            canonical_name="Acetaminophen",
            canonical_name_norm="acetaminophen",
            livertox_nbk_id="NBK100",
            rxnav_last_update="2025-01-05",
        )
        db_session.add(drug)
        db_session.flush()
        db_session.add(DrugRxnormCode(drug_id=int(drug.id), rxcui="161"))
        repository_graph.drug_catalog_repository.upsert_drug_alias(
            db_session,
            drug_id=int(drug.id),
            alias="Tylenol",
            alias_kind="synonym",
            source="rxnorm",
            term_type="SCD",
        )
        db_session.add(
            LiverToxMonograph(
                drug_id=int(drug.id),
                monograph_key="acetaminophen|NBK100|unit",
                drug_name_norm="acetaminophen",
                nbk_id="NBK100",
                excerpt="Severe liver injury risk profile",
                last_update="2025-01-06",
            )
        )
        clinical_session = ClinicalSession(
            patient_name="Drug Link",
            session_timestamp=datetime(2025, 1, 4, 10, 0),
            session_status="completed",
        )
        db_session.add(clinical_session)
        db_session.flush()
        db_session.add(
            ClinicalDrugMention(
                session_id=int(clinical_session.id),
                mention_ordinal=0,
                raw_name="Acetaminophen",
                normalized_name="acetaminophen",
                drug_id=int(drug.id),
                match_status="matched",
            )
        )
        db_session.commit()

    rxnav_items, rxnav_total = (
        repository_graph.drug_catalog_repository.list_rxnav_catalog(
            search="tylenol",
            offset=0,
            limit=10,
        )
    )
    assert rxnav_total == 1
    assert rxnav_items[0]["drug_name"] == "Acetaminophen"

    livertox_items, livertox_total = (
        repository_graph.knowledge_repository.list_livertox_catalog(
            search="injury",
            offset=0,
            limit=10,
        )
    )
    assert livertox_total == 1
    assert livertox_items[0]["drug_name"] == "Acetaminophen"
    assert livertox_items[0]["has_excerpt"] is True

    aliases = repository_graph.drug_catalog_repository.get_rxnav_alias_groups(
        rxnav_items[0]["drug_id"]
    )
    assert aliases is not None
    sources = {group["source"] for group in aliases["groups"]}
    assert "rxnorm" in sources

    excerpt = repository_graph.knowledge_repository.get_livertox_excerpt(
        rxnav_items[0]["drug_id"]
    )
    assert excerpt is not None
    assert "injury" in excerpt["excerpt"]

    assert (
        repository_graph.drug_catalog_repository.delete_drug_with_cleanup(
            rxnav_items[0]["drug_id"]
        )
        is True
    )

    with session_factory() as db_session:
        assert db_session.execute(select(Drug)).scalars().all() == []
        assert db_session.execute(select(DrugAlias)).scalars().all() == []
        assert db_session.execute(select(DrugRxnormCode)).scalars().all() == []
        assert db_session.execute(select(LiverToxMonograph)).scalars().all() == []
        assert db_session.execute(select(KbMatchCache)).scalars().all() == []
        mentions = db_session.execute(select(ClinicalDrugMention)).scalars().all()
        assert len(mentions) == 1
        assert mentions[0].drug_id is None


###############################################################################
def test_livertox_catalog_reports_missing_excerpt() -> None:
    repository_graph, engine = build_repository_graph_for_test()
    session_factory = sessionmaker(bind=engine, future=True)
    with session_factory() as db_session:
        available = Drug(canonical_name="Available Drug", canonical_name_norm="available drug")
        missing = Drug(
            canonical_name="Missing Excerpt Drug", canonical_name_norm="missing excerpt drug"
        )
        db_session.add_all([available, missing])
        db_session.flush()
        db_session.add_all(
            [
                LiverToxMonograph(
                    drug_id=int(available.id),
                    monograph_key="available-drug|unit",
                    drug_name_norm="available drug",
                    excerpt="A stored LiverTox excerpt.",
                ),
                LiverToxMonograph(
                    drug_id=int(missing.id),
                    monograph_key="missing-excerpt-drug|unit",
                    drug_name_norm="missing excerpt drug",
                    excerpt=None,
                ),
            ]
        )
        db_session.commit()

    items, total = repository_graph.knowledge_repository.list_livertox_catalog(
        search=None,
        offset=0,
        limit=10,
    )
    assert total == 2
    by_name = {item["drug_name"]: item for item in items}
    assert by_name["Available Drug"]["has_excerpt"] is True
    assert by_name["Missing Excerpt Drug"]["has_excerpt"] is False


###############################################################################
def test_update_job_lifecycle_with_cooperative_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository_graph, _ = build_repository_graph_for_test()
    jobs = JobManager()
    service = build_service(repository_graph, jobs=jobs)
    monkeypatch.setattr(
        inspection_service_module,
        "get_server_settings",
        lambda: SimpleNamespace(
            runtime=SimpleNamespace(ncbi_contact_email="developer@example.org"),
            jobs=SimpleNamespace(polling_interval=1.0),
        ),
    )

    def fast_rxnav_runner(
        job_id: str,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _ = overrides
        jobs.update_progress(job_id, 50)
        jobs.update_result(job_id, {"progress_message": "halfway"})
        return {"summary": {"records": 2}}

    def slow_livertox_runner(
        job_id: str,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _ = overrides
        for _ in range(120):
            if jobs.should_stop(job_id):
                return {}
            time.sleep(0.005)
        return {"summary": {"records": 4}}

    service.run_rxnav_update_job = fast_rxnav_runner  # type: ignore[method-assign]
    service.run_livertox_update_job = slow_livertox_runner  # type: ignore[method-assign]

    started = service.start_update_job(service.RXNAV_JOB_TYPE)
    rxnav_job_id = str(started["job_id"])
    for _ in range(80):
        payload = service.get_job_status(
            rxnav_job_id, expected_type=service.RXNAV_JOB_TYPE
        )
        if payload and payload["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.01)
    final_rxnav = service.get_job_status(
        rxnav_job_id, expected_type=service.RXNAV_JOB_TYPE
    )
    assert final_rxnav is not None
    assert final_rxnav["status"] == "completed"

    started = service.start_update_job(service.LIVERTOX_JOB_TYPE)
    livertox_job_id = str(started["job_id"])
    assert (
        service.cancel_job(livertox_job_id, expected_type=service.LIVERTOX_JOB_TYPE)
        is True
    )
    for _ in range(120):
        payload = service.get_job_status(
            livertox_job_id, expected_type=service.LIVERTOX_JOB_TYPE
        )
        if payload and payload["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.01)
    final_livertox = service.get_job_status(
        livertox_job_id,
        expected_type=service.LIVERTOX_JOB_TYPE,
    )
    assert final_livertox is not None
    assert final_livertox["status"] == "cancelled"


###############################################################################
class FakeTimelineExtractor:

    # -------------------------------------------------------------------------
    def __init__(self) -> None:
        self.call_count = 0
        self.last_timeline_runtime: tuple[str, str] | None = None

    # -------------------------------------------------------------------------
    async def extract_timeline(
        self,
        *,
        session_id: int,
        source_payload: dict[str, Any],
    ) -> PatientTimeline:
        _ = source_payload
        self.call_count += 1
        self.last_timeline_runtime = LLMRuntimeConfig.resolve_provider_and_model(
            "timeline"
        )
        return PatientTimeline(
            session_id=session_id,
            generated_at=datetime(2026, 1, 1, 12, 0),
            events=[
                PatientTimelineEvent(
                    event_id=f"event-{session_id}-1",
                    title="Therapy started",
                    event_type="therapy",
                    event_date="2025-01-10",
                    source="drugs",
                )
            ],
        )


###############################################################################
class FailingTimelineExtractor:

    # -------------------------------------------------------------------------
    def __init__(
        self,
        error_code: str = "invalid_response",
    ) -> None:
        self.timeout_s = 1.0
        self.error_code = error_code

    # -------------------------------------------------------------------------
    async def extract_timeline(
        self,
        *,
        session_id: int,
        source_payload: dict[str, Any],
    ) -> PatientTimeline:
        _ = session_id, source_payload
        raise LLMError(
            f"structured extraction failed: {self.error_code}",
            error_code=self.error_code,
        )


###############################################################################
class EmptyTimelineExtractionClient:

    # -------------------------------------------------------------------------
    async def llm_structured_call(self, **kwargs: Any) -> PatientTimelineExtraction:
        _ = kwargs
        return PatientTimelineExtraction()


###############################################################################
def test_timeline_generation_persists_history_and_reuses_latest_when_not_forced() -> (
    None
):
    repository_graph, engine = build_repository_graph_for_test()
    # Production SQLite enforces foreign keys; mirror it on this connection.
    with engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    save_session(
        repository_graph,
        patient_name="Timeline Patient",
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="Timeline report",
        anamnesis="Symptoms started in January 2025.",
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Timeline Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    extractor = FakeTimelineExtractor()
    service = build_service(
        repository_graph, timeline_extractor=extractor, jobs=JobManager()
    )

    generated = service.generate_session_timeline(session_id)
    assert generated is not None
    assert generated.timeline_id is not None
    assert generated.events[0].title == "Therapy started"
    assert extractor.call_count == 1
    assert extractor.last_timeline_runtime is not None

    previews = repository_graph.session_timeline_repository.list_session_timelines(
        session_id
    )
    assert len(previews) == 1
    assert previews[0]["timeline_id"] == generated.timeline_id
    assert previews[0]["event_count"] == 1

    persisted = (
        repository_graph.session_timeline_repository.get_session_timeline_record(
            session_id, int(generated.timeline_id)
        )
    )
    assert persisted is not None
    assert persisted["timeline_id"] == generated.timeline_id

    cached = service.get_session_timeline(session_id)
    assert cached is not None
    assert cached.timeline_id == generated.timeline_id
    assert cached.events[0].event_type == "therapy"

    reused = service.generate_session_timeline(session_id)
    assert reused is not None
    assert reused.timeline_id == generated.timeline_id
    assert reused.events[0].title == "Therapy started"
    assert extractor.call_count == 1

    regenerated = service.generate_session_timeline(session_id, force_regenerate=True)
    assert regenerated is not None
    assert regenerated.timeline_id is not None
    assert regenerated.timeline_id != generated.timeline_id
    assert extractor.call_count == 2

    history = repository_graph.session_timeline_repository.list_session_timelines(
        session_id
    )
    assert len(history) == 2
    assert history[0]["timeline_id"] == regenerated.timeline_id
    assert history[1]["timeline_id"] == generated.timeline_id

    # A different agent must not be served the previous agent's timeline.
    agents = service.agent_service
    default_context = agents.resolve_for_execution(capability="timeline")
    copy = agents.duplicate_agent(
        default_context.agent_id, AgentDuplicateRequest()
    )
    other_context = agents.resolve_for_execution(
        capability="timeline", agent_id=copy.id
    )
    switched = service.generate_session_timeline(
        session_id, agent_context=other_context
    )
    assert switched is not None
    assert switched.timeline_id != regenerated.timeline_id
    assert extractor.call_count == 3
    reused_switched = service.generate_session_timeline(
        session_id, agent_context=other_context
    )
    assert reused_switched is not None
    assert reused_switched.timeline_id == switched.timeline_id
    assert extractor.call_count == 3

    # An agent deleted while its timeline runs fails the save cleanly.
    doomed = agents.duplicate_agent(default_context.agent_id, AgentDuplicateRequest())
    doomed_context = agents.resolve_for_execution(
        capability="timeline", agent_id=doomed.id
    )
    agents.delete_agent(doomed.id)
    with pytest.raises(RuntimeError, match="deleted during generation"):
        service.generate_session_timeline(session_id, agent_context=doomed_context)


###############################################################################
def test_timeline_generation_marks_fallback_payload() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    save_session(
        repository_graph,
        patient_name="Fallback Timeline Patient",
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="Fallback timeline report",
        anamnesis="Symptoms started on 2025-01-17.",
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Fallback Timeline Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    service = build_service(
        repository_graph,
        timeline_extractor=FailingTimelineExtractor(),
        jobs=JobManager(),
    )

    generated = service.generate_session_timeline(session_id, force_regenerate=True)
    assert generated is not None
    assert generated.timeline_id is not None
    assert generated.generation_status == "fallback"
    assert generated.generation_note is not None
    assert generated.generation_error_code == "invalid_response"
    assert generated.generation_note.strip()
    assert generated.events
    assert {event.source for event in generated.events} == {"fallback_parser"}

    cached = service.get_session_timeline(session_id)
    assert cached is not None
    assert cached.timeline_id == generated.timeline_id
    assert cached.generation_status == "fallback"

    history = repository_graph.session_timeline_repository.list_session_timelines(
        session_id
    )
    assert len(history) == 1
    assert history[0]["timeline_id"] == generated.timeline_id
    assert history[0]["generation_status"] == "fallback"
    assert history[0]["generation_error_code"] == "invalid_response"
    dated_event = next(event for event in generated.events if event.event_type == "disease")
    assert dated_event.event_date == "2025-01-17"
    assert dated_event.date_precision == "day"
    assert dated_event.date_certainty == "explicit"
    assert dated_event.extracted_timing_text == "2025-01-17"
    assert all(
        event.event_date == "2025-01-17" if event is dated_event else event.event_date is None
        for event in generated.events
    )
    assert all(
        event.timing_type == "explicit_date" if event is dated_event else event.timing_type == "uncertain"
        for event in generated.events
    )


###############################################################################
def test_fallback_timeline_job_result_names_the_fallback() -> None:
    service, session_id = _timeline_service_with_session("Fallback Job Patient")
    service.timeline_extractor = FailingTimelineExtractor()

    job_id = str(service.start_session_timeline_job(session_id, force_regenerate=True)["job_id"])
    for _ in range(200):
        status = service.get_session_timeline_job_status(session_id, job_id)
        if status and status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.01)
    else:
        raise AssertionError("Timeline job did not finish")

    assert status["status"] == "completed"
    assert status["result"]["generation_status"] == "fallback"
    assert status["result"]["progress_message"] == "Timeline saved with fallback chronology."


###############################################################################
def test_empty_model_timeline_with_source_persists_deterministic_fallback() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    save_session(
        repository_graph,
        patient_name="Empty Extraction Timeline Patient",
        timestamp=datetime(2025, 1, 17, 8, 30, tzinfo=timezone.utc),
        status="completed",
        report="Empty extraction timeline report",
        anamnesis="Symptoms started on 2025-01-17.",
        drugs="Acetaminophen was taken in 2025-01.",
        laboratory_analysis="ALT was 75 U/L on 2025-01-17.",
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Empty Extraction Timeline Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    extractor = PatientTimelineExtractor(client=EmptyTimelineExtractionClient())
    service = build_service(
        repository_graph, timeline_extractor=extractor, jobs=JobManager()
    )

    generated = service.generate_session_timeline(session_id, force_regenerate=True)

    assert generated is not None
    assert generated.timeline_id is not None
    assert generated.generation_status == "fallback"
    assert generated.generation_error_code == "invalid_response"
    assert generated.events
    assert {event.source for event in generated.events} == {"fallback_parser"}
    events_by_type = {event.event_type: event for event in generated.events}
    assert events_by_type["therapy"].event_date == "2025-01"
    assert events_by_type["therapy"].date_precision == "month"
    assert events_by_type["disease"].event_date == "2025-01-17"
    assert events_by_type["disease"].date_precision == "day"
    assert events_by_type["lab"].event_date == "2025-01-17"
    assert events_by_type["lab"].date_precision == "day"

    persisted = service.get_session_timeline(session_id)
    assert persisted is not None
    assert persisted.timeline_id == generated.timeline_id
    assert persisted.generation_status == "fallback"
    assert persisted.generation_error_code == "invalid_response"


###############################################################################
@pytest.mark.parametrize("error_code", ["timeout", "authentication", "rate_limited"])
def test_timeline_generation_persists_classified_provider_fallback(
    error_code: str,
) -> None:
    repository_graph, _ = build_repository_graph_for_test()
    save_session(
        repository_graph,
        patient_name="Classified Failure Timeline Patient",
        timestamp=datetime(2025, 1, 1, 8, 30, tzinfo=timezone.utc),
        status="completed",
        report="Synthetic fallback test report",
        anamnesis="Symptoms started on 2025-01-17.",
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Classified Failure Timeline Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    service = build_service(
        repository_graph,
        timeline_extractor=FailingTimelineExtractor(error_code=error_code),
        jobs=JobManager(),
    )

    generated = service.generate_session_timeline(session_id, force_regenerate=True)

    assert generated is not None
    assert generated.generation_status == "fallback"
    assert generated.generation_error_code == error_code
    assert generated.generation_note
    assert generated.events
    assert all(event.source == "fallback_parser" for event in generated.events)

    history = repository_graph.session_timeline_repository.list_session_timelines(
        session_id
    )
    assert len(history) == 1
    assert history[0]["generation_status"] == "fallback"
    assert history[0]["generation_error_code"] == error_code


###############################################################################
@pytest.mark.parametrize(
    ("source_text", "expected_date", "expected_precision"),
    [
        ("Therapy started on 2025-01-17.", "2025-01-17", "day"),
        ("Therapy was active in 2025-01.", "2025-01", "month"),
        ("Symptoms began in 2025.", "2025", "year"),
        ("Therapy started on 17.01.2025 at 1000 mg.", "2025-01-17", "day"),
        (
            "Symptoms began on 2025-01-17 and were reviewed on 2025-01-17.",
            "2025-01-17",
            "day",
        ),
    ],
)
def test_fallback_date_extraction_preserves_source_precision(
    source_text: str,
    expected_date: str,
    expected_precision: str,
) -> None:
    dates = find_evidence_dates(source_text, case_date_order(source_text))

    assert len(dates) == 1
    evidence_date = dates[0]
    assert evidence_date.interval.value == expected_date
    assert evidence_date.interval.precision == expected_precision


###############################################################################
@pytest.mark.parametrize(
    "source_text",
    [
        "Symptoms were reported without a date.",
        "Symptoms developed over the following month.",
        "Symptoms started on 2025-02-30.",
        "Medication was taken at a dose of 1000 mg.",
    ],
)
def test_fallback_date_extraction_leaves_relative_or_invalid_sources_undated(
    source_text: str,
) -> None:
    assert find_evidence_dates(source_text, case_date_order(source_text)) == []


###############################################################################
@pytest.mark.parametrize(
    "source_text",
    [
        "Symptoms were reported without a date.",
        "Symptoms developed over the following month.",
        "Symptoms started on 2025-02-30.",
    ],
)
def test_fallback_timeline_keeps_non_explicit_dates_undated_and_uncertain(
    source_text: str,
) -> None:
    timeline = InspectionTimelineMixin().build_fallback_timeline(
        session_id=1,
        source={"anamnesis": source_text},
    )

    event = timeline.events[0]
    assert event.event_date is None
    assert event.timing_type == "uncertain"
    assert event.date_certainty == "uncertain"
    assert event.extracted_timing_text is None


###############################################################################
def test_fallback_timeline_dates_each_explicitly_dated_statement() -> None:
    timeline = InspectionTimelineMixin().build_fallback_timeline(
        session_id=1,
        source={
            "anamnesis": (
                "Fatigue after antibiotic. No previous episodes of jaundice.\n"
                "Symptoms started on 2026-10-09 and worsened on 2026-10-12."
            ),
            "drugs": (
                "- Amoxicillin-clavulanate 875/125 mg twice daily started "
                "2026-10-03 and stopped 2026-10-10."
            ),
            "laboratory_analysis": (
                "2026-10-11 ALT 400 U/L (ULN 40), ALP 120 U/L (ULN 120).\n"
                "2026-10-20 ALT 80 U/L (ULN 40)."
            ),
        },
    )

    by_id = {event.event_id: event for event in timeline.events}
    exposure = by_id["therapy-1"]
    assert (exposure.event_date, exposure.event_date_end) == ("2026-10-03", "2026-10-10")
    assert exposure.timing_type == "explicit_date"
    assert "stopped 2026-10-10" in exposure.source_evidence

    assert [by_id["lab-1"].event_date, by_id["lab-2"].event_date] == [
        "2026-10-11",
        "2026-10-20",
    ]
    assert by_id["lab-2"].source_evidence == "2026-10-20 ALT 80 U/L (ULN 40)."

    started, worsened, context = by_id["disease-1"], by_id["disease-2"], by_id["disease-3"]
    assert (started.event_date, started.description) == (
        "2026-10-09",
        "Symptoms started on 2026-10-09",
    )
    assert (worsened.event_date, worsened.description) == (
        "2026-10-12",
        "worsened on 2026-10-12.",
    )
    assert context.event_date is None and context.timing_type == "uncertain"
    assert "No previous episodes of jaundice." in context.description
    assert {event.source for event in timeline.events} == {"fallback_parser"}


###############################################################################
def test_timeline_generation_does_not_mutate_persisted_runtime_settings() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    original_runtime_settings = {
        "use_cloud_services": False,
        "llm_provider": "openai",
        "text_extraction_model": "baseline-parser",
        "clinical_model": "baseline-clinical",
    }
    save_session(
        repository_graph,
        patient_name="Stable Runtime Patient",
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="Stable runtime report",
        anamnesis="Stable runtime context.",
        payload={
            "report": "Stable runtime report",
            "issues": [],
            "runtime_settings": original_runtime_settings,
        },
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Stable Runtime Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    service = build_service(
        repository_graph, timeline_extractor=FakeTimelineExtractor(), jobs=JobManager()
    )

    _ = service.generate_session_timeline(session_id, force_regenerate=True)

    source_after = (
        repository_graph.session_timeline_repository.get_session_timeline_source(
            session_id
        )
    )
    assert source_after is not None
    assert (
        source_after["session_result_payload"]["runtime_settings"]
        == original_runtime_settings
    )


###############################################################################
def test_timeline_generation_follows_the_dili_agent_not_session_settings() -> None:
    repository_graph, _ = build_repository_graph_for_test(
        agent_test_config(
            "ollama",
            extraction="qwen3.5:9b",
            clinical="qwen3.5:9b",
            revision="qwen3.5:9b",
            timeline="qwen3.5:9b",
        )
    )
    persisted_runtime_settings = {
        "use_cloud_services": True,
        "llm_provider": "opencode_go",
        "cloud_model": "deepseek-v4-flash",
        "text_extraction_model": "deepseek-v4-flash",
        "clinical_model": "deepseek-v4-flash",
    }
    save_session(
        repository_graph,
        patient_name="OpenCode Go Timeline Patient",
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="OpenCode Go timeline report",
        anamnesis="OpenCode Go timeline context.",
        payload={
            "report": "OpenCode Go timeline report",
            "issues": [],
            "runtime_settings": persisted_runtime_settings,
        },
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="OpenCode Go Timeline Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    extractor = FakeTimelineExtractor()
    service = build_service(
        repository_graph, timeline_extractor=extractor, jobs=JobManager()
    )

    generated = service.generate_session_timeline(session_id, force_regenerate=True)

    assert generated is not None
    assert extractor.last_timeline_runtime == ("ollama", "qwen3.5:9b")
    assert generated.source_kind == "local"
    assert generated.model_provider == "ollama"


###############################################################################
def test_timeline_generation_records_effective_local_provider_provenance() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    persisted_runtime_settings = {
        "use_cloud_services": False,
        "llm_provider": "openai",
        "cloud_model": "gpt-4.1-mini",
        "timeline_model": "qwen3.5:2b",
    }
    save_session(
        repository_graph,
        patient_name="Local Ollama Timeline Patient",
        timestamp=datetime(2025, 1, 1, 8, 30, tzinfo=timezone.utc),
        status="completed",
        report="Local Ollama timeline report",
        anamnesis="Local Ollama timeline context.",
        payload={
            "report": "Local Ollama timeline report",
            "issues": [],
            "runtime_settings": persisted_runtime_settings,
        },
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Local Ollama Timeline Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    service = build_service(
        repository_graph, timeline_extractor=FakeTimelineExtractor(), jobs=JobManager()
    )

    generated = service.generate_session_timeline(session_id, force_regenerate=True)

    assert generated is not None
    assert generated.source_kind == "local"
    assert generated.source_model == "qwen3.5:2b"
    assert generated.model_provider == "ollama"
    persisted = service.get_session_timeline(session_id)
    assert persisted is not None
    assert persisted.model_provider == "ollama"


###############################################################################
def test_session_payload_timeline_is_not_read_as_history_record() -> None:
    repository_graph, _ = build_repository_graph_for_test()
    payload_timeline = PatientTimeline(
        session_id=1,
        generated_at=datetime(2025, 1, 2, 9, 15),
        generation_status="llm_generated",
        events=[
            PatientTimelineEvent(
                event_id="payload-1",
                title="Payload-only timeline event",
                event_type="other",
                timing_type="relative",
                sort_order=10,
            )
        ],
    )
    save_session(
        repository_graph,
        patient_name="Payload Timeline Patient",
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="Payload timeline report",
        anamnesis="Payload timeline context.",
        payload={"patient_timeline": payload_timeline.model_dump(mode="json")},
    )
    session_rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Payload Timeline Patient",
        offset=0,
        limit=10,
    )
    session_id = int(session_rows[0]["session_id"])
    service = build_service(
        repository_graph, timeline_extractor=FakeTimelineExtractor(), jobs=JobManager()
    )

    latest = service.get_session_timeline(session_id)
    assert latest is None

    previews = repository_graph.session_timeline_repository.list_session_timelines(
        session_id
    )
    assert previews == []


###############################################################################
def test_timeline_job_reuses_source_loaded_at_start(monkeypatch) -> None:
    engine = create_engine(
        "sqlite+pysqlite://",
        future=True,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    repository_graph = build_repository_graph(engine=engine)
    ensure_default_agent(
        repository_graph.agent_repository, default_agent_config()
    )
    save_session(
        repository_graph,
        patient_name="Timeline Snapshot Patient",
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="Timeline snapshot report",
        anamnesis="Symptoms started in January 2025.",
    )
    rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Timeline Snapshot Patient", offset=0, limit=10,
    )
    session_id = int(rows[0]["session_id"])
    service = build_service(
        repository_graph, timeline_extractor=FakeTimelineExtractor(), jobs=JobManager()
    )
    source_reads = 0
    original_get_source = service.session_timeline_repository.get_session_timeline_source
    def tracked_get_source(value: int) -> dict[str, Any] | None:
        nonlocal source_reads
        source_reads += 1
        return original_get_source(value)
    monkeypatch.setattr(
        service.session_timeline_repository, "get_session_timeline_source", tracked_get_source
    )
    started = service.start_session_timeline_job(session_id, force_regenerate=True)
    job_id = str(started["job_id"])
    for _ in range(100):
        status = service.get_session_timeline_job_status(session_id, job_id)
        if status and status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.01)
    else:
        raise AssertionError("Timeline job did not finish")
    assert status is not None
    assert status["status"] == "completed"
    assert source_reads == 1


###############################################################################
def _timeline_service_with_session(patient_name: str) -> tuple[Any, int]:
    engine = create_engine(
        "sqlite+pysqlite://",
        future=True,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    repository_graph = build_repository_graph(engine=engine)
    ensure_default_agent(repository_graph.agent_repository, default_agent_config())
    save_session(
        repository_graph,
        patient_name=patient_name,
        timestamp=datetime(2025, 1, 1, 8, 30),
        status="completed",
        report="Timeline report",
        anamnesis="Symptoms started in January 2025.",
    )
    rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search=patient_name, offset=0, limit=10,
    )
    service = build_service(
        repository_graph, timeline_extractor=FakeTimelineExtractor(), jobs=JobManager()
    )
    return service, int(rows[0]["session_id"])


###############################################################################
def test_timeline_cache_hit_stop_releases_the_session() -> None:
    service, session_id = _timeline_service_with_session("Cache Stop Patient")
    assert service.generate_session_timeline(session_id, force_regenerate=True)
    checks = iter([False, True])

    with pytest.raises(TimelineGenerationCancelled):
        service.generate_session_timeline(
            session_id, stop_check=lambda: next(checks, True)
        )

    assert session_id not in service.timeline_generation_inflight
    assert service.generate_session_timeline(session_id) is not None


###############################################################################
def test_timeline_jobs_bind_their_own_extractor_client() -> None:
    service, _ = _timeline_service_with_session("Extractor Patient")
    injected = service.timeline_extractor
    assert service._timeline_extractor_for_job() == (injected, False)

    service.timeline_extractor = PatientTimelineExtractor(timeout_s=12.0)
    first, first_owned = service._timeline_extractor_for_job()
    second, _ = service._timeline_extractor_for_job()
    assert first_owned is True
    assert first is not service.timeline_extractor and first is not second
    assert first.timeout_s == 12.0


###############################################################################
def test_timeline_job_cancellation_stops_extraction_before_persistence() -> None:
    engine = create_engine(
        "sqlite+pysqlite://",
        future=True,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    repository_graph = build_repository_graph(engine=engine)
    ensure_default_agent(
        repository_graph.agent_repository, default_agent_config()
    )
    save_session(
        repository_graph,
        patient_name="Synthetic Timeline Cancellation",
        timestamp=datetime(2025, 1, 1, 8, 30, tzinfo=timezone.utc),
        status="completed",
        report="Synthetic cancellation report",
        anamnesis="Synthetic timeline extraction is cancellable.",
    )
    rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Synthetic Timeline Cancellation",
        offset=0,
        limit=10,
    )
    session_id = int(rows[0]["session_id"])


    ###############################################################################
    class BlockingTimelineExtractor:

        # -------------------------------------------------------------------------
        def __init__(self) -> None:
            self.started = Event()
            self.cancelled = Event()
            self.timeout_s = 60.0

        # -------------------------------------------------------------------------
        async def extract_timeline(
            self,
            *,
            session_id: int,
            source_payload: dict[str, Any],
        ) -> PatientTimeline:
            _ = session_id, source_payload
            self.started.set()
            try:
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            raise AssertionError("The controlled extractor should be cancelled.")

    jobs = JobManager()
    blocking_extractor = BlockingTimelineExtractor()
    service = build_service(
        repository_graph,
        timeline_extractor=blocking_extractor,
        jobs=jobs,
    )
    try:
        started = service.start_session_timeline_job(
            session_id,
            force_regenerate=True,
        )
        job_id = str(started["job_id"])
        assert blocking_extractor.started.wait(timeout=2.0)
        assert service.cancel_job(
            job_id,
            expected_type=service.SESSION_TIMELINE_JOB_TYPE,
        ) is True

        for _ in range(500):
            status = service.get_session_timeline_job_status(session_id, job_id)
            if status and status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.01)

        assert status is not None
        assert status["status"] == "cancelled"
        assert blocking_extractor.cancelled.wait(timeout=1.0)
        assert repository_graph.session_timeline_repository.list_session_timelines(
            session_id
        ) == []

        service.timeline_extractor = FakeTimelineExtractor()
        retry = service.start_session_timeline_job(session_id, force_regenerate=True)
        retry_job_id = str(retry["job_id"])
        for _ in range(500):
            retry_status = service.get_session_timeline_job_status(
                session_id,
                retry_job_id,
            )
            if retry_status and retry_status["status"] in {
                "completed",
                "failed",
                "cancelled",
            }:
                break
            time.sleep(0.01)

        assert retry_status is not None
        assert retry_status["status"] == "completed"
        assert len(
            repository_graph.session_timeline_repository.list_session_timelines(
                session_id
            )
        ) == 1
    finally:
        jobs.shutdown(timeout=1.0)


###############################################################################
def test_timeline_persistence_failure_keeps_history_unchanged_and_can_retry() -> None:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        future=True,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    repository_graph = build_repository_graph(engine=engine)
    ensure_default_agent(
        repository_graph.agent_repository, default_agent_config()
    )
    save_session(
        repository_graph,
        patient_name="Synthetic Timeline Persistence Failure",
        timestamp=datetime(2025, 1, 17, 9, 0, tzinfo=timezone.utc),
        status="completed",
        report="Synthetic persistence failure report",
        anamnesis="Symptoms began on 2025-01-17.",
    )
    rows, _ = repository_graph.clinical_session_repository.list_sessions(
        search="Synthetic Timeline Persistence Failure",
        offset=0,
        limit=10,
    )
    session_id = int(rows[0]["session_id"])
    jobs = JobManager()
    service = build_service(
        repository_graph,
        timeline_extractor=FakeTimelineExtractor(),
        jobs=jobs,
    )

    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                """
                CREATE TRIGGER fail_timeline_persistence
                BEFORE INSERT ON clinical_session_timelines
                BEGIN
                    SELECT RAISE(ABORT, 'controlled timeline persistence failure');
                END
                """
            )

        started = service.start_session_timeline_job(
            session_id,
            force_regenerate=True,
        )
        failed_job_id = str(started["job_id"])
        failed_status = None
        for _ in range(500):
            failed_status = service.get_session_timeline_job_status(
                session_id,
                failed_job_id,
            )
            if failed_status and failed_status["status"] in {
                "completed",
                "failed",
                "cancelled",
            }:
                break
            time.sleep(0.01)

        assert failed_status is not None
        assert failed_status["status"] == "failed"
        assert repository_graph.session_timeline_repository.list_session_timelines(
            session_id
        ) == []

        with engine.begin() as connection:
            connection.exec_driver_sql(
                "DROP TRIGGER fail_timeline_persistence"
            )

        retry = service.start_session_timeline_job(
            session_id,
            force_regenerate=True,
        )
        retry_job_id = str(retry["job_id"])
        retry_status = None
        for _ in range(500):
            retry_status = service.get_session_timeline_job_status(
                session_id,
                retry_job_id,
            )
            if retry_status and retry_status["status"] in {
                "completed",
                "failed",
                "cancelled",
            }:
                break
            time.sleep(0.01)

        assert retry_status is not None
        assert retry_status["status"] == "completed"
        history = repository_graph.session_timeline_repository.list_session_timelines(
            session_id
        )
        assert len(history) == 1
        assert history[0]["generation_status"] == "llm_generated"
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "DROP TRIGGER IF EXISTS fail_timeline_persistence"
            )
        jobs.shutdown(timeout=1.0)


###############################################################################
def test_session_detail_and_timeline_reads_do_not_load_patient_image(
    tmp_path,
) -> None:
    import base64

    from sqlalchemy import event

    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'image.db'}", future=True)
    Base.metadata.create_all(engine)
    graph = build_repository_graph(engine=engine)
    image = base64.b64encode(b"\x89PNG" + b"\x00" * 64).decode("ascii")
    draft = graph.clinical_session_repository.create_draft(
        patient_name="Image Patient",
        visit_date=None,
        clinical_input="ALT 400 U/L on 2026-01-10.",
        patient_image_base64=image,
    )
    session_id = int(draft["session_id"])

    statements: list[str] = []

    def record(*args: Any) -> None:
        statements.append(str(args[2]))

    event.listen(engine, "before_cursor_execute", record)
    try:
        assert graph.clinical_session_repository.get_session_detail(session_id)
        assert graph.session_timeline_repository.get_session_timeline_source(
            session_id
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert statements
    assert not any("patient_image_blob" in statement for statement in statements)
    stored = graph.clinical_session_repository.get_session_input(session_id)
    assert stored is not None
    assert stored["patient_image_base64"].endswith(image)
