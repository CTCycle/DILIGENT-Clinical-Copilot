# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import services.inspection.revision_agent as revision_agent_module
from common.prompts.revision_agent import editor_prompt, planner_prompt
from domain.inspection import (
    RevisionAgentPlan,
    RevisionAgentQaResult,
    RevisionAgentToolCall,
    RevisionDraftResult,
    RevisionIssueScanResult,
    SessionRevisionRequest,
)
from pydantic import ValidationError
from repositories.schemas.base import Base
from domain.agents import AgentConfig
from repositories.agent_seed import default_agent_config, ensure_default_agent
from repository_fixtures import agent_test_config, build_repository_graph
from services.inspection.revision_agent import (
    REVISION_PROVIDER_MAX_RETRIES,
    RevisionAgentRunner,
    RevisionAgentRuntime,
    _requested_append_sentence,
    build_revision_agent_user_prompt,
    revision_error_payload,
)
from services.inspection.revision_context import build_revision_context
from services.inspection.revision_recovery import reconcile_interrupted_revision_jobs
from services.inspection.revision_scaffold import SessionRevisionConflictError
from services.inspection.service import DataInspectionService
from services.llm.cloud import LLMError, LLMTimeout
from services.llm.generation_policy import GenerationPurpose
from services.runtime.jobs import JobManager
from sqlalchemy import create_engine


###############################################################################
def build_file_serializer(
    tmp_path: Path, agent_config: AgentConfig | None = None
) -> Any:
    engine = create_engine(
        f"sqlite+pysqlite:///{tmp_path / 'revision.db'}", future=True
    )
    Base.metadata.create_all(engine)
    graph = build_repository_graph(engine=engine)
    # Revision jobs run the default agent, seeded as database initialization does.
    ensure_default_agent(graph.agent_repository, agent_config or default_agent_config())
    return graph


###############################################################################
def save_revision_source_session(serializer: Any) -> int:
    session_id = serializer.clinical_session_repository.save_clinical_session(
        {
            "patient_name": "Revision Patient",
            "session_timestamp": datetime(2026, 1, 15, 10, 0, tzinfo=UTC),
            "session_status": "completed",
            "anamnesis": "Patient has jaundice after antibiotic exposure.",
            "drugs": "Amoxicillin started 2026-01-01.",
            "laboratory_analysis": "ALT 400 U/L on 2026-01-10.",
            "final_report": "Possible DILI from amoxicillin.",
            "detected_drugs": ["Amoxicillin"],
            "session_result_payload": {
                "original_session_text": "Patient has jaundice after antibiotic exposure.",
                "report": "Possible DILI from amoxicillin.",
                "pipeline_artifacts": {
                    "structured_dili_report": "Structured dossier text."
                },
            },
        }
    )
    assert session_id is not None
    return int(session_id)


###############################################################################
def build_service(serializer: Any, jobs: JobManager) -> DataInspectionService:
    graph = build_repository_graph(
        engine=serializer.context.engine,
        session_factory=serializer.context.session_factory,
    )
    return DataInspectionService(
        clinical_session_repository=graph.clinical_session_repository,
        drug_catalog_repository=graph.drug_catalog_repository,
        knowledge_repository=graph.knowledge_repository,
        session_timeline_repository=graph.session_timeline_repository,
        session_revision_repository=graph.session_revision_repository,
        jobs=jobs,
    )


###############################################################################
def build_runner(serializer: Any, **kwargs: Any) -> RevisionAgentRunner:
    graph = build_repository_graph(
        engine=serializer.context.engine,
        session_factory=serializer.context.session_factory,
    )
    return RevisionAgentRunner(
        clinical_session_repository=graph.clinical_session_repository,
        session_revision_repository=graph.session_revision_repository,
        knowledge_repository=graph.knowledge_repository,
        **kwargs,
    )


###############################################################################
def fake_issue_scan_call(**kwargs: Any) -> dict[str, Any]:
    schema_name = kwargs["schema"].__name__
    if schema_name == "RevisionAgentPlan":
        return {
            "instruction_profile": "Review unsupported claims.",
            "evident_issues": ["report-only causality"],
            "tasks": [
                {
                    "task_id": "review-report",
                    "priority": "medium",
                    "objective": "Review report evidence.",
                    "affected_sections": ["final_report"],
                    "required_tools": [],
                    "stop_criteria": "Report reviewed.",
                }
            ],
            "expected_final_output_type": "revised_report",
        }
    if schema_name == "RevisionAgentToolCall":
        return {
            "tool_name": "read_session_context",
            "arguments": {},
            "rationale": "Read evidence.",
            "task_complete": True,
        }
    if schema_name == "RevisionDraftResult":
        return {
            "revised_report_text": "Possible DILI from amoxicillin.",
            "patches": [],
            "changed_sections": [],
            "unchanged_sections": ["final_report"],
            "unresolved_issues": ["Dechallenge is not documented."],
            "human_review_requirements": ["Clinical review required."],
            "entity_change_proposals": [],
        }
    if schema_name == "RevisionAgentQaResult":
        return {
            "blocking_issues": [],
            "warnings": ["No report text change proposed."],
            "supported_claim_count": 0,
            "manual_review_required": True,
        }
    if schema_name == "RevisionIssueScanResult":
        return {"summary": "No issues detected."}
    raise AssertionError(f"Unexpected schema: {schema_name}")


###############################################################################
def fake_mismatched_patch_call(**kwargs: Any) -> dict[str, Any]:
    if kwargs["schema"].__name__ != "RevisionDraftResult":
        return fake_issue_scan_call(**kwargs)
    source = "Possible DILI from amoxicillin."
    replacement = "Clinician review required: Possible DILI from amoxicillin."
    return {
        "revised_report_text": "Model text that is not the patch result.",
        "patches": [
            {
                "start": 0,
                "end": len(source),
                "replacement": replacement,
                "expected_text": source,
                "evidence_references": ["dili_evidence_bundle"],
            }
        ],
        "changed_sections": ["final_report"],
        "unchanged_sections": [],
        "unresolved_issues": [],
        "human_review_requirements": ["Clinical review required."],
        "entity_change_proposals": [],
    }


###############################################################################
def fake_unsafe_revision_call(**kwargs: Any) -> dict[str, Any]:
    if kwargs["schema"].__name__ != "RevisionDraftResult":
        return fake_issue_scan_call(**kwargs)
    source = "Possible DILI from amoxicillin."
    replacement = "A cautious rechallenge under observation may be considered."
    return {
        "revised_report_text": replacement,
        "patches": [
            {
                "start": 0,
                "end": len(source),
                "replacement": replacement,
                "expected_text": source,
                "evidence_references": ["dili_evidence_bundle"],
            }
        ],
        "changed_sections": ["final_report"],
        "unchanged_sections": [],
        "unresolved_issues": [],
        "human_review_requirements": [],
        "entity_change_proposals": [],
    }


###############################################################################
def test_revision_issue_scan_schema_rejects_unknown_category() -> None:
    with pytest.raises(ValidationError):
        RevisionIssueScanResult.model_validate(
            {
                "summary": "Invalid category",
                "issues": [
                    {
                        "category": "wrong",
                        "severity": "medium",
                        "affected_report_area": "report",
                        "evidence_status": "unclear",
                        "rationale": "bad category",
                        "recommended_next_action": "fix",
                    }
                ],
            }
        )


###############################################################################
def test_revision_agent_tool_call_accepts_provider_rationale_within_budget() -> None:
    decision = RevisionAgentToolCall.model_validate(
        {
            "tool_name": "read_session_context",
            "arguments": {},
            "rationale": "evidence " * 250,
            "task_complete": True,
        }
    )

    assert len(decision.rationale) > 1000


###############################################################################
def test_revision_request_rejects_active_model_overrides() -> None:
    with pytest.raises(ValidationError):
        SessionRevisionRequest.model_validate(
            {"model_overrides": {"clinical_model": "x"}}
        )


###############################################################################
def test_revision_prompt_merges_session_report_and_user_instruction() -> None:
    prompt = build_revision_agent_user_prompt(
        session={
            "session_id": 10,
            "patient_name": "Prompt Patient",
            "source_clinical_text": "Original clinical text",
            "sections": {"anamnesis": "Section anamnesis"},
            "official_report_text": "Generated clinical report",
            "result_payload": {"pipeline_artifacts": {"fact": "value"}},
        },
        request=SessionRevisionRequest(
            selected_text="Selected report sentence",
            revision_instruction="Check hallucinations around dechallenge.",
            metadata={"reviewer": "unit-test"},
        ),
    )

    assert "Original clinical text" in prompt
    assert "Generated clinical report" in prompt
    assert "Selected report sentence" in prompt
    assert "Check hallucinations around dechallenge." in prompt
    assert "may steer review focus but is not clinical evidence" in prompt
    assert "No tools are available" in prompt


###############################################################################
def test_revision_editor_prompt_requires_exact_source_patches() -> None:
    prompt = editor_prompt(
        {"review_target": {"official_report": {"text": "Canonical report"}}},
        [],
    )

    assert "zero-based Python slice offsets" in prompt
    assert "expected_text` must equal the exact source substring character-for-character" in prompt
    assert "return an empty `patches` list" in prompt


###############################################################################
def test_revision_prompts_serialize_context_as_strict_json() -> None:
    prompt = planner_prompt(
        {"enabled": True, "nested": {"items": [1, "two"]}},
        ["read_session_context"],
    )

    assert '"enabled":true' in prompt
    assert "'enabled'" not in prompt
    assert "True" not in prompt


###############################################################################
def test_revision_plan_accepts_25_evident_issues_but_keeps_eight_task_bound() -> None:
    plan = RevisionAgentPlan.model_validate(
        {
            "instruction_profile": "Preserve all distinct evidence issues.",
            "evident_issues": [f"issue-{index}" for index in range(25)],
            "tasks": [],
            "expected_final_output_type": "revised_report",
        }
    )

    assert len(plan.evident_issues) == 25
    with pytest.raises(ValidationError):
        RevisionAgentPlan.model_validate(
            {
                "instruction_profile": "Too many tasks.",
                "evident_issues": [],
                "tasks": [
                    {
                        "task_id": f"task-{index}",
                        "priority": "low",
                        "objective": "Review.",
                        "stop_criteria": "Reviewed.",
                    }
                    for index in range(9)
                ],
                "expected_final_output_type": "revised_report",
            }
        )


###############################################################################
def test_revision_error_payload_persists_sanitized_provider_status() -> None:
    error = LLMError(
        "Cloud provider returned HTTP 530",
        error_code="upstream_error",
        retryable=True,
        provider="opencode_go",
        model="deepseek-v4-flash",
        operation="structured_output",
        status_code=530,
        request_id="req-revision-530",
        provider_detail="api_key=secret-value",
    )

    payload = revision_error_payload(error)

    assert payload["error_code"] == "upstream_error"
    assert payload["retryable"] is True
    assert payload["status_code"] == 530
    assert payload["provider"] == "opencode_go"
    assert payload["model"] == "deepseek-v4-flash"
    assert payload["request_id"] == "req-revision-530"
    assert "secret-value" not in str(payload)
    assert "provider_detail" not in payload


###############################################################################
def test_structured_parse_failure_is_retryable_and_keeps_details_private() -> None:
    runtime = RevisionAgentRuntime(
        provider="opencode_go",
        model="deepseek-v4-flash",
    )
    error = RuntimeError(
        "Structured parsing failed: private-response-fragment did not match schema"
    )

    step_payload = revision_error_payload(error, runtime=runtime)
    run_payload = revision_error_payload(
        error,
        runtime=runtime,
        fallback_message="Revision processing failed. Retry the revision if needed.",
    )

    assert step_payload["retryable"] is True
    assert step_payload["message"] == (
        "The provider response did not match the required structure after repair."
    )
    assert run_payload["retryable"] is True
    assert run_payload["message"] == (
        "Revision processing failed. Retry the revision if needed."
    )
    assert step_payload["provider"] == runtime.provider
    assert step_payload["model"] == runtime.model
    assert "private-response-fragment" not in str(step_payload)


###############################################################################
def test_revision_context_exposes_exact_section_offsets_and_truncation_state() -> None:
    report = "# Summary\nSupported.\n\n## Global Conclusion\nReview required.\n\n# Follow-up\nPending."
    context = build_revision_context(
        session={"session_id": 10, "report": report},
        manual_edits=[],
        lineage=[],
        selected_text=None,
        instruction=None,
        input_budget=100000,
    )

    canonical = context["review_target"]["official_report"]
    conclusion = next(
        section
        for section in canonical["sections"]
        if section["heading"] == "Global Conclusion"
    )
    assert canonical["editability"] == {
        "available": True,
        "editable": True,
        "reason": "available",
        "source_length": len(report),
    }
    assert report[conclusion["start"] : conclusion["end"]] == conclusion["text"]
    assert report[conclusion["start"] : conclusion["end"]].startswith(
        "## Global Conclusion"
    )

    truncated_report = "x" * 20001
    truncated_context = build_revision_context(
        session={"session_id": 11, "report": truncated_report},
        manual_edits=[],
        lineage=[],
        selected_text=None,
        instruction=None,
        input_budget=100000,
    )
    truncated = truncated_context["review_target"]["official_report"]
    assert truncated["editability"]["reason"] == "truncated"
    assert truncated["editability"]["editable"] is False
    assert truncated["source_length"] == len(truncated_report)


###############################################################################
@pytest.mark.parametrize("report", ["Canonical report.", ""])
def test_revision_context_always_includes_report_editability(report: str) -> None:
    context = build_revision_context(
        session={"session_id": 12, "report": report},
        manual_edits=[],
        lineage=[],
        selected_text=None,
        instruction=None,
        input_budget=100000,
    )

    editability = context["review_target"]["official_report"]["editability"]
    assert editability["available"] is bool(report)
    assert editability["editable"] is bool(report)
    assert editability["source_length"] == len(report)


###############################################################################
@pytest.mark.parametrize("prefix", ["", "Read the session context once, then "])
def test_revision_runner_does_not_auto_append_when_canonical_context_is_truncated(
    prefix: str,
) -> None:
    request = SessionRevisionRequest(
        revision_instruction=prefix
        + "Append exactly this sentence to the revised report: Human review is required."
    )
    draft = RevisionDraftResult(
        revised_report_text="Canonical report.",
        patches=[],
    )

    normalized, applied = RevisionAgentRunner._normalize_draft(
        source_report="Canonical report.",
        draft=draft,
        request=request,
        canonical_report_editability={
            "available": True,
            "editable": False,
            "reason": "truncated",
        },
    )

    assert applied == "Canonical report."
    assert normalized.patches == []
    assert any("not fully available" in issue for issue in normalized.unresolved_issues)


###############################################################################
@pytest.mark.parametrize("prefix", ["", "Read the session context once, then "])
def test_requested_append_sentence_is_extracted_from_explicit_instruction(
    prefix: str,
) -> None:
    instruction = (
        prefix + "Append exactly this sentence to the revised report: "
        "Reviewer instruction check: human clinical review is required before reuse. "
        "Preserve all existing clinical facts and sections."
    )

    assert _requested_append_sentence(instruction) == (
        "Reviewer instruction check: human clinical review is required before reuse."
    )
    assert _requested_append_sentence("Focus on unsupported claims.") is None
    assert _requested_append_sentence("Do not " + instruction) is None
    normalized, applied = RevisionAgentRunner._normalize_draft(
        source_report="Canonical report.",
        draft=RevisionDraftResult(revised_report_text="Canonical report.", patches=[]),
        request=SessionRevisionRequest(revision_instruction=instruction),
        canonical_report_editability={"available": True, "editable": True},
    )
    assert applied == (
        "Canonical report.\n\n"
        "Reviewer instruction check: human clinical review is required before reuse."
    )
    assert normalized.revised_report_text == applied


###############################################################################
def test_revision_context_preserves_long_canonical_report() -> None:
    report = "Canonical report text. " * 700
    context = build_revision_context(
        session={
            "session_id": 10,
            "report": report,
            "result_payload": {"report": report},
        },
        manual_edits=[],
        lineage=[],
        selected_text=None,
        instruction=None,
        input_budget=100000,
    )

    canonical = context["review_target"]["official_report"]
    assert canonical["text"] == report
    assert canonical["truncated"] is False
    assert canonical["sha256"]


###############################################################################
def test_revision_agent_assigns_stage_specific_generation_purposes(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    calls: list[GenerationPurpose] = []

    def structured_call(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs["purpose"])
        return fake_issue_scan_call(**kwargs)

    runner = build_runner(serializer, structured_call=structured_call)
    runtime = RevisionAgentRuntime(provider="ollama", model="revision-model")
    for schema, purpose in (
        (RevisionAgentPlan, GenerationPurpose.REVISION_PLANNING),
        (RevisionAgentToolCall, GenerationPurpose.REVISION_TOOL_SELECTION),
        (RevisionDraftResult, GenerationPurpose.REVISION_EDITING),
        (RevisionAgentQaResult, GenerationPurpose.REVISION_QA),
    ):
        runner._call_schema(runtime, "{}", schema, purpose=purpose)

    runner._run_structured_scan(runtime=runtime, user_prompt="{}")

    assert calls == [
        GenerationPurpose.REVISION_PLANNING,
        GenerationPurpose.REVISION_TOOL_SELECTION,
        GenerationPurpose.REVISION_EDITING,
        GenerationPurpose.REVISION_QA,
        GenerationPurpose.REVISION_SCAN,
    ]


###############################################################################
def test_revision_issue_scan_allows_bounded_provider_repair_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    provider_factory: dict[str, object] = {}


    ###############################################################################
    class FakeProvider:

        # -------------------------------------------------------------------------
        async def llm_structured_call(self, **kwargs: object) -> RevisionIssueScanResult:
            captured.update(kwargs)
            return RevisionIssueScanResult(summary="No issues detected.")

    monkeypatch.setattr(
        revision_agent_module,
        "select_llm_provider",
        lambda **kwargs: (provider_factory.update(kwargs) or FakeProvider()),
    )
    runner = object.__new__(RevisionAgentRunner)
    runner.structured_call = None

    result = runner._run_structured_scan(
        runtime=RevisionAgentRuntime(
            provider="opencode_go",
            model="deepseek-v4-flash",
        ),
        user_prompt="{}",
    )

    assert result.summary == "No issues detected."
    assert captured["max_repair_attempts"] == 3
    assert captured["purpose"] is GenerationPurpose.REVISION_SCAN
    assert REVISION_PROVIDER_MAX_RETRIES == 2
    assert provider_factory["max_retries"] == 2


###############################################################################
def test_revision_job_persists_issue_scan_step_and_artifact(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    jobs = JobManager()
    service = build_service(serializer, jobs)
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=fake_issue_scan_call,
    )

    started = service.start_revision_job(
        session_id,
        SessionRevisionRequest(
            revision_instruction="Focus on unsupported claims.",
        ),
    )
    assert started["status"] in {"running", "completed"}
    assert started["job_type"] == service.REVISION_JOB_TYPE
    assert started["result"]["pipeline_run_id"]

    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision job did not complete")

    pipeline_run_id = started["result"]["pipeline_run_id"]
    run = service.get_revision_run(pipeline_run_id)
    assert run is not None
    assert run["status"] == "completed"
    assert run["revision_mode"] == "agentic_revision"

    steps = service.list_revision_steps(pipeline_run_id)
    assert len(steps) >= 1
    task_step = next(
        step for step in steps if step["step_name"].startswith("revision_agent_task_")
    )
    assert task_step["output_payload"]["observations"] == []
    result = service.get_revision_job_status(started["job_id"])["result"]
    assert result["revision_status"] == "requires_human_review"
    assert result["revised_session_id"] is None
    assert result["repair_attempt"] == 1
    # Once the job record is gone, the persisted run still reports success.
    jobs.clear_finished_jobs()
    recovered = service.get_revision_job_status(started["job_id"])
    assert recovered is not None
    assert recovered["status"] == "completed"
    assert recovered["error"] is None
    source_session = serializer.clinical_session_repository.get_session_detail(session_id)
    assert source_session is not None
    assert source_session["report"] == "Possible DILI from amoxicillin."

    revision_version_id = int(started["result"]["revision_version_id"])
    artifacts = service.list_revision_artifacts(
        session_id,
        version_id=revision_version_id,
    )
    assert len(artifacts) >= 4
    assert {item["artifact_key"] for item in artifacts} >= {
        "revision_agent_context",
        "revision_agent_plan",
        "revision_agent_draft_report",
        "revision_agent_qa",
    }


###############################################################################
def test_revision_job_persists_job_identity_before_worker_start(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    observed: dict[str, Any] = {}


    ###############################################################################
    class ObservingJobManager(JobManager):

        # -------------------------------------------------------------------------
        def start_job(self, *args: Any, **kwargs: Any) -> str:
            pipeline_run_id = str(kwargs["kwargs"]["pipeline_run_id"])
            run = serializer.session_revision_repository.get_revision_run(
                pipeline_run_id
            )
            assert run is not None
            observed["run_job_id"] = run["configuration"].get("job_id")
            version_id = int(kwargs["kwargs"]["revision_version_id"])
            version = serializer.session_revision_repository.get_session_version_detail(
                session_id,
                version_id=version_id,
            )
            assert version is not None
            observed["version_job_id"] = version["version"]["model_configuration"].get(
                "job_id"
            )
            observed["version_revision_id"] = version["version"][
                "model_configuration"
            ].get("revision_version_id")
            observed["requested_job_id"] = kwargs.get("job_id")
            return super().start_job(*args, **kwargs)

    jobs = ObservingJobManager()
    service = build_service(serializer, jobs)
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=fake_issue_scan_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision job did not complete")

    assert observed == {
        "run_job_id": started["job_id"],
        "version_job_id": started["job_id"],
        "version_revision_id": started["result"]["revision_version_id"],
        "requested_job_id": started["job_id"],
    }


###############################################################################
def test_revision_repairs_noop_draft_once_before_accepting_validated_patch(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    draft_calls = 0

    def structured_call(**kwargs: Any) -> dict[str, Any]:
        nonlocal draft_calls
        if kwargs["schema"].__name__ != "RevisionDraftResult":
            return fake_issue_scan_call(**kwargs)
        draft_calls += 1
        if draft_calls == 1:
            return fake_issue_scan_call(**kwargs)
        source = "Possible DILI from amoxicillin."
        replacement = "Clinician review required: Possible DILI from amoxicillin."
        return {
            "revised_report_text": "",
            "patches": [
                {
                    "start": 0,
                    "end": len(source),
                    "replacement": replacement,
                    "expected_text": source,
                    "evidence_references": ["dili_evidence_bundle"],
                }
            ],
            "changed_sections": ["final_report"],
            "unchanged_sections": [],
            "unresolved_issues": [],
            "human_review_requirements": ["Clinical review required."],
            "entity_change_proposals": [],
        }

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=structured_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision repair job did not complete")

    result = status["result"]
    assert result["revision_status"] == "llm_qa_passed"
    assert result["repair_attempt"] == 1
    assert result["revised_session_id"] is not None
    artifacts = service.list_revision_artifacts(
        session_id,
        version_id=int(result["revision_version_id"]),
    )
    assert {item["artifact_key"] for item in artifacts} >= {
        "revision_agent_draft_report_repair",
        "revision_agent_qa_repair",
    }
    steps = service.list_revision_steps(started["result"]["pipeline_run_id"])
    editor_steps = [step for step in steps if step["step_name"] == "revision_agent_editor"]
    qa_steps = [step for step in steps if step["step_name"] == "revision_agent_qa"]
    assert [step["attempt_number"] for step in editor_steps] == [1, 2]
    assert [step["attempt_number"] for step in qa_steps] == [1, 2]
    source_session = serializer.clinical_session_repository.get_session_detail(session_id)
    revised_session = serializer.clinical_session_repository.get_session_detail(
        int(result["revised_session_id"])
    )
    assert source_session is not None
    assert revised_session is not None
    assert source_session["report"] == "Possible DILI from amoxicillin."
    assert revised_session["report"] == (
        "Clinician review required: Possible DILI from amoxicillin."
    )


###############################################################################
def test_revision_persists_deterministic_patch_when_model_text_differs(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=fake_mismatched_patch_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision job did not complete")

    result = status["result"]
    assert result["revision_status"] == "llm_qa_passed"
    assert result["revised_session_id"] is not None
    artifacts = service.list_revision_artifacts(
        session_id,
        version_id=int(result["revision_version_id"]),
    )
    draft = next(
        item
        for item in artifacts
        if item["artifact_key"] == "revision_agent_draft_report"
    )
    assert draft["payload"]["revised_report_text"] == (
        "Clinician review required: Possible DILI from amoxicillin."
    )
    assert any(
        "deterministic patch output" in issue
        for issue in draft["payload"]["unresolved_issues"]
    )
    revised_session = serializer.clinical_session_repository.get_session_detail(
        int(result["revised_session_id"])
    )
    assert revised_session is not None
    assert revised_session["report"] == draft["payload"]["revised_report_text"]
    assert revised_session["sections"]["drugs"] == "Amoxicillin started 2026-01-01."


###############################################################################
def test_accepted_revision_reload_and_subsequent_revision_preserve_lineage(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    original_version = serializer.session_revision_repository.get_version_record_for_session(
        session_id
    )
    assert original_version is not None

    first_source = "Possible DILI from amoxicillin."
    first_replacement = "Clinician review required: Possible DILI from amoxicillin."
    second_replacement = "Clinician review required before reuse: Possible DILI from amoxicillin."

    def patch_call(source: str, replacement: str) -> Any:
        def structured_call(**kwargs: Any) -> dict[str, Any]:
            if kwargs["schema"].__name__ != "RevisionDraftResult":
                return fake_issue_scan_call(**kwargs)
            return {
                "revised_report_text": "",
                "patches": [
                    {
                        "start": 0,
                        "end": len(source),
                        "replacement": replacement,
                        "expected_text": source,
                        "evidence_references": ["dili_evidence_bundle"],
                    }
                ],
                "changed_sections": ["final_report"],
                "unchanged_sections": [],
                "unresolved_issues": [],
                "human_review_requirements": ["Clinical review required."],
                "entity_change_proposals": [],
            }

        return structured_call

    first_service = build_service(serializer, JobManager())
    first_service.revision_agent_runner = build_runner(
        serializer,
        structured_call=patch_call(first_source, first_replacement),
    )
    first_started = first_service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        first_status = first_service.get_revision_job_status(first_started["job_id"])
        if first_status and first_status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("First accepted revision did not complete")

    first_result = first_status["result"]
    assert first_result["revision_status"] == "llm_qa_passed"
    accepted_session_id = int(first_result["revised_session_id"])
    accepted_version = serializer.session_revision_repository.get_version_record_for_session(
        accepted_session_id
    )
    assert accepted_version is not None
    assert accepted_version["session_id"] == accepted_session_id
    first_run = first_service.get_revision_run(first_result["pipeline_run_id"])
    assert first_run is not None
    assert first_run["source_version_id"] == original_version["version_id"]

    reloaded_service = build_service(serializer, JobManager())
    reloaded_session = reloaded_service.get_session_detail(accepted_session_id)
    assert reloaded_session is not None
    assert reloaded_session["report"] == first_replacement
    reloaded_service.revision_agent_runner = build_runner(
        serializer,
        structured_call=patch_call(first_replacement, second_replacement),
    )
    second_started = reloaded_service.start_revision_job(
        accepted_session_id,
        SessionRevisionRequest(
            revision_instruction="Clarify the report conclusion before reuse."
        ),
    )
    for _ in range(50):
        second_status = reloaded_service.get_revision_job_status(second_started["job_id"])
        if second_status and second_status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Subsequent accepted revision did not complete")

    second_result = second_status["result"]
    assert second_result["revision_status"] == "llm_qa_passed"
    second_run = reloaded_service.get_revision_run(second_result["pipeline_run_id"])
    assert second_run is not None
    assert second_run["source_version_id"] == accepted_version["version_id"]
    second_session = reloaded_service.get_session_detail(
        int(second_result["revised_session_id"])
    )
    assert second_session is not None
    assert second_session["report"] == second_replacement
    original_session = reloaded_service.get_session_detail(session_id)
    assert original_session is not None
    assert original_session["report"] == first_source


###############################################################################
def test_revision_safety_gate_keeps_rechallenge_draft_out_of_sessions(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=fake_unsafe_revision_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision safety-gated job did not complete")

    result = status["result"]
    assert result["revision_status"] == "qa_failed"
    assert result["revised_session_id"] is None
    artifacts = service.list_revision_artifacts(
        session_id,
        version_id=int(result["revision_version_id"]),
    )
    qa = next(item for item in artifacts if item["artifact_key"] == "revision_agent_qa")
    assert qa["status"] == "qa_failed"
    assert any(
        "rechallenge" in issue.lower() for issue in qa["payload"]["blocking_issues"]
    )
    version_detail = serializer.session_revision_repository.get_session_version_detail(
        session_id,
        version_id=int(result["revision_version_id"]),
    )
    assert version_detail is not None
    assert version_detail["version"]["session_id"] is None
    assert version_detail["version"]["version_status"] == "qa_failed"


###############################################################################
def test_revision_agent_recovers_from_invalid_tool_arguments(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    tool_decisions = 0

    def structured_call(**kwargs: Any) -> dict[str, Any]:
        nonlocal tool_decisions
        if kwargs["schema"].__name__ != "RevisionAgentToolCall":
            return fake_issue_scan_call(**kwargs)
        tool_decisions += 1
        if tool_decisions == 1:
            return {
                "tool_name": "get_livertox_excerpt",
                "arguments": {},
                "rationale": "Inspect the suspected drug evidence.",
                "task_complete": False,
            }
        return {
            "tool_name": "read_session_context",
            "arguments": {},
            "rationale": "Continue after correcting invalid tool input.",
            "task_complete": True,
        }

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=structured_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision job did not recover from invalid tool input")

    steps = service.list_revision_steps(started["result"]["pipeline_run_id"])
    task_step = next(
        step for step in steps if step["step_name"].startswith("revision_agent_task_")
    )
    observation = task_step["output_payload"]["observations"][0]["observation"]
    assert observation == {
        "error": "Tool ids must be positive integers.",
        "invalid_tool_input": True,
    }


###############################################################################
def test_revision_uses_latest_manual_edit_version(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)

    serializer.session_revision_repository.update_current_report_text_with_manual_audit(
        session_id,
        expected_version=serializer.clinical_session_repository.get_session_detail(
            session_id
        )["version"],
        report_text="Manually corrected DILI report.",
        edited_fields=["report_text"],
        reviewer_note="Corrected wording.",
        edited_by="Unit test",
        metadata={},
    )

    version = serializer.session_revision_repository.get_version_record_for_session(
        session_id
    )

    assert version is not None
    assert version["version_number"] == 2
    assert version["revision_kind"] == "manual_edit"

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=fake_issue_scan_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())

    assert started["job_type"] == service.REVISION_JOB_TYPE
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision job did not complete")

    artifacts = service.list_revision_artifacts(
        session_id,
        version_id=int(started["result"]["revision_version_id"]),
    )
    context_artifact = next(
        item for item in artifacts if item["artifact_key"] == "revision_agent_context"
    )
    assert len(context_artifact["payload"]["audit"]["manual_edits"]) == 1
    assert (
        context_artifact["payload"]["audit"]["manual_edits"][0]["current_version_id"]
        == version["version_id"]
    )
    assert context_artifact["payload"]["audit"]["version_lineage"]


###############################################################################
def test_manual_edit_skips_orphaned_revision_version_numbers(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)

    serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note="First failed revision.",
        configuration={"model": "deepseek-v4-flash"},
        pipeline_run_id="failed-revision-1",
    )
    serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note="Second failed revision.",
        configuration={"model": "deepseek-v4-flash"},
        pipeline_run_id="failed-revision-2",
    )

    serializer.session_revision_repository.update_current_report_text_with_manual_audit(
        session_id,
        expected_version=serializer.clinical_session_repository.get_session_detail(
            session_id
        )["version"],
        report_text="Manually corrected after failed revisions.",
        edited_fields=["report_text"],
        reviewer_note="Corrected wording.",
        edited_by="Unit test",
        metadata={},
    )

    version = serializer.session_revision_repository.get_version_record_for_session(
        session_id
    )
    assert version is not None
    assert version["version_number"] == 4
    assert version["revision_kind"] == "manual_edit"


###############################################################################
class SlowRevisionRunner:

    # -------------------------------------------------------------------------
    def run_agentic(self, **_kwargs: Any) -> dict[str, Any]:
        time.sleep(0.4)
        return {}


###############################################################################
class FailingRevisionRunner:

    # -------------------------------------------------------------------------
    def run_agentic(self, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Synthetic revision failure")


###############################################################################
def test_running_revision_persists_job_recovery_metadata(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = SlowRevisionRunner()

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    version_id = int(started["result"]["revision_version_id"])
    version_detail = serializer.session_revision_repository.get_session_version_detail(
        session_id,
        version_id=version_id,
    )
    assert version_detail is not None
    configuration = version_detail["version"]["model_configuration"]
    assert configuration["job_id"] == started["job_id"]
    assert configuration["pipeline_run_id"] == started["result"]["pipeline_run_id"]

    for _ in range(20):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] != "running":
            break
        time.sleep(0.05)


###############################################################################
def test_failed_revision_marks_persisted_run_failed(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = FailingRevisionRunner()

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    pipeline_run_id = started["result"]["pipeline_run_id"]
    for _ in range(20):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "failed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision job did not fail")

    run = service.get_revision_run(pipeline_run_id)
    assert run is not None
    assert run["status"] == "failed"
    assert run["error"]["message"] == (
        "Revision processing failed. Retry the revision if needed."
    )
    assert run["error"]["provider"] == run["configuration"]["model_provider"]
    assert run["error"]["model"] == run["configuration"]["model_name"]
    assert run["error"]["retryable"] is False


###############################################################################
def test_unattributed_retryable_revision_failure_keeps_runtime_metadata(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)


    ###############################################################################
    class RetryableFailure(RuntimeError):
        retryable = True


    ###############################################################################
    class RetryableRevisionRunner:

        # -------------------------------------------------------------------------
        def run_agentic(self, **_kwargs: Any) -> dict[str, Any]:
            raise RetryableFailure("Transient provider failure")

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = RetryableRevisionRunner()
    started = service.start_revision_job(session_id, SessionRevisionRequest())
    pipeline_run_id = started["result"]["pipeline_run_id"]
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "failed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Retryable revision failure did not fail")

    run = service.get_revision_run(pipeline_run_id)
    assert run is not None
    assert run["error"]["message"] == (
        "Revision processing failed. Retry the revision if needed."
    )
    assert run["error"]["provider"] == run["configuration"]["model_provider"]
    assert run["error"]["model"] == run["configuration"]["model_name"]
    assert run["error"]["retryable"] is True
    assert "Transient provider failure" not in run["error"]["message"]


###############################################################################
def test_revision_provider_failure_persists_sanitized_retry_metadata(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)

    def failing_provider_call(**_: Any) -> dict[str, Any]:
        raise LLMError(
            "Cloud provider returned HTTP 503",
            error_code="upstream_error",
            retryable=True,
            provider="opencode_go",
            model="deepseek-v4-flash",
            operation="structured_output",
            status_code=503,
            request_id="req-revision-503",
            provider_detail="authorization=Bearer secret-value",
        )

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=failing_provider_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "failed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Provider failure job did not fail")

    run = service.get_revision_run(started["result"]["pipeline_run_id"])
    assert run is not None
    assert run["error"]["error_code"] == "upstream_error"
    assert run["error"]["retryable"] is True
    assert run["error"]["status_code"] == 503
    assert run["error"]["provider"] == "opencode_go"
    assert run["error"]["model"] == "deepseek-v4-flash"
    assert "secret-value" not in str(run["error"])
    assert "provider_detail" not in run["error"]
    steps = service.list_revision_steps(started["result"]["pipeline_run_id"])
    planner_step = next(
        step for step in steps if step["step_name"] == "revision_agent_planner"
    )
    assert planner_step["error"]["status_code"] == 503
    assert planner_step["error"]["retryable"] is True


###############################################################################
def test_revision_timeout_persists_retryable_provider_metadata(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)

    def timed_out_provider_call(**_: Any) -> dict[str, Any]:
        raise LLMTimeout(
            provider="ollama",
            model="qwen3.5:9b",
            operation="revision_agent_planner",
        )

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=timed_out_provider_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "failed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision timeout job did not fail")

    pipeline_run_id = started["result"]["pipeline_run_id"]
    run = service.get_revision_run(pipeline_run_id)
    assert run is not None
    assert run["error"] == {
        "message": (
            "Check the provider connection, credentials, rate limits, or "
            "transient service status. Detail: ollama failed qwen3.5:9b "
            "during revision_agent_planner"
        ),
        "error_type": "LLMTimeout",
        "error_code": "timeout",
        "retryable": True,
        "status_code": None,
        "provider": "ollama",
        "model": "qwen3.5:9b",
        "operation": "revision_agent_planner",
    }
    planner_step = next(
        step
        for step in service.list_revision_steps(pipeline_run_id)
        if step["step_name"] == "revision_agent_planner"
    )
    assert planner_step["error"] == run["error"]
    source = serializer.clinical_session_repository.get_session_detail(session_id)
    assert source is not None
    assert source["report"] == "Possible DILI from amoxicillin."


###############################################################################
def test_service_cancellation_preserves_source_and_allows_retry_after_worker_exit(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    planner_started = threading.Event()
    release_planner = threading.Event()

    def blocking_provider_call(**kwargs: Any) -> dict[str, Any]:
        if kwargs["schema"].__name__ == "RevisionAgentPlan":
            planner_started.set()
            if not release_planner.wait(timeout=5):
                raise RuntimeError("Synthetic planner release was not signalled")
        return fake_issue_scan_call(**kwargs)

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=blocking_provider_call,
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    pipeline_run_id = started["result"]["pipeline_run_id"]
    assert planner_started.wait(timeout=2)

    running = service.get_revision_job_status(started["job_id"])
    assert running is not None
    assert running["status"] == "running"
    assert service.cancel_revision_job(started["job_id"]) is True

    cancellation_snapshot = service.get_revision_job_status(started["job_id"])
    assert cancellation_snapshot is not None
    assert cancellation_snapshot["status"] == "running"
    assert cancellation_snapshot["stop_requested"] is True
    cancelled_run = service.get_revision_run(pipeline_run_id)
    assert cancelled_run is not None
    assert cancelled_run["status"] == "cancelled"

    with pytest.raises(SessionRevisionConflictError):
        service.retry_revision_job(pipeline_run_id)

    source_before_retry = service.get_session_detail(session_id)
    assert source_before_retry is not None
    release_planner.set()
    try:
        for _ in range(50):
            terminal = service.get_revision_job_status(started["job_id"])
            if terminal and terminal["status"] in {"cancelled", "failed", "completed"}:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Cancelled revision worker did not exit")

        assert terminal is not None
        assert terminal["status"] == "cancelled"
        steps = service.list_revision_steps(pipeline_run_id)
        planner_step = next(
            step for step in steps if step["step_name"] == "revision_agent_planner"
        )
        assert planner_step["status"] == "cancelled"

        retry_started = service.retry_revision_job(pipeline_run_id)
        assert retry_started["result"]["pipeline_run_id"] != pipeline_run_id
        for _ in range(50):
            retry_status = service.get_revision_job_status(retry_started["job_id"])
            if retry_status and retry_status["status"] == "completed":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Revision retry after cancellation did not complete")
        assert retry_status is not None
        assert retry_status["result"]["revision_status"] == "requires_human_review"
    finally:
        release_planner.set()

    source_after_retry = service.get_session_detail(session_id)
    assert source_after_retry is not None
    assert source_after_retry["report"] == source_before_retry["report"]


###############################################################################
def test_missing_revision_worker_is_recoverable_and_retry_preserves_source(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    source_version = serializer.session_revision_repository.get_version_record_for_session(
        session_id
    )
    assert source_version is not None

    pipeline_run_id = "orphaned-revision-run"
    job_id = "orphaned-revision-job"
    configuration = {
        "job_id": job_id,
        "pipeline_run_id": pipeline_run_id,
        "model_provider": "ollama",
        "model_name": "qwen3.5:9b",
        "metadata": {"origin": "recovery-test"},
        "agent": {
            "agent_revision_id": serializer.agent_repository.get_default()["revision"][
                "id"
            ]
        },
    }
    shell = serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note="Recover an interrupted revision.",
        configuration=configuration,
        pipeline_run_id=pipeline_run_id,
        source_version_id=int(source_version["version_id"]),
    )
    assert shell is not None
    serializer.session_revision_repository.create_or_update_revision_run(
        pipeline_run_id=pipeline_run_id,
        session_id=session_id,
        root_session_id=int(source_version["root_session_id"]),
        source_version_id=int(source_version["version_id"]),
        target_revision_version_id=int(shell["revision_version_id"]),
        revision_mode="agentic_revision",
        revision_kind="llm_assisted_revision",
        configuration=configuration,
        reviewer_note="Recover an interrupted revision.",
        status="running",
        initiated_by="revision_agent",
        actor_source="system",
        actor_confidence="system",
    )

    service = build_service(serializer, JobManager())
    missing_worker = service.get_revision_job_status(job_id)

    assert missing_worker is not None
    assert missing_worker["status"] == "failed"
    assert missing_worker["result"] == {
        "recoverable": True,
        "pipeline_run_id": pipeline_run_id,
        "revision_version_id": shell["revision_version_id"],
    }
    assert "worker is no longer available" in missing_worker["error"]
    failed_run = service.get_revision_run(pipeline_run_id)
    assert failed_run is not None
    assert failed_run["status"] == "failed"
    assert failed_run["error"] == {
        "message": "Revision job worker is no longer available. Reload the persisted revision run and retry if needed."
    }

    source_before_retry = service.get_session_detail(session_id)
    assert source_before_retry is not None
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=fake_mismatched_patch_call,
    )
    retry_started = service.retry_revision_job(pipeline_run_id)
    for _ in range(50):
        retry_status = service.get_revision_job_status(retry_started["job_id"])
        if retry_status and retry_status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision retry did not complete")

    assert retry_status is not None
    assert retry_status["result"]["revision_status"] == "llm_qa_passed"
    assert retry_status["result"]["pipeline_run_id"] != pipeline_run_id
    source_after_retry = service.get_session_detail(session_id)
    assert source_after_retry is not None
    assert source_after_retry["report"] == source_before_retry["report"]


###############################################################################
def test_startup_reconciles_orphaned_revision_after_process_restart(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    source_version = serializer.session_revision_repository.get_version_record_for_session(
        session_id
    )
    assert source_version is not None

    pipeline_run_id = "restart-revision-run"
    job_id = "restart-job"
    configuration = {
        "job_id": job_id,
        "pipeline_run_id": pipeline_run_id,
        "model_provider": "ollama",
        "model_name": "qwen3.5:9b",
        "metadata": {"origin": "process-restart-test"},
        "agent": {
            "agent_revision_id": serializer.agent_repository.get_default()["revision"][
                "id"
            ]
        },
    }
    shell = serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note="Recover after a backend restart.",
        configuration=configuration,
        pipeline_run_id=pipeline_run_id,
        source_version_id=int(source_version["version_id"]),
    )
    assert shell is not None
    serializer.session_revision_repository.create_or_update_revision_run(
        pipeline_run_id=pipeline_run_id,
        session_id=session_id,
        root_session_id=int(source_version["root_session_id"]),
        source_version_id=int(source_version["version_id"]),
        target_revision_version_id=int(shell["revision_version_id"]),
        revision_mode="agentic_revision",
        revision_kind="llm_assisted_revision",
        configuration=configuration,
        reviewer_note="Recover after a backend restart.",
        status="running",
        initiated_by="revision_agent",
        actor_source="system",
        actor_confidence="system",
    )
    serializer.session_revision_repository.start_revision_step(
        pipeline_run_id=pipeline_run_id,
        step_name="revision_agent_planner",
        step_index=1,
        step_count=3,
    )

    recovered = reconcile_interrupted_revision_jobs(
        JobManager(),
        repository=serializer.session_revision_repository,
    )

    assert [item["pipeline_run_id"] for item in recovered] == [pipeline_run_id]
    recovered_run = serializer.session_revision_repository.get_revision_run(
        pipeline_run_id
    )
    assert recovered_run is not None
    assert recovered_run["status"] == "failed"
    assert recovered_run["error"] == {
        "message": "Revision job worker is no longer available. Reload the persisted revision run and retry if needed."
    }
    steps = serializer.session_revision_repository.list_revision_steps(pipeline_run_id)
    assert [step["status"] for step in steps] == ["failed"]
    assert steps[0]["error"] == recovered_run["error"]

    source_before_retry = serializer.clinical_session_repository.get_session_detail(
        session_id
    )
    assert source_before_retry is not None
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=fake_mismatched_patch_call,
    )
    retry_started = service.retry_revision_job(pipeline_run_id)
    for _ in range(50):
        retry_status = service.get_revision_job_status(retry_started["job_id"])
        if retry_status and retry_status["status"] == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision retry after process restart did not complete")

    assert retry_status is not None
    assert retry_status["result"]["revision_status"] == "llm_qa_passed"
    source_after_retry = serializer.clinical_session_repository.get_session_detail(
        session_id
    )
    assert source_after_retry is not None
    assert source_after_retry["report"] == source_before_retry["report"]


###############################################################################
def test_revision_tool_failure_fails_closed_without_leaking_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)

    def failing_tool(*_: Any, **__: Any) -> object:
        raise RuntimeError("Tool backend failed: secret=tool-secret")

    monkeypatch.setattr(
        revision_agent_module.RevisionToolRegistry,
        "execute",
        failing_tool,
    )

    def structured_call(**kwargs: Any) -> dict[str, Any]:
        if kwargs["schema"].__name__ == "RevisionAgentToolCall":
            return {
                "tool_name": "read_session_context",
                "arguments": {},
                "rationale": "Read the session evidence before editing.",
                "task_complete": False,
            }
        return fake_issue_scan_call(**kwargs)

    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer,
        structured_call=structured_call,
    )
    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(50):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] == "failed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision tool failure did not fail closed")

    pipeline_run_id = started["result"]["pipeline_run_id"]
    run = service.get_revision_run(pipeline_run_id)
    assert run is not None
    assert run["status"] == "failed"
    assert run["error"]["message"] == (
        "Revision processing failed. Retry the revision if needed."
    )
    assert run["error"]["provider"] == run["configuration"]["model_provider"]
    assert run["error"]["model"] == run["configuration"]["model_name"]
    assert "tool-secret" not in str(run["error"])
    steps = service.list_revision_steps(pipeline_run_id)
    task_step = next(
        step for step in steps if step["step_name"] == "revision_agent_task_1"
    )
    assert task_step["status"] == "failed"
    assert "tool-secret" not in str(task_step["error"])
    source = serializer.clinical_session_repository.get_session_detail(session_id)
    assert source is not None
    assert source["report"] == "Possible DILI from amoxicillin."


###############################################################################
def test_cancelled_revision_finalizes_version_and_steps(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    source_version = (
        serializer.session_revision_repository.get_version_record_for_session(
            session_id
        )
    )
    assert source_version is not None
    pipeline_run_id = "cancelled-revision-run"
    shell = serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note="Synthetic cancellation validation.",
        configuration={"job_id": "cancelled-job"},
        pipeline_run_id=pipeline_run_id,
    )
    assert shell is not None
    serializer.session_revision_repository.create_or_update_revision_run(
        pipeline_run_id=pipeline_run_id,
        session_id=session_id,
        root_session_id=session_id,
        source_version_id=int(source_version["version_id"]),
        target_revision_version_id=int(shell["revision_version_id"]),
        revision_mode="agentic_revision",
        revision_kind="llm_assisted_revision",
        configuration={"job_id": "cancelled-job"},
        reviewer_note="Synthetic cancellation validation.",
        status="running",
    )
    serializer.session_revision_repository.start_revision_step(
        pipeline_run_id=pipeline_run_id,
        step_name="revision_agent_task_1",
        step_index=1,
        step_count=1,
    )

    serializer.session_revision_repository.cancel_revision_run(
        pipeline_run_id=pipeline_run_id
    )

    run = serializer.session_revision_repository.get_revision_run(pipeline_run_id)
    assert run is not None
    assert run["status"] == "cancelled"
    version_detail = serializer.session_revision_repository.get_session_version_detail(
        session_id,
        version_id=int(shell["revision_version_id"]),
    )
    assert version_detail is not None
    assert version_detail["version"]["version_status"] == "cancelled"
    assert version_detail["version"]["llm_qa_status"] == "not_run"
    assert version_detail["version"]["session_id"] is None
    assert version_detail["version"]["completed_at"] is not None
    steps = serializer.session_revision_repository.list_revision_steps(pipeline_run_id)
    assert [step["status"] for step in steps] == ["cancelled"]

    serializer.session_revision_repository.complete_revision_step(
        pipeline_run_id=pipeline_run_id,
        step_name="revision_agent_task_1",
        attempt_number=1,
        output_summary={"late": True},
    )
    serializer.session_revision_repository.fail_revision_step(
        pipeline_run_id=pipeline_run_id,
        step_name="revision_agent_task_1",
        attempt_number=1,
        error={"message": "Late worker failure."},
    )
    serializer.session_revision_repository.fail_revision_run(
        pipeline_run_id=pipeline_run_id,
        error={"message": "Late worker failure."},
    )
    serializer.session_revision_repository.create_or_update_revision_run(
        pipeline_run_id=pipeline_run_id,
        session_id=session_id,
        root_session_id=session_id,
        source_version_id=int(source_version["version_id"]),
        target_revision_version_id=int(shell["revision_version_id"]),
        revision_mode="agentic_revision",
        revision_kind="llm_assisted_revision",
        configuration={"job_id": "cancelled-job", "late_worker": True},
        reviewer_note="Synthetic cancellation validation.",
        status="completed",
    )

    serializer.session_revision_repository.cancel_revision_run(
        pipeline_run_id=pipeline_run_id
    )
    run_after_retry = serializer.session_revision_repository.get_revision_run(
        pipeline_run_id
    )
    assert run_after_retry is not None
    assert run_after_retry["status"] == "cancelled"
    assert [
        step["status"]
        for step in serializer.session_revision_repository.list_revision_steps(
            pipeline_run_id
        )
    ] == ["cancelled"]


###############################################################################
def test_finalized_revision_wins_over_late_cancellation(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    source_version = (
        serializer.session_revision_repository.get_version_record_for_session(
            session_id
        )
    )
    assert source_version is not None
    pipeline_run_id = "finalized-before-cancel-run"
    shell = serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note="Synthetic finalization race validation.",
        configuration={"job_id": "finalized-before-cancel-job"},
        pipeline_run_id=pipeline_run_id,
        source_version_id=int(source_version["version_id"]),
    )
    assert shell is not None
    serializer.session_revision_repository.create_or_update_revision_run(
        pipeline_run_id=pipeline_run_id,
        session_id=session_id,
        root_session_id=session_id,
        source_version_id=int(source_version["version_id"]),
        target_revision_version_id=int(shell["revision_version_id"]),
        revision_mode="agentic_revision",
        revision_kind="llm_assisted_revision",
        configuration={"job_id": "finalized-before-cancel-job"},
        reviewer_note="Synthetic finalization race validation.",
        status="running",
    )

    serializer.session_revision_repository.finalize_revision_version(
        pipeline_run_id=pipeline_run_id,
        persisted_session_id=session_id,
        version_status="llm_qa_passed",
        llm_qa_status="passed",
        clinical_review_status="not_reviewed",
    )
    serializer.session_revision_repository.cancel_revision_run(
        pipeline_run_id=pipeline_run_id
    )

    run = serializer.session_revision_repository.get_revision_run(pipeline_run_id)
    assert run is not None
    assert run["status"] == "completed"
    version_detail = serializer.session_revision_repository.get_session_version_detail(
        session_id,
        version_id=int(shell["revision_version_id"]),
    )
    assert version_detail is not None
    assert version_detail["version"]["version_status"] == "llm_qa_passed"
    assert version_detail["version"]["llm_qa_status"] == "passed"
    assert version_detail["version"]["session_id"] == session_id


###############################################################################
def test_session_delete_cleans_revision_shell_and_run(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    source_version = (
        serializer.session_revision_repository.get_version_record_for_session(
            session_id
        )
    )
    assert source_version is not None
    pipeline_run_id = "synthetic-delete-run"
    shell = serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note="Synthetic cleanup validation.",
        configuration={},
        pipeline_run_id=pipeline_run_id,
    )
    assert shell is not None
    serializer.session_revision_repository.create_or_update_revision_run(
        pipeline_run_id=pipeline_run_id,
        session_id=session_id,
        root_session_id=session_id,
        source_version_id=int(source_version["version_id"]),
        target_revision_version_id=int(shell["revision_version_id"]),
        revision_mode="agentic_revision",
        revision_kind="llm_assisted_revision",
        configuration={},
        reviewer_note="Synthetic cleanup validation.",
        status="failed",
    )

    inspection_service = build_service(serializer, JobManager())
    assert inspection_service.delete_session(session_id) is True
    assert serializer.clinical_session_repository.get_session_detail(session_id) is None
    assert (
        serializer.session_revision_repository.get_revision_run(pipeline_run_id) is None
    )


###############################################################################
def test_incomplete_revision_shell_cannot_be_clinically_reviewed(
    tmp_path: Path,
) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    shell = serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note=None,
        configuration={},
        pipeline_run_id="incomplete-review-run",
    )
    assert shell is not None

    with pytest.raises(ValueError, match="Only completed revision versions"):
        serializer.session_revision_repository.record_revision_review_action(
            revision_version_id=int(shell["revision_version_id"]),
            clinical_review_status="approved_by_human",
            reviewer_note=None,
            reviewed_by="QA",
        )


###############################################################################
def test_revision_job_rejects_same_root_concurrent_start(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = SlowRevisionRunner()

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    assert started["job_type"] == service.REVISION_JOB_TYPE

    with pytest.raises(SessionRevisionConflictError):
        service.start_revision_job(session_id, SessionRevisionRequest())

    for _ in range(20):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)


###############################################################################
def test_simultaneous_revision_starts_admit_exactly_one(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = SlowRevisionRunner()
    barrier = threading.Barrier(4)
    outcomes: list[object] = []

    def start() -> None:
        barrier.wait()
        try:
            outcomes.append(service.start_revision_job(session_id, SessionRevisionRequest()))
        except Exception as exc:  # noqa: BLE001 - every failure is asserted below
            outcomes.append(exc)

    threads = [threading.Thread(target=start) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    started = [item for item in outcomes if isinstance(item, dict)]
    assert len(started) == 1
    assert all(
        isinstance(item, SessionRevisionConflictError)
        for item in outcomes
        if not isinstance(item, dict)
    )
    for _ in range(40):
        status = service.get_revision_job_status(started[0]["job_id"])
        if status and status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)


###############################################################################
def test_revision_shell_uses_explicit_source_version(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    original = serializer.session_revision_repository.get_version_record_for_session(session_id)
    assert original is not None
    serializer.session_revision_repository.update_current_report_text_with_manual_audit(
        session_id,
        expected_version=serializer.clinical_session_repository.get_session_detail(
            session_id
        )["version"],
        report_text="Manually corrected DILI report.",
        edited_fields=["report_text"],
        reviewer_note="Create a newer source version.",
        edited_by="Unit test",
        metadata={},
    )
    latest = serializer.session_revision_repository.get_version_record_for_session(session_id)
    assert latest is not None
    assert latest["version_id"] != original["version_id"]
    shell = serializer.session_revision_repository.create_revision_version_shell(
        session_id,
        reviewer_note=None,
        configuration={},
        pipeline_run_id="explicit-source-version",
        source_version_id=int(original["version_id"]),
    )
    assert shell is not None
    assert shell["source_version_id"] == original["version_id"]


###############################################################################
def test_revision_job_keeps_runtime_frozen_at_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from domain.agents import agent_config_hash, parse_agent_config
    from services.llm.runtime_config import LLMRuntimeConfig

    monkeypatch.setattr(
        "services.agents.AccessKeyService.list_access_keys",
        lambda self, provider: [type("Key", (), {"is_active": True})()],
    )
    serializer = build_file_serializer(
        tmp_path, agent_test_config("openai", revision="gpt-4.1")
    )
    agents = serializer.agent_repository
    observed: list[tuple[str, str]] = []

    def recording_call(**kwargs: Any) -> dict[str, Any]:
        # Simulate an agent edit while the job is running.
        record = agents.get_default()
        if record["current_revision"] == 1:
            config = dict(record["revision"]["configuration"])
            config["revision"] = {
                **config["revision"],
                "models": {
                    "planning": {"provider": "openai", "model": "gpt-4.1-mini"}
                },
            }
            parsed = parse_agent_config(config)
            agents.create_revision(
                agent_id=record["id"],
                expected_revision=1,
                name=record["name"],
                description=record["description"],
                configuration=parsed.model_dump(mode="json"),
                configuration_hash=agent_config_hash(parsed),
                schema_version=parsed.schema_version,
            )
        observed.append(LLMRuntimeConfig.resolve_provider_and_model("revision"))
        return fake_issue_scan_call(**kwargs)

    session_id = save_revision_source_session(serializer)
    jobs = JobManager()
    service = build_service(serializer, jobs)
    service.revision_agent_runner = build_runner(
        serializer, structured_call=recording_call
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    for _ in range(100):
        status = service.get_revision_job_status(started["job_id"])
        if status and status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Revision job did not finish")

    assert observed
    assert set(observed) == {("openai", "gpt-4.1")}
    run = service.get_revision_run(started["result"]["pipeline_run_id"])
    assert run is not None
    assert run["configuration"]["model_name"] == "gpt-4.1"
    assert run["configuration"]["runtime_snapshot_hash"]


###############################################################################
def _wait_for_revision(service: DataInspectionService, job_id: str) -> None:
    for _ in range(100):
        status = service.get_revision_job_status(job_id)
        if status and status["status"] in {"completed", "failed"}:
            return
        time.sleep(0.05)
    raise AssertionError("Revision job did not finish")


###############################################################################
def test_revision_job_keeps_request_limits_and_retry_reuses_agent_revision(
    tmp_path: Path,
) -> None:
    from domain.agents import AgentUpdateRequest, parse_agent_config

    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    jobs = JobManager()
    service = build_service(serializer, jobs)
    service.revision_agent_runner = build_runner(
        serializer, structured_call=fake_issue_scan_call
    )
    agent = service.agent_service.resolve_for_execution(capability="revision")
    limited = service.agent_service.get_agent(agent.agent_id)
    limited = limited.revision.configuration.model_dump(mode="json")
    limited["revision"]["instructions"] = {"custom_instructions": "Check chronology."}
    service.agent_service.update_agent(
        agent.agent_id,
        AgentUpdateRequest(
            expected_revision=1,
            name=agent.agent_name,
            configuration=parse_agent_config(limited),
        ),
    )

    started = service.start_revision_job(session_id, SessionRevisionRequest())
    _wait_for_revision(service, started["job_id"])
    run = service.get_revision_run(started["result"]["pipeline_run_id"])
    assert run is not None
    configuration = run["configuration"]
    first_revision_id = configuration["agent"]["agent_revision_id"]
    assert configuration["agent"]["agent_revision"] == 2
    assert configuration["runtime_snapshot"]["agent_instructions"] == {
        "custom_instructions": "Check chronology.",
    }

    # A later edit must not change what a retry of this run executes.
    service.agent_service.update_agent(
        agent.agent_id,
        AgentUpdateRequest(
            expected_revision=2,
            name=agent.agent_name,
            configuration=parse_agent_config(limited),
        ),
    )
    retried = service.retry_revision_job(started["result"]["pipeline_run_id"])
    _wait_for_revision(service, retried["job_id"])
    retry_run = service.get_revision_run(retried["result"]["pipeline_run_id"])
    assert retry_run is not None
    assert retry_run["configuration"]["agent"]["agent_revision_id"] == first_revision_id


###############################################################################
def test_revision_retry_keeps_selected_text(tmp_path: Path) -> None:
    serializer = build_file_serializer(tmp_path)
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    service.revision_agent_runner = build_runner(
        serializer, structured_call=fake_issue_scan_call
    )

    started = service.start_revision_job(
        session_id, SessionRevisionRequest(selected_text="ALT 400 U/L")
    )
    _wait_for_revision(service, started["job_id"])
    retried = service.retry_revision_job(started["result"]["pipeline_run_id"])
    _wait_for_revision(service, retried["job_id"])

    retry_run = service.get_revision_run(retried["result"]["pipeline_run_id"])
    assert retry_run is not None
    assert retry_run["configuration"]["selected_text"] == "ALT 400 U/L"


###############################################################################
def test_revision_start_with_deleted_agent_conflicts_without_shell(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from repositories.schemas.clinical import ClinicalSessionVersion
    from sqlalchemy import event, func, select

    serializer = build_file_serializer(tmp_path)

    @event.listens_for(serializer.context.engine, "connect")
    def enforce_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    serializer.context.engine.dispose()
    session_id = save_revision_source_session(serializer)
    service = build_service(serializer, JobManager())
    agent = service.agent_service.resolve_for_execution(capability="revision")
    # The agent revision disappears between resolution and the run write.
    deleted = replace(agent, agent_revision_id=987654)

    def shell_count() -> int:
        with serializer.context.session_factory() as db_session:
            return int(
                db_session.execute(
                    select(func.count()).where(
                        ClinicalSessionVersion.version_status == "draft_revision"
                    )
                ).scalar_one()
            )

    with pytest.raises(SessionRevisionConflictError, match="agent was deleted"):
        service.start_revision_job(session_id, None, agent_context=deleted)
    assert shell_count() == 0
