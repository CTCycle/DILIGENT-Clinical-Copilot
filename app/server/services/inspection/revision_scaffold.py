# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import IntegrityError

from common.exceptions import ServiceNotFoundError
from domain.agents import AgentExecutionContext
from domain.inspection import SessionRevisionRequest
from services.llm.runtime_config import LLMRuntimeConfig
from services.inspection.revision_agent import (
    REVISION_PROVIDER_MAX_RETRIES,
    RevisionAgentCancelled,
    RevisionAgentRuntime,
    revision_error_payload,
    resolve_revision_agent_runtime,
)
from services.inspection.revision_recovery import (
    REVISION_JOB_MISSING_STATUS_MESSAGE,
)

if TYPE_CHECKING:
    from services.agents import AgentService


###############################################################################
class SessionRevisionNotFoundError(ValueError):
    pass


###############################################################################
class SessionRevisionConflictError(ValueError):
    pass


###############################################################################
class SessionRevisionValidationError(ValueError):
    pass


###############################################################################
class InspectionRevisionScaffoldMixin:
    session_revision_repository: Any
    agent_service: AgentService
    jobs: Any
    job_start_lock: Any
    revision_agent_runner: Any
    REVISION_JOB_TYPE: str
    get_session_detail: Any
    get_session_version_detail: Any
    get_job_status: Any
    cancel_job: Any

    # -------------------------------------------------------------------------
    def _run_revision_agent(self, **kwargs: Any) -> dict[str, Any]:
        pipeline_run_id = str(kwargs["pipeline_run_id"])
        job_id = str(kwargs["job_id"])
        model_configuration = kwargs.get("model_configuration")
        runtime: RevisionAgentRuntime | None = None
        if isinstance(model_configuration, dict):
            provider = model_configuration.get("model_provider")
            model = model_configuration.get("model_name")
            if provider and model:
                runtime = RevisionAgentRuntime(
                    provider=str(provider),
                    model=str(model),
                )
        kwargs["stop_check"] = lambda: self.jobs.should_stop(job_id)
        kwargs["commit"] = lambda: self.jobs.try_commit(job_id)
        kwargs["progress_update"] = lambda patch: self.jobs.update_result(
            job_id,
            patch,
        )
        runtime_snapshot = (
            model_configuration.get("runtime_snapshot")
            if isinstance(model_configuration, dict)
            else None
        )
        try:
            # Replay the runtime frozen at job creation so a settings edit
            # during the job cannot change the planning/editing/QA models.
            with LLMRuntimeConfig.override_for_run(
                runtime_snapshot if isinstance(runtime_snapshot, dict) else None
            ):
                result = self.revision_agent_runner.run_agentic(**kwargs)
        except RevisionAgentCancelled:
            self.session_revision_repository.cancel_revision_run(
                pipeline_run_id=pipeline_run_id
            )
            raise
        except Exception as exc:
            self.session_revision_repository.fail_revision_run(
                pipeline_run_id=pipeline_run_id,
                error=revision_error_payload(
                    exc,
                    runtime=runtime,
                    fallback_message=(
                        "Revision processing failed. Retry the revision if needed."
                    ),
                ),
            )
            raise
        if self.jobs.should_stop(job_id):
            self.session_revision_repository.cancel_revision_run(
                pipeline_run_id=pipeline_run_id
            )
        return result

    # -------------------------------------------------------------------------
    @staticmethod
    def _apply_agent_identity(
        request: SessionRevisionRequest,
        agent_context: AgentExecutionContext,
    ) -> SessionRevisionRequest:
        """Stamp the agent on the request; stages, limits and tools stay fixed."""
        return request.model_copy(
            update={
                "agent_id": agent_context.agent_id,
                "agent_revision": agent_context.revision_number,
            }
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def _coerce_revision_request(
        request: SessionRevisionRequest | None,
    ) -> SessionRevisionRequest:
        return request if request is not None else SessionRevisionRequest()

    # -------------------------------------------------------------------------
    @staticmethod
    def _session_has_revision_source(session: dict[str, Any]) -> bool:
        for key in ("source_clinical_text", "session_text"):
            if str(session.get(key) or "").strip():
                return True
        sections = session.get("sections")
        if not isinstance(sections, dict):
            return False
        return any(str(value or "").strip() for value in sections.values())

    # -------------------------------------------------------------------------
    def _revision_scope_key(self, root_session_id: int) -> str:
        return f"revision:{int(root_session_id)}"

    # -------------------------------------------------------------------------
    def start_revision_job(
        self,
        session_id: int,
        request: SessionRevisionRequest | None = None,
        *,
        agent_context: AgentExecutionContext | None = None,
    ) -> dict[str, Any]:
        # The job manager does not enforce scope keys, so the running-job check
        # and the start must be atomic or concurrent starts race on the shell.
        with self.job_start_lock:
            return self._start_revision_job(
                session_id, request, agent_context=agent_context
            )

    # -------------------------------------------------------------------------
    def _start_revision_job(
        self,
        session_id: int,
        request: SessionRevisionRequest | None,
        *,
        agent_context: AgentExecutionContext | None,
    ) -> dict[str, Any]:
        revision_request = self._coerce_revision_request(request)
        session = self.get_session_detail(session_id)
        if session is None:
            raise SessionRevisionNotFoundError("Session not found.")
        if session.get("status") not in {"completed", "failed"} or not session.get(
            "report"
        ):
            raise SessionRevisionConflictError(
                "Revisions require a finished analysis with a report."
            )
        if not self._session_has_revision_source(session):
            raise SessionRevisionValidationError(
                "Session has no clinical text available for revision."
            )
        source_version = (
            self.session_revision_repository.get_version_record_for_session(session_id)
        )
        if source_version is None:
            raise SessionRevisionValidationError(
                "Session version could not be prepared for revision."
            )
        root_session_id = int(source_version["root_session_id"])
        scope_key = self._revision_scope_key(root_session_id)
        if self.jobs.is_job_running(self.REVISION_JOB_TYPE, scope_key=scope_key):
            raise SessionRevisionConflictError(
                "A revision job is already running for this root session."
            )

        if agent_context is None:
            agent_context = self.agent_service.resolve_for_execution(
                capability="revision",
                agent_id=revision_request.agent_id,
                expected_revision=revision_request.agent_revision,
            )
        readiness_issues = self.agent_service.collect_context_issues(agent_context)
        if readiness_issues:
            raise SessionRevisionValidationError(
                " ".join(issue.message for issue in readiness_issues)
            )
        revision_request = self._apply_agent_identity(revision_request, agent_context)

        pipeline_run_id = uuid.uuid4().hex
        job_id = uuid.uuid4().hex[:8]
        runtime_snapshot, runtime_snapshot_hash = (
            LLMRuntimeConfig.capture_run_snapshot(
                evidence_sources=[], agent_context=agent_context
            )
        )
        with LLMRuntimeConfig.override_for_run(runtime_snapshot):
            runtime = resolve_revision_agent_runtime()
        model_configuration = {
            "job_id": job_id,
            "pipeline_run_id": pipeline_run_id,
            "revision_agent": "single_model_agentic_revision",
            "revision_mode": "agentic_revision",
            "root_session_id": root_session_id,
            "source_session_id": int(session_id),
            "source_version_id": int(source_version["version_id"]),
            "model_role": "revision",
            "model_provider": runtime.provider,
            "model_name": runtime.model,
            "provider_max_retries": REVISION_PROVIDER_MAX_RETRIES,
            "metadata": dict(revision_request.metadata or {}),
            "selected_text": revision_request.selected_text,
            "runtime_snapshot": runtime_snapshot,
            "runtime_snapshot_hash": runtime_snapshot_hash,
            "agent": agent_context.provenance(),
        }
        shell = self.session_revision_repository.create_revision_version_shell(
            session_id,
            reviewer_note=revision_request.revision_instruction,
            configuration=model_configuration,
            pipeline_run_id=pipeline_run_id,
            initiated_by="revision_agent",
            source_version_id=int(source_version["version_id"]),
        )
        if shell is None:
            raise SessionRevisionValidationError(
                "Revision version shell could not be created."
            )
        revision_version_id = int(shell["revision_version_id"])
        model_configuration["revision_version_id"] = revision_version_id
        if self.session_revision_repository.update_revision_version_configuration(
            pipeline_run_id=pipeline_run_id,
            configuration=model_configuration,
        ) is None:
            raise RuntimeError("Failed to persist revision job recovery metadata.")
        try:
            self.session_revision_repository.create_or_update_revision_run(
                pipeline_run_id=pipeline_run_id,
                session_id=int(session_id),
                root_session_id=root_session_id,
                source_version_id=int(source_version["version_id"]),
                target_revision_version_id=revision_version_id,
                revision_mode="agentic_revision",
                revision_kind="llm_assisted_revision",
                configuration=model_configuration,
                reviewer_note=revision_request.revision_instruction,
                status="running",
                initiated_by="revision_agent",
                actor_source="system",
                actor_confidence="system",
                agent_revision_id=agent_context.agent_revision_id,
            )
        except IntegrityError as exc:
            # The run row is the agent's first saved reference, so the agent
            # can be deleted between resolution and this write.
            self.session_revision_repository.delete_revision_version_shell(
                pipeline_run_id
            )
            raise SessionRevisionConflictError(
                "The selected agent was deleted while the revision was starting. "
                "Choose another agent and retry."
            ) from exc
        try:
            job_id = self.jobs.start_job(
                job_type=self.REVISION_JOB_TYPE,
                runner=self._run_revision_agent,
                kwargs={
                    "pipeline_run_id": pipeline_run_id,
                    "revision_version_id": revision_version_id,
                    "source_version_id": int(source_version["version_id"]),
                    "session": session,
                    "request": revision_request,
                    "model_configuration": model_configuration,
                },
                scope_key=scope_key,
                job_id=job_id,
                session_id=int(session_id),
            )
        except RuntimeError as exc:
            # Shutdown or a database switch closed admission after the run row
            # was written; without a worker it must not stay "running".
            message = "The revision could not start. Retry shortly."
            self.session_revision_repository.fail_revision_run(
                pipeline_run_id=pipeline_run_id, error={"message": message}
            )
            raise SessionRevisionConflictError(message) from exc
        identifiers = {
            "pipeline_run_id": pipeline_run_id,
            "revision_version_id": revision_version_id,
        }
        self.jobs.update_result(job_id, identifiers)
        status_payload = self.jobs.get_job_status(job_id)
        if status_payload is None:
            raise RuntimeError("Failed to initialize revision job.")
        status_payload["poll_interval"] = 1.0
        return status_payload

    # -------------------------------------------------------------------------
    def retry_revision_job(self, pipeline_run_id: str) -> dict[str, Any]:
        run = self.get_revision_run(pipeline_run_id)
        if run is None:
            raise SessionRevisionNotFoundError("Revision run not found.")
        configuration = run.get("configuration")
        if not isinstance(configuration, dict):
            configuration = {}
        selected_text = configuration.get("selected_text")
        request = SessionRevisionRequest(
            revision_instruction=run.get("reviewer_note"),
            selected_text=selected_text if isinstance(selected_text, str) else None,
            metadata=configuration.get("metadata") or {},
        )
        # A retry reruns the exact agent revision of the original run; it never
        # silently switches to another agent.
        agent = configuration.get("agent")
        revision_id = agent.get("agent_revision_id") if isinstance(agent, dict) else None
        if revision_id is None:
            raise SessionRevisionConflictError(
                "The original run has no recorded agent. Start a new revision."
            )
        try:
            agent_context = self.agent_service.resolve_revision(
                int(revision_id), "revision"
            )
        except ServiceNotFoundError as exc:
            raise SessionRevisionConflictError(
                "The agent of the original run no longer exists. Start a new revision."
            ) from exc
        return self.start_revision_job(
            int(run["session_id"]), request, agent_context=agent_context
        )

    # -------------------------------------------------------------------------
    def get_revision_job_status(self, job_id: str) -> dict[str, Any] | None:
        payload = self.get_job_status(job_id, expected_type=self.REVISION_JOB_TYPE)
        if payload is not None:
            return payload
        run = self.session_revision_repository.get_revision_run_by_job_id(job_id)
        if run is None:
            return None
        # The job record is gone; the persisted run says what really happened.
        run_status = str(run.get("status") or "running")
        error_message: str | None = None
        if run_status == "running":
            run_status = "failed"
            error_message = REVISION_JOB_MISSING_STATUS_MESSAGE
            self.session_revision_repository.fail_revision_run(
                pipeline_run_id=str(run["pipeline_run_id"]),
                error={"message": error_message},
                mark_active_steps=True,
            )
        elif run_status == "failed":
            persisted_error = run.get("error")
            error_message = (
                str(persisted_error.get("message") or "")
                if isinstance(persisted_error, dict)
                else ""
            ) or "Revision processing failed."
        return {
            "job_id": job_id,
            "job_type": self.REVISION_JOB_TYPE,
            "status": run_status,
            "progress": 100.0,
            "result": {
                "recoverable": run_status == "failed",
                "pipeline_run_id": run["pipeline_run_id"],
                "revision_version_id": run.get("target_revision_version_id"),
            },
            "error": error_message,
            "created_at": None,
            "completed_at": None,
            "version": None,
        }

    # -------------------------------------------------------------------------
    def cancel_revision_job(self, job_id: str) -> bool:
        cancelled = self.cancel_job(job_id, expected_type=self.REVISION_JOB_TYPE)
        if not cancelled:
            job = self.get_job_status(job_id, expected_type=self.REVISION_JOB_TYPE)
            if job is not None and job["status"] in ("pending", "running"):
                raise SessionRevisionConflictError(
                    "The revision is being saved and can no longer be cancelled."
                )
            return False
        run = self.session_revision_repository.get_revision_run_by_job_id(job_id)
        if run is not None:
            self.session_revision_repository.cancel_revision_run(
                pipeline_run_id=run["pipeline_run_id"]
            )
        return True

    # -------------------------------------------------------------------------
    def get_revision_run(self, pipeline_run_id: str) -> dict[str, Any] | None:
        return self.session_revision_repository.get_revision_run(pipeline_run_id)

    # -------------------------------------------------------------------------
    def list_revision_steps(self, pipeline_run_id: str) -> list[dict[str, Any]]:
        return self.session_revision_repository.list_revision_steps(pipeline_run_id)

    # -------------------------------------------------------------------------
    def list_revision_artifacts(
        self,
        session_id: int,
        *,
        version_id: int,
    ) -> list[dict[str, Any]]:
        detail = self.get_session_version_detail(session_id, version_id=version_id)
        if detail is None:
            raise SessionRevisionNotFoundError("Revision version not found.")
        return self.session_revision_repository.list_revision_artifacts_for_version(
            revision_version_id=version_id,
        )

    # -------------------------------------------------------------------------
    def list_revision_entities(
        self,
        session_id: int,
        *,
        version_id: int,
    ) -> list[dict[str, Any]]:
        detail = self.get_session_version_detail(session_id, version_id=version_id)
        if detail is None:
            raise SessionRevisionNotFoundError("Revision version not found.")
        return self.session_revision_repository.list_revision_entities_for_version(
            revision_version_id=version_id,
        )

    # -------------------------------------------------------------------------
    def list_revision_reviews(
        self,
        session_id: int,
        *,
        version_id: int,
    ) -> list[dict[str, Any]]:
        detail = self.get_session_version_detail(session_id, version_id=version_id)
        if detail is None:
            raise SessionRevisionNotFoundError("Revision version not found.")
        return self.session_revision_repository.list_revision_reviews_for_version(
            revision_version_id=version_id,
        )

    # -------------------------------------------------------------------------
    def update_revision_clinical_review(
        self,
        session_id: int,
        *,
        version_id: int,
        clinical_review_status: str,
        reviewer_note: str | None,
        reviewed_by: str | None,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        detail = self.get_session_version_detail(session_id, version_id=version_id)
        if detail is None:
            raise SessionRevisionNotFoundError("Revision version not found.")
        return self.session_revision_repository.record_revision_review_action(
            revision_version_id=version_id,
            clinical_review_status=clinical_review_status,
            reviewer_note=reviewer_note,
            reviewed_by=reviewed_by,
            metadata=metadata,
        )
