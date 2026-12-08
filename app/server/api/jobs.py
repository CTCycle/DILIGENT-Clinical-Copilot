# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

from datetime import UTC, datetime
from time import monotonic, time
from typing import Any

from fastapi import APIRouter, HTTPException, Response, status

from common.utils.logger import logger
from domain.jobs import JobCancelResponse, JobSummary, JobSummaryListResponse
from services.runtime.jobs import get_job_manager
from services.session.scheduler import get_clinical_scheduler

# Job types whose dedicated cancel route is a plain cooperative stop request.
# Revision and timeline jobs also touch persisted run state, so they are
# cancelled from their own pages.
CANCELLABLE_JOB_TYPES = frozenset(
    {
        "clinical",
        "ollama_pull",
        "rxnav_update",
        "livertox_update",
        "terminology_update",
        "dilirank_update",
        "structured_sources_update",
        "rag_update",
    }
)
ACTIVE_STATUSES = frozenset({"pending", "running"})
MAX_RECENT_TERMINAL_JOBS = 20

router = APIRouter(tags=["jobs"])


###############################################################################
def summarize_job(snapshot: dict[str, Any], *, now_mono: float, now_wall: float) -> JobSummary:
    result = snapshot.get("result") or {}
    job_status = str(snapshot["status"])
    progress = float(snapshot.get("progress") or 0.0)
    # Progress is only reported when the worker actually measured it.
    measurable = job_status == "completed" or (
        job_status == "running" and progress > 0.0
    )
    completed_at = snapshot.get("completed_at")
    phase = (
        result.get("phase")
        or result.get("stage")
        or result.get("progress_stage")
        or result.get("revision_phase")
    )
    message = result.get("progress_message") or result.get("message")
    return JobSummary(
        job_id=str(snapshot["job_id"]),
        job_type=str(snapshot["job_type"]),
        status=job_status,
        progress=progress if measurable else None,
        phase=str(phase) if phase else None,
        message=str(message) if message else None,
        error=snapshot.get("error"),
        started_at=now_wall - (now_mono - float(snapshot["created_at"])),
        finished_at=(
            now_wall - (now_mono - float(completed_at))
            if completed_at is not None
            else None
        ),
        stop_requested=bool(snapshot.get("stop_requested")),
        session_id=snapshot.get("session_id"),
        cancellable=(
            snapshot["job_type"] in CANCELLABLE_JOB_TYPES
            and job_status in ACTIVE_STATUSES
            and not snapshot.get("stop_requested")
            and not snapshot.get("committed")
        ),
        resource_key=snapshot.get("scope_key"),
        version=int(snapshot.get("version") or 0),
        # Clinical results can quote patient input; the session row serves them.
        result=None if snapshot["job_type"] == "clinical" else snapshot.get("result"),
    )


###############################################################################
def list_queued_analyses() -> list[JobSummary]:
    """Present queued sessions as pending jobs; they have no worker yet."""
    try:
        queued = get_clinical_scheduler().list_queued()
    except Exception:  # noqa: BLE001
        logger.warning("Queued analyses could not be listed", exc_info=True)
        return []
    summaries: list[JobSummary] = []
    for session_id, queued_at in queued:
        moment = queued_at or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        summaries.append(
            JobSummary(
                job_id=f"session-{session_id}",
                job_type="clinical",
                status="pending",
                message="Waiting in the analysis queue.",
                started_at=moment.timestamp(),
                session_id=session_id,
                resource_key=f"clinical:{session_id}",
                cancellable=True,
            )
        )
    return summaries


###############################################################################
def list_jobs(response: Response) -> JobSummaryListResponse:
    response.headers["Cache-Control"] = "no-store"
    manager = get_job_manager()
    # Read the queue first: a session claimed in between then appears twice and
    # is deduplicated, instead of disappearing from the list.
    queued = list_queued_analyses()
    now_mono, now_wall = monotonic(), time()
    summaries = [
        summarize_job(snapshot, now_mono=now_mono, now_wall=now_wall)
        for snapshot in manager.list_jobs()
    ]
    summaries.sort(key=lambda job: job.started_at, reverse=True)
    active = [job for job in summaries if job.status in ACTIVE_STATUSES]
    running_sessions = {job.session_id for job in active if job.job_type == "clinical"}
    active += [job for job in queued if job.session_id not in running_sessions]
    recent = [job for job in summaries if job.status not in ACTIVE_STATUSES]
    recent.sort(key=lambda job: job.finished_at or job.started_at, reverse=True)
    return JobSummaryListResponse(
        instance_id=manager.instance_id,
        jobs=active + recent[:MAX_RECENT_TERMINAL_JOBS],
    )


###############################################################################
def get_job(job_id: str, response: Response) -> JobSummary:
    response.headers["Cache-Control"] = "no-store"
    snapshot = get_job_manager().get_job_status(job_id)
    if snapshot is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return summarize_job(snapshot, now_mono=monotonic(), now_wall=time())


###############################################################################
def cancel_job(job_id: str) -> JobCancelResponse:
    manager = get_job_manager()
    snapshot = manager.get_job_status(job_id)
    if snapshot is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    if snapshot["job_type"] not in CANCELLABLE_JOB_TYPES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This job must be cancelled from its own page.",
        )
    if manager.cancel_job(job_id) is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job cannot be cancelled.",
        )
    return JobCancelResponse(job_id=job_id, success=True, message="Cancellation requested")


router.add_api_route(
    "/jobs",
    list_jobs,
    methods=["GET"],
    response_model=JobSummaryListResponse,
    status_code=status.HTTP_200_OK,
)
router.add_api_route(
    "/jobs/{job_id}",
    get_job,
    methods=["GET"],
    response_model=JobSummary,
    status_code=status.HTTP_200_OK,
)
router.add_api_route(
    "/jobs/{job_id}",
    cancel_job,
    methods=["DELETE"],
    response_model=JobCancelResponse,
    status_code=status.HTTP_200_OK,
)
