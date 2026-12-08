# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import threading
import time

import pytest
from services.runtime.jobs import JobManager, JobScopeBusyError
from services.runtime.state import JobState


###############################################################################
def accepts_named_job_id(job_id: str) -> dict[str, object]:
    return {"job_id": job_id}


###############################################################################
def accepts_kwargs(**kwargs: object) -> dict[str, object]:
    return dict(kwargs)


###############################################################################
def accepts_no_job_id() -> dict[str, object]:
    return {}


###############################################################################
@pytest.mark.parametrize(
    ("runner", "expected"),
    [
        (accepts_named_job_id, True),
        (accepts_kwargs, True),
        (accepts_no_job_id, False),
        (len, False),
    ],
)
def test_runner_job_id_detection_covers_supported_and_rejected_callables(
    runner, expected: bool
) -> None:  # type: ignore[no-untyped-def]
    assert JobManager().runner_accepts_job_id(runner) is expected


###############################################################################
@pytest.mark.parametrize("status", ["pending", "running"])
def test_database_switch_rejects_jobs_that_own_database_state(status: str) -> None:
    manager = JobManager()
    manager.jobs["active"] = JobState(
        job_id="active",
        job_type="runtime_test",
        status=status,
    )

    assert manager.begin_database_switch() is False
    assert manager.accepting_jobs is True


###############################################################################
def test_database_switch_stops_job_admission_until_activation_finishes() -> None:
    manager = JobManager()

    assert manager.begin_database_switch() is True
    assert manager.accepting_jobs is False
    with pytest.raises(RuntimeError, match="shutting down"):
        manager.start_job("runtime_test", dict)

    manager.end_database_switch()
    assert manager.accepting_jobs is True
    job_id = manager.start_job("runtime_test", dict)
    assert manager.get_job_status(job_id) is not None
    assert manager.shutdown(timeout=1) is True


###############################################################################
def test_running_cancel_remains_active_until_worker_exits() -> None:
    manager = JobManager()
    started = threading.Event()
    release = threading.Event()

    def runner() -> dict[str, int]:
        started.set()
        release.wait(timeout=2)
        return {"ok": 1}

    job_id = manager.start_job("runtime_test", runner)
    assert started.wait(timeout=1)
    snapshot = manager.cancel_job(job_id)
    assert snapshot is not None
    assert snapshot["status"] == "running"
    assert snapshot["stop_requested"] is True
    assert manager.is_job_running("runtime_test") is True
    running = manager.get_running_job("runtime_test")
    assert running is not None
    assert running["job_id"] == job_id
    release.set()
    for _ in range(20):
        terminal = manager.get_job_status(job_id)
        if terminal and terminal["status"] in {"cancelled", "completed", "failed"}:
            break
        time.sleep(0.05)
    assert terminal is not None
    assert terminal["status"] == "cancelled"
    assert manager.is_job_running("runtime_test") is False


###############################################################################
def test_running_cancel_blocks_duplicate_scope_until_worker_exits() -> None:
    manager = JobManager()
    started = threading.Event()
    release = threading.Event()

    def runner() -> dict[str, int]:
        started.set()
        release.wait(timeout=2)
        return {"ok": 1}

    job_id = manager.start_job("runtime_test", runner)
    assert started.wait(timeout=1)
    manager.cancel_job(job_id)
    assert manager.is_job_running("runtime_test") is True
    release.set()
    for _ in range(20):
        if not manager.is_job_running("runtime_test"):
            break
        time.sleep(0.05)
    assert manager.is_job_running("runtime_test") is False


###############################################################################
def test_job_result_merge_is_single_source_of_truth() -> None:
    manager = JobManager()
    release = threading.Event()

    def runner() -> dict[str, int]:
        release.wait(timeout=1)
        return {}

    job_id = manager.start_job("runtime_test", runner)
    manager.update_result(job_id, {"a": 1})
    snapshot = manager.update_result(job_id, {"b": 2})
    release.set()
    assert snapshot is not None
    assert snapshot["result"] == {"a": 1, "b": 2}


###############################################################################
def test_concurrent_progress_updates_never_move_backwards() -> None:
    state = JobState(job_id="progress", job_type="runtime_test", status="running")
    start = threading.Barrier(4)

    def update_progress(progress: float) -> None:
        start.wait(timeout=1)
        for _ in range(500):
            state.update_progress(progress, last_activity_at=time.monotonic())

    workers = [
        threading.Thread(target=update_progress, args=(progress,))
        for progress in (20.0, 30.0, 80.0)
    ]
    for worker in workers:
        worker.start()
    start.wait(timeout=1)
    for worker in workers:
        worker.join(timeout=2)
        assert not worker.is_alive()

    assert state.snapshot()["progress"] == 80.0


###############################################################################
def test_job_running_checks_can_be_scoped() -> None:
    manager = JobManager()
    started = threading.Event()
    release = threading.Event()

    def runner() -> dict[str, int]:
        started.set()
        release.wait(timeout=5)
        return {"ok": 1}

    job_id = manager.start_job("runtime_test", runner, scope_key="scope:a")
    try:
        assert started.wait(timeout=1)
        assert manager.is_job_running("runtime_test") is True
        assert manager.is_job_running("runtime_test", scope_key="scope:a") is True
        assert manager.is_job_running("runtime_test", scope_key="scope:b") is False
        running = manager.get_running_job("runtime_test", scope_key="scope:a")
        assert running is not None
        assert running["job_id"] == job_id
        assert running["scope_key"] == "scope:a"
    finally:
        manager.cancel_job(job_id)
        release.set()


###############################################################################
def test_shutdown_stops_new_work_and_waits_for_cooperative_worker() -> None:
    manager = JobManager()
    started = threading.Event()
    release = threading.Event()

    def runner() -> dict[str, int]:
        started.set()
        release.wait(timeout=2)
        return {"ok": 1}

    job_id = manager.start_job("shutdown_test", runner)
    assert started.wait(timeout=1)
    assert manager.shutdown(timeout=0.01) is False
    with pytest.raises(RuntimeError, match="shutting down"):
        manager.start_job("shutdown_test", dict)
    release.set()
    for _ in range(20):
        if not manager.threads:
            break
        time.sleep(0.05)
    assert manager.get_job_status(job_id)["status"] == "cancelled"
    assert manager.shutdown(timeout=1) is True


###############################################################################
def test_terminal_job_records_are_bounded() -> None:
    manager = JobManager()
    manager.max_terminal_jobs = 2
    for _ in range(3):
        manager.start_job("bounded_test", dict)
    # Workers prune before they deregister, so an empty thread map means every
    # job is terminal and pruned; a fixed per-job budget flaked on slow runners.
    deadline = time.monotonic() + 10
    while manager.threads and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not manager.threads
    assert len(manager.jobs) <= 2


###############################################################################
def _start_held_job(
    manager: JobManager, **kwargs: object
) -> tuple[str, threading.Event]:
    release = threading.Event()
    started = threading.Event()

    def runner() -> dict[str, int]:
        started.set()
        release.wait(timeout=5)
        return {"ok": 1}

    job_id = manager.start_job("runtime_test", runner, **kwargs)  # type: ignore[arg-type]
    assert started.wait(timeout=1)
    return job_id, release


###############################################################################
def _wait_until_idle(manager: JobManager) -> None:
    deadline = time.monotonic() + 5
    while manager.threads and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not manager.threads


###############################################################################
def test_committed_job_refuses_cancel_and_completes() -> None:
    manager = JobManager()
    job_id, release = _start_held_job(manager)

    assert manager.try_commit(job_id) is True
    assert manager.cancel_job(job_id) is None
    assert manager.shutdown(timeout=0.01) is False
    assert manager.should_stop(job_id) is False
    release.set()
    _wait_until_idle(manager)
    assert manager.get_job_status(job_id)["status"] == "completed"


###############################################################################
def test_commit_is_refused_after_a_stop_request() -> None:
    manager = JobManager()
    job_id, release = _start_held_job(manager)

    manager.cancel_job(job_id)
    assert manager.try_commit(job_id) is False
    release.set()
    _wait_until_idle(manager)
    assert manager.get_job_status(job_id)["status"] == "cancelled"
    assert manager.try_commit(job_id) is False


###############################################################################
def test_exclusive_scopes_and_types_are_admitted_atomically() -> None:
    manager = JobManager()
    job_id, release = _start_held_job(manager, scope_key="scope:a")
    try:
        with pytest.raises(JobScopeBusyError):
            manager.start_job("other", dict, exclusive_scopes=("scope:a",))
        with pytest.raises(JobScopeBusyError):
            manager.start_job("runtime_test", dict, exclusive_types=("runtime_test",))
        assert list(manager.jobs) == [job_id]
        manager.start_job("other", dict, exclusive_scopes=("scope:b",))
    finally:
        release.set()
    _wait_until_idle(manager)


###############################################################################
def test_non_exception_worker_exit_does_not_leave_the_job_running() -> None:
    manager = JobManager()
    failures: list[type[BaseException]] = []
    previous_hook = threading.excepthook
    threading.excepthook = lambda args: failures.append(args.exc_type)

    def runner() -> dict[str, int]:
        raise KeyboardInterrupt

    try:
        job_id = manager.start_job("runtime_test", runner)
        _wait_until_idle(manager)
    finally:
        threading.excepthook = previous_hook
    assert manager.get_job_status(job_id)["status"] == "failed"
    assert manager.is_job_running("runtime_test") is False


###############################################################################
def test_clearing_finished_jobs_keeps_active_ones() -> None:
    manager = JobManager()
    manager.start_job("runtime_test", dict)
    _wait_until_idle(manager)
    active_id, release = _start_held_job(manager)
    try:
        manager.clear_finished_jobs()
        assert list(manager.jobs) == [active_id]
    finally:
        release.set()
    _wait_until_idle(manager)
