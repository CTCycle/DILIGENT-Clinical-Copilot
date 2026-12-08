# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

from domain.jobs import JobStatusResponse


###############################################################################
@dataclass
class JobState:
    job_id: str
    job_type: str
    status: str
    scope_key: str | None = None
    session_id: int | None = None
    progress: float = 0.0
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=monotonic)
    completed_at: float | None = None
    last_activity_at: float = field(default_factory=monotonic)
    version: int = 0
    stop_requested: bool = False
    # Set once the worker starts its final durable write; cancel is then refused.
    committed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    # -------------------------------------------------------------------------
    def update(self, **kwargs: Any) -> None:
        with self.lock:
            changed = False
            for key, value in kwargs.items():
                if hasattr(self, key):
                    changed = True
                    setattr(self, key, value)
            if changed:
                self.version += 1

    # -------------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.job_id,
                "job_type": self.job_type,
                "scope_key": self.scope_key,
                "session_id": self.session_id,
                "status": self.status,
                "progress": self.progress,
                "result": self.result,
                "error": self.error,
                "created_at": self.created_at,
                "completed_at": self.completed_at,
                "last_activity_at": self.last_activity_at,
                "version": self.version,
                "stop_requested": self.stop_requested,
                "committed": self.committed,
            }

    # -------------------------------------------------------------------------
    def merge_result(self, result_delta: Mapping[str, Any]) -> JobStatusResponse:
        with self.lock:
            existing = dict(self.result or {})
            existing.update(dict(result_delta))
            self.result = existing
            self.version += 1
            return JobStatusResponse(
                job_id=self.job_id,
                job_type=self.job_type,
                status=self.status,
                progress=self.progress,
                result=self.result,
                error=self.error,
                created_at=self.created_at,
                completed_at=self.completed_at,
                version=self.version,
                stop_requested=self.stop_requested,
            )

    # -------------------------------------------------------------------------
    def update_progress(self, progress: float, *, last_activity_at: float) -> None:
        """Apply a monotonic progress update atomically."""
        with self.lock:
            self.progress = max(self.progress, min(100.0, max(0.0, progress)))
            self.last_activity_at = last_activity_at
            self.version += 1
