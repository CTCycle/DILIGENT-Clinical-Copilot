# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import multiprocessing.spawn
import runpy
import sys
from pathlib import Path

import pytest

ENTRY_POINT = Path(__file__).resolve().parents[2] / "server" / "desktop_entry.py"


###############################################################################
def test_frozen_worker_process_bypasses_backend_argument_parser(monkeypatch) -> None:
    # A frozen spawn child is the backend executable relaunched with these
    # arguments; it must run the worker instead of requiring --ready-file.
    worker_calls: list[dict[str, int]] = []
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["DILIGENTBackend.exe", "--multiprocessing-fork", "parent_pid=1", "pipe_handle=2"],
    )
    monkeypatch.setattr(
        multiprocessing.spawn,
        "spawn_main",
        lambda **kwargs: worker_calls.append(kwargs),
    )

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(ENTRY_POINT), run_name="__main__")

    assert exit_info.value.code is None
    assert worker_calls == [{"parent_pid": 1, "pipe_handle": 2}]
