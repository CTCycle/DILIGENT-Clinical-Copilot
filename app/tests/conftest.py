# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

"""
Pytest configuration for DILIGENT E2E tests.
Provides fixtures for Playwright page objects and API client.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import pytest
from common import paths as common_paths
from configurations import database_config
from configurations.startup import get_server_settings, reset_app_settings_cache
from repositories.database import sqlite as sqlite_module
from repositories.database.initializer import initialize_sqlite_database
from repositories.database.session import get_default_repository
from services.catalogs.runtime import initialize_reference_catalog_provider

###############################################################################
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = REPO_ROOT / "runtimes" / "cache"
PYTEST_CACHE_ROOT = Path(
    os.getenv("DILIGENT_PYTEST_CACHE_ROOT") or REPO_ROOT / "assets" / "QA" / "pytest"
).resolve()


###############################################################################
def _configure_test_embedded_database_path() -> None:
    temp_root = PYTEST_CACHE_ROOT / "databases"
    temp_root.mkdir(parents=True, exist_ok=True)
    db_path = temp_root / f"embedded-{uuid.uuid4().hex}.db"
    # Keep generated access-key encryption material out of the real data directory.
    os.environ.setdefault(
        "DILIGENT_ACCESS_KEY_MATERIAL_FILE",
        str(temp_root / f"access-key-material-{uuid.uuid4().hex}.json"),
    )
    database_config.DATABASE_CONFIG_FILE_PATH = (
        temp_root / f"database-config-{uuid.uuid4().hex}.json"
    )
    database_config.save_database_configuration(
        database_config.DatabaseConfiguration(
            backend="sqlite", sqlite_path=str(db_path)
        )
    )
    common_paths.DATABASE_FILE_PATH = db_path
    sqlite_module.DATABASE_FILE_PATH = db_path
    get_default_repository.cache_clear()
    reset_app_settings_cache()
    settings = get_server_settings().database.model_copy(
        update={
            "backend": "sqlite",
            "sqlite_path": str(db_path),
        }
    )
    initialize_sqlite_database(settings)


###############################################################################
def _configure_playwright_node_runtime() -> None:
    """
    Ensure pytest-playwright uses the bundled Node runtime instead of ambient PATH.
    This avoids host-specific Node resolution issues during driver startup.
    """
    os.environ.setdefault(
        "PLAYWRIGHT_BROWSERS_PATH",
        str(CACHE_ROOT / "playwright"),
    )
    if os.getenv("PLAYWRIGHT_NODEJS_PATH"):
        return
    bundled_node = REPO_ROOT / "runtimes" / "nodejs" / "node.exe"
    if bundled_node.is_file():
        os.environ["PLAYWRIGHT_NODEJS_PATH"] = str(bundled_node)


_configure_playwright_node_runtime()
_configure_test_embedded_database_path()
initialize_reference_catalog_provider()


###############################################################################
class WorkspaceTempPathFactory:

    # -------------------------------------------------------------------------
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    def mktemp(self, basename: str, numbered: bool = True) -> Path:
        safe_basename = "".join(
            char if char.isalnum() or char in {"-", "_"} else "_" for char in basename
        ).strip("_")
        if not safe_basename:
            safe_basename = "tmp"
        suffix = f"-{uuid.uuid4().hex}" if numbered else ""
        path = self.root / f"{safe_basename}{suffix}"
        path.mkdir(parents=True, exist_ok=False)
        return path


###############################################################################
@pytest.fixture(scope="session")
def tmp_path_factory() -> WorkspaceTempPathFactory:
    root = PYTEST_CACHE_ROOT / "fixtures" / uuid.uuid4().hex
    factory = WorkspaceTempPathFactory(root)
    yield factory
    shutil.rmtree(root, ignore_errors=True)


###############################################################################
@pytest.fixture
def tmp_path(
    request: pytest.FixtureRequest,
    tmp_path_factory: WorkspaceTempPathFactory,
) -> Path:
    path = tmp_path_factory.mktemp(request.node.name)
    yield path
    shutil.rmtree(path, ignore_errors=True)


###############################################################################
class CoroutineThreadRunner:

    # -------------------------------------------------------------------------
    def __init__(
        self,
        run_callable: Any,
        coro: Coroutine[Any, Any, Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        self.run_callable = run_callable
        self.coro = coro
        self.args = args
        self.kwargs = kwargs
        self.box: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    def __call__(self) -> None:
        try:
            self.box["result"] = self.run_callable(
                self.coro,
                *self.args,
                **self.kwargs,
            )
        except BaseException as exc:  # noqa: BLE001 - preserve worker failure details, including cancellation
            self.box["error"] = exc


###############################################################################
def _normalize_host_for_url(host: str) -> str:
    if host in {"0.0.0.0", "::", "[::]"}:
        return "127.0.0.1"
    return host


###############################################################################
def _build_base_url(
    host_env: str,
    port_env: str,
    default_host: str,
    default_port: str,
) -> str:
    host = _normalize_host_for_url(os.getenv(host_env, default_host))
    port = os.getenv(port_env, default_port)
    return f"http://{host}:{port}"


###############################################################################
def run_coroutine_in_thread(
    run_callable: Any,
    coro: Coroutine[Any, Any, Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    runner = CoroutineThreadRunner(run_callable, coro, args, kwargs)
    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in runner.box:
        raise runner.box["error"]
    return runner.box.get("result")


###############################################################################
class AsyncioRunPatch:

    # -------------------------------------------------------------------------
    def __init__(self, original_run: Any) -> None:
        self.original_run = original_run

    # -------------------------------------------------------------------------
    def __call__(
        self,
        coro: Coroutine[Any, Any, Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self.original_run(coro, *args, **kwargs)
        return run_coroutine_in_thread(self.original_run, coro, *args, **kwargs)


UI_BASE_URL = os.getenv("APP_TEST_FRONTEND_URL") or _build_base_url(
    "UI_HOST", "UI_PORT", "127.0.0.1", "9847"
)
API_BASE_URL = os.getenv("APP_TEST_BACKEND_URL") or _build_base_url(
    "FASTAPI_HOST", "FASTAPI_PORT", "127.0.0.1", "7690"
)


###############################################################################
@pytest.fixture(scope="session")
def base_url() -> str:
    """Returns the base URL of the UI."""
    return UI_BASE_URL


###############################################################################
@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict[str, Any]) -> dict[str, Any]:
    """The interface follows the system language; the tests expect English."""
    return {**browser_context_args, "locale": "en-GB"}


@pytest.fixture(scope="session")
def api_base_url() -> str:
    """Returns the base URL of the backend API."""
    return API_BASE_URL


###############################################################################
@pytest.fixture
def api_context(playwright):
    """
    Creates an API request context for making direct HTTP calls.
    Useful for testing backend endpoints independently of the UI.

    The first local-model request may start Ollama before serving the response;
    allow that documented cold-start path to complete before Playwright times
    out the request.
    """
    context = playwright.request.new_context(base_url=API_BASE_URL, timeout=60000)
    yield context
    context.dispose()


###############################################################################
@pytest.fixture(autouse=True)
def patch_asyncio_run(monkeypatch: pytest.MonkeyPatch):
    """
    Make asyncio.run() resilient when tests execute under an already-running loop.
    Several unit tests use asyncio.run() from synchronous test bodies.
    """
    monkeypatch.setattr(asyncio, "run", AsyncioRunPatch(asyncio.run))
    yield


###############################################################################
@pytest.fixture
def dili_agent_runtime():
    """Run the test under the configured default DILI agent's runtime."""
    from repository_fixtures import agent_runtime

    with agent_runtime("assessment"):
        yield


###############################################################################
@pytest.fixture
def mock_ready_preflight() -> Callable[[Any], None]:
    """Return a helper that answers the browser preflight call as ready."""

    def apply(page: Any) -> None:
        page.route(
            "**/api/clinical/validate-input",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "ready": True,
                        "blocking_issues": [],
                        "non_blocking_issues": [],
                        "runtime_settings": {},
                        "extraction_quality": {},
                        "deterministic_diagnostics": {},
                        "rag_readiness": {
                            "requested": False,
                            "available": True,
                            "backend": "disabled",
                            "model": None,
                            "reason_code": None,
                            "message": None,
                        },
                    }
                ),
            ),
        )

    return apply


###############################################################################
@pytest.fixture
def start_analysis_from_wizard() -> Callable[[Any], None]:
    """Return a helper that walks the analysis wizard to "Start analysis"."""
    from playwright.sync_api import expect

    def start(page: Any) -> None:
        page.get_by_role("button", name="Run DILI analysis").click()
        dialog = page.get_by_role("dialog", name="Prepare analysis")
        expect(dialog).to_be_visible()
        for _ in range(2):
            next_button = dialog.get_by_role("button", name="Next")
            expect(next_button).to_be_enabled(timeout=10000)
            next_button.click()
        dialog.get_by_role("button", name="Start analysis").click()

    return start
