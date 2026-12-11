# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

"""Background work must outlive page navigation, refresh and short outages.

Model downloads are driven through the real backend and the fake Ollama server, whose
pull stream can be held open and failed on demand.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import uuid
from collections.abc import Iterator

import pytest
from playwright.sync_api import APIRequestContext, Page, expect

FAKE_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11435")


###############################################################################
def _configure_pull(*, hold: bool, fail: bool = False) -> None:
    request = urllib.request.Request(
        f"{FAKE_OLLAMA_URL}/__control/pull",
        data=json.dumps({"hold": hold, "fail": fail}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 200


###############################################################################
def _start_pull(api_context: APIRequestContext) -> str:
    # A fresh name per pull: an installed model would finish at once.
    response = api_context.post(
        "/api/models/pull/jobs",
        params={"name": f"ci-pulled-{uuid.uuid4().hex[:8]}:1b", "stream": "true"},
    )
    assert response.status == 202, response.text()
    return response.json()["job_id"]


###############################################################################
def _pull_jobs(api_context: APIRequestContext) -> list[dict]:
    response = api_context.get("/api/jobs")
    assert response.status == 200, response.text()
    return [job for job in response.json()["jobs"] if job["job_type"] == "ollama_pull"]


###############################################################################
def _open_jobs_panel(page: Page) -> None:
    page.get_by_role("button", name="Background jobs").click()
    expect(page.get_by_role("dialog", name="Background jobs")).to_be_visible()


###############################################################################
def _active_jobs(api_context: APIRequestContext) -> list[dict]:
    response = api_context.get("/api/jobs")
    assert response.status == 200, response.text()
    return [job for job in response.json()["jobs"] if job["status"] in {"pending", "running"}]


###############################################################################
def _expect_active_count(page: Page, api_context: APIRequestContext, count: int) -> None:
    label = f"Background jobs, {count} active" if count else "Background jobs"
    try:
        expect(page.locator(".jobs-monitor-button")).to_have_attribute("aria-label", label)
    except AssertionError as exc:
        raise AssertionError(f"{exc}\nActive backend jobs: {_active_jobs(api_context)}") from exc


###############################################################################
@pytest.fixture
def held_pull(api_context: APIRequestContext) -> Iterator[None]:
    # Every test starts from a finished pull queue and leaves one behind.
    _configure_pull(hold=False)
    for job in _pull_jobs(api_context):
        if job["status"] in {"pending", "running"}:
            api_context.delete(f"/api/models/jobs/{job['job_id']}")
    # The job count is global: earlier tests' work (a cancelled analysis stops
    # at its next checkpoint) must finish before this test counts its own.
    deadline = time.monotonic() + 60
    while _active_jobs(api_context) and time.monotonic() < deadline:
        time.sleep(0.5)
    assert not _active_jobs(api_context), _active_jobs(api_context)
    _configure_pull(hold=True)
    yield
    _configure_pull(hold=False)


###############################################################################
def test_model_download_survives_leaving_returning_and_refreshing(
    page: Page, base_url: str, api_context: APIRequestContext, held_pull: None
) -> None:
    job_id = _start_pull(api_context)
    page.goto(base_url)

    # Running while the user is on an unrelated page.
    _expect_active_count(page, api_context, 1)
    _open_jobs_panel(page)
    running = page.locator(".jobs-monitor-item[data-status='running']")
    expect(running).to_contain_text("Model download")

    # Navigating away and back keeps it, without a second job.
    page.get_by_role("tab", name="Agents").click()
    _expect_active_count(page, api_context, 1)
    page.go_back()
    _expect_active_count(page, api_context, 1)

    # So does a refresh.
    page.reload()
    _expect_active_count(page, api_context, 1)
    assert [job["job_id"] for job in _pull_jobs(api_context)] == [job_id]

    # Finishing is announced wherever the user is, once.
    _configure_pull(hold=False)
    expect(page.get_by_role("status").filter(has_text="Model download completed.")).to_be_visible(
        timeout=30_000
    )
    _expect_active_count(page, api_context, 0)
    assert _pull_jobs(api_context)[0]["status"] == "completed"


###############################################################################
def test_failed_model_download_is_reported_away_from_its_page(
    page: Page, base_url: str, api_context: APIRequestContext, held_pull: None
) -> None:
    _start_pull(api_context)
    page.goto(base_url)
    _expect_active_count(page, api_context, 1)

    page.get_by_role("tab", name="Agents").click()
    _configure_pull(hold=False, fail=True)

    alert = page.get_by_role("alert").filter(has_text="Model download failed")
    expect(alert).to_be_visible(timeout=30_000)
    expect(alert).to_contain_text("simulated registry outage")
    _open_jobs_panel(page)
    failed = page.locator(".jobs-monitor-item[data-status='failed']").filter(has_text="Model download")
    expect(failed).to_have_count(1)
    expect(failed).to_contain_text("simulated registry outage")


###############################################################################
def test_job_tracking_resumes_after_a_connection_loss(
    page: Page, base_url: str, api_context: APIRequestContext, held_pull: None
) -> None:
    _start_pull(api_context)
    page.goto(base_url)
    _expect_active_count(page, api_context, 1)
    _open_jobs_panel(page)

    page.context.set_offline(True)
    expect(page.get_by_text("Connection lost")).to_be_visible(timeout=15_000)
    # The job keeps running on the server while the page cannot see it.
    _configure_pull(hold=False)
    page.context.set_offline(False)

    expect(page.get_by_text("Connection lost")).to_be_hidden(timeout=30_000)
    expect(page.get_by_role("status").filter(has_text="Model download completed.")).to_be_visible(
        timeout=30_000
    )


###############################################################################
def test_closing_or_refreshing_with_unsaved_case_input_asks_first_and_then_resets(
    page: Page, base_url: str
) -> None:
    page.goto(base_url)

    def asks_before_unload() -> bool:
        return page.evaluate(
            """() => {
                const event = new Event('beforeunload', { cancelable: true });
                window.dispatchEvent(event);
                return event.defaultPrevented;
            }"""
        )

    assert asks_before_unload() is False
    page.get_by_label("Patient Name").fill("Unsaved Person")
    assert asks_before_unload() is True

    # Confirming the refresh discards the unsaved case.
    page.get_by_label("Visit Date").fill("2026-05-02")
    page.get_by_label("Clinical Input").fill(
        " ".join(["Persistent form content for reload validation."] * 16)
    )
    page.once("dialog", lambda dialog: dialog.accept())
    page.reload()

    expect(page.get_by_label("Patient Name")).to_have_value("")
    expect(page.get_by_label("Visit Date")).to_have_value("")
    expect(page.get_by_label("Clinical Input")).to_have_value("")
