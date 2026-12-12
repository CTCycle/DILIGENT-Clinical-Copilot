# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import asyncio
import re
from contextlib import suppress
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TypeVar, cast

from common.utils.logger import logger
from domain.agents import AgentExecutionContext
from services.llm.runtime_config import LLMRuntimeConfig
from domain.patient_timeline import (
    PatientTimeline,
    PatientTimelineEvent,
    PatientTimelineEventType,
    PatientTimelineGenerationErrorCode,
)
from common.utils.clinical_dates import case_date_order
from common.utils.patterns import DRUG_SUSPENSION_RE
from domain.timeline_dates import (
    EvidenceDate,
    find_evidence_dates,
    normalize_timeline_interval,
)
from services.inspection.normalization import (
    extract_lab_marker,
    normalize_text,
)
from services.clinical.timeline import PatientTimelineExtractor
from services.inspection.runtime import coerce_optional_str
from services.session.text_section_parser import parse_initial_text_sections
from sqlalchemy.exc import IntegrityError

if TYPE_CHECKING:
    from services.agents import AgentService

###############################################################################
T = TypeVar("T")


###############################################################################
def with_input_sections(source: dict[str, Any]) -> dict[str, Any]:
    """Derive section text from the raw input when no analysis has split it.

    Drafts and analyses that stopped before extraction keep only the
    clinician-entered text; the deterministic section split is enough for a
    timeline and never runs a model.
    """
    section_keys = ("anamnesis", "drugs", "laboratory_analysis")
    if any(normalize_text(source.get(key)) for key in section_keys):
        return source
    raw_input = source.get("clinical_input")
    if not isinstance(raw_input, str) or not raw_input.strip():
        return source
    parsed = parse_initial_text_sections(raw_input).sections
    derived = {
        key: parsed[key].text.strip() for key in section_keys if key in parsed
    }
    if not any(derived.values()):
        derived["anamnesis"] = raw_input.strip()
    return {**source, **derived}


###############################################################################
class TimelineGenerationCancelled(Exception):
    """Raised when a timeline job is stopped before its result is persisted."""


###############################################################################
async def _run_awaitable(awaitable: Awaitable[T]) -> T:
    return await awaitable


###############################################################################
async def _extract_timeline(
    extractor: Any,
    *,
    owns_client: bool,
    session_id: int,
    source_payload: dict[str, Any],
) -> PatientTimeline:
    try:
        return await extractor.extract_timeline(
            session_id=session_id, source_payload=source_payload
        )
    finally:
        if owns_client and extractor.client is not None:
            with suppress(Exception):
                await extractor.client.close()


###############################################################################
async def _await_with_stop_check(
    awaitable: Awaitable[T],
    *,
    stop_check: Callable[[], bool] | None,
) -> T:
    if stop_check is None:
        return await awaitable

    task = asyncio.create_task(_run_awaitable(awaitable))
    try:
        while not task.done():
            if stop_check():
                raise TimelineGenerationCancelled("Timeline generation stopped.")
            await asyncio.sleep(0.1)
        if stop_check():
            raise TimelineGenerationCancelled("Timeline generation stopped.")
        return await task
    except BaseException:
        if not task.done():
            task.cancel()
        with suppress(BaseException):
            await task
        raise


###############################################################################
def _raise_if_stopped(stop_check: Callable[[], bool] | None) -> None:
    if stop_check is not None and stop_check():
        raise TimelineGenerationCancelled("Timeline generation stopped.")


###############################################################################
def _report_progress(
    callback: Callable[[float, str], None] | None,
    progress: float,
    message: str,
) -> None:
    if callback is not None:
        callback(progress, message)


_TIMELINE_ERROR_CODES: frozenset[PatientTimelineGenerationErrorCode] = frozenset(
    {
        "network_unavailable",
        "timeout",
        "authentication",
        "rate_limited",
        "upstream_error",
        "invalid_response",
        "configuration",
        "model_not_found",
        "provider_error",
        "unknown",
    }
)


###############################################################################
def _timeline_error_code(exc: BaseException) -> PatientTimelineGenerationErrorCode:
    current: BaseException | None = exc
    visited: set[int] = set()
    provider_error_seen = False
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        candidate = str(getattr(current, "error_code", "") or "").strip()
        if candidate in _TIMELINE_ERROR_CODES and candidate != "provider_error":
            return cast(PatientTimelineGenerationErrorCode, candidate)
        provider_error_seen = provider_error_seen or candidate == "provider_error"
        if isinstance(current, TimeoutError):
            return "timeout"
        text = " ".join(str(current).split()).casefold()
        if any(
            token in text
            for token in ("401", "403", "authentication", "api key", "credential")
        ):
            return "authentication"
        if "429" in text or "rate limit" in text or "rate-limit" in text:
            return "rate_limited"
        # Ollama answers HTTP 404 "model '...' not found" for a missing local model.
        if "http 404" in text or (
            "model" in text
            and "not found" in text
            and "not found for provider" not in text
        ):
            return "model_not_found"
        if any(token in text for token in ("timed out", "timeout", "time out")):
            return "timeout"
        if any(
            token in text
            for token in ("connect", "network", "socket", "winerror 10013")
        ):
            return "network_unavailable"
        if any(
            token in text
            for token in ("invalid json", "validation", "structured output")
        ):
            return "invalid_response"
        if "http 5" in text or "service unavailable" in text:
            return "upstream_error"
        if any(
            token in text
            for token in (
                "no active",
                "model is required",
                "unknown provider",
                "not configured",
                "not found for provider",
                "unsupported provider",
                "does not include the requested model",
                "does not declare a transport endpoint",
                "api key is required",
            )
        ):
            return "configuration"
        current = current.__cause__ or current.__context__
    return "provider_error" if provider_error_seen else "unknown"


###############################################################################
def _timeline_fallback_note(
    *,
    use_cloud_services: bool,
    provider: object,
    model: object,
    error_code: PatientTimelineGenerationErrorCode,
    diagnostic: str | None = None,
) -> str:
    provider_value = coerce_optional_str(provider) or "configured provider"
    provider_label = provider_value.replace("_", "-")
    model_label = coerce_optional_str(model) or "configured model"
    if use_cloud_services:
        provider_key = provider_value.casefold().replace("-", "_")
        credential_hint = (
            "the active OpenCode access key"
            if provider_key == "opencode_go"
            else f"the active {provider_label} credentials"
        )
        messages = {
            "network_unavailable": "The provider could not be reached. Check outbound HTTPS access and retry.",
            "timeout": "The provider did not respond before the configured timeout. Retry when it is responsive.",
            "authentication": f"The provider rejected authentication. Check {credential_hint} and retry.",
            "rate_limited": "The provider rate-limited the request. Wait briefly and retry.",
            "upstream_error": "The provider returned a temporary upstream error. Retry shortly.",
            "invalid_response": "The provider returned invalid structured data. Retry the extraction.",
            "configuration": "The provider or model configuration is incomplete. Check model settings and retry.",
            "model_not_found": "The provider does not offer this model. Choose another model for the agent.",
            "provider_error": "The provider request failed. Check backend logs and retry.",
        }
        message = messages.get(
            error_code,
            "The provider request failed unexpectedly. Check backend logs and retry.",
        )
        if diagnostic:
            message = diagnostic
        note = (
            f"Cloud timeline extraction using {provider_label} / {model_label} "
            f"did not complete. {message}"
        )
        return note[:500]
    local_messages = {
        "timeout": "The local model runtime did not respond before the configured timeout.",
        "invalid_response": "The local model returned invalid structured data.",
        "configuration": "The local model configuration is incomplete.",
        "network_unavailable": "The local model runtime could not be reached.",
        "model_not_found": (
            f"The local model '{model_label}' is not installed. Pull it in Ollama "
            "or choose another model for the agent."
        ),
    }
    message = local_messages.get(
        error_code,
        "Check the configured local model runtime and backend logs for details.",
    )
    return f"Local timeline extraction did not complete. {message} Retry when ready."


###############################################################################
_RANGE_SEPARATOR_RE = re.compile(r"\b(?:to|until|through|till)\b|[\u2013\u2014]", re.IGNORECASE)


###############################################################################
def _explicit_date_fields(
    evidence_date: EvidenceDate,
    end_date: EvidenceDate | None = None,
) -> dict[str, Any]:
    interval = (
        normalize_timeline_interval(evidence_date.interval.value, end_date.interval.value)
        if end_date is not None
        else evidence_date.interval
    )
    if interval is None:
        interval = evidence_date.interval
    timing_text = (
        f"{evidence_date.text} to {end_date.text}"
        if end_date is not None and interval.end_value
        else evidence_date.text
    )
    return {
        "timing_type": "explicit_date",
        "event_date": interval.value,
        "event_date_end": interval.end_value,
        "date_precision": interval.precision,
        "date_certainty": "explicit",
        "extracted_timing_text": timing_text[:240],
    }


###############################################################################
def _is_exposure_range(line: str, dates: list[EvidenceDate]) -> bool:
    """Two therapy dates bound one exposure only when the line marks an end."""
    if len(dates) != 2:
        return False
    between_start = line.find(dates[0].text) + len(dates[0].text)
    between = line[between_start : line.find(dates[1].text, between_start)]
    return bool(DRUG_SUSPENSION_RE.search(line) or _RANGE_SEPARATOR_RE.search(between))


###############################################################################
def _date_clauses(line: str, dates: list[EvidenceDate]) -> list[str]:
    """Split a line so each clause ends at the date it states."""
    clauses: list[str] = []
    cursor = 0
    for index, evidence_date in enumerate(dates):
        token_end = line.find(evidence_date.text, cursor) + len(evidence_date.text)
        clause_end = len(line) if index == len(dates) - 1 else token_end
        clause = line[cursor:clause_end].strip(" ,;")
        clauses.append(re.sub(r"^(?:and|then|,)\s+", "", clause, flags=re.IGNORECASE))
        cursor = clause_end
    return clauses


###############################################################################
def _fallback_section_events(
    text: str,
    *,
    prefix: str,
    event_type: PatientTimelineEventType,
    title: Callable[[str], str],
    sort_base: int,
    exposure_ranges: bool = False,
) -> list[PatientTimelineEvent]:
    """One event per explicitly dated statement, anchored to its source line;
    statements without an explicit date are kept together as undated context."""
    order = case_date_order(text)
    statements: list[tuple[str, str, dict[str, Any]]] = []
    undated: list[str] = []

    for raw_line in text.splitlines():
        line = " ".join(re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", raw_line).split())
        if not line:
            continue
        dates = find_evidence_dates(line, order)
        if not dates:
            undated.append(line)
        elif exposure_ranges and _is_exposure_range(line, dates):
            statements.append((line, line, _explicit_date_fields(dates[0], dates[1])))
        else:
            for clause, evidence_date in zip(_date_clauses(line, dates), dates):
                statements.append(
                    (clause or line, line, _explicit_date_fields(evidence_date))
                )
    if undated:
        context = "\n".join(undated)
        statements.append((context, context, {}))
    return [
        PatientTimelineEvent(
            event_id=f"{prefix}-{index}",
            title=title(description),
            description=description[:450],
            event_type=event_type,
            source="fallback_parser",
            source_evidence=source_evidence[:1000],
            sort_order=sort_base + index - 1,
            **date_fields,
        )
        for index, (description, source_evidence, date_fields) in enumerate(
            statements, start=1
        )
    ]


###############################################################################
class InspectionTimelineMixin:
    session_timeline_repository: Any
    clinical_session_repository: Any
    agent_service: AgentService
    timeline_extractor: Any
    timeline_generation_lock: Any
    timeline_generation_inflight: set[int]
    timeline_generation_cooldown_until: dict[int, float]
    jobs: Any

    # -------------------------------------------------------------------------
    def get_session_timeline(self, session_id: int) -> PatientTimeline | None:
        payload = self.session_timeline_repository.get_latest_session_timeline_record(
            session_id
        )
        if not isinstance(payload, dict):
            return None
        try:
            return PatientTimeline.model_validate(payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Invalid persisted timeline record for session_id=%s: %s",
                session_id,
                exc,
            )
            return None

    # -------------------------------------------------------------------------
    def get_session_timeline_by_id(
        self,
        session_id: int,
        timeline_id: int,
    ) -> PatientTimeline | None:
        payload = self.session_timeline_repository.get_session_timeline_record(
            session_id, timeline_id
        )
        if not isinstance(payload, dict):
            return None
        try:
            return PatientTimeline.model_validate(payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Invalid persisted timeline record for session_id=%s timeline_id=%s: %s",
                session_id,
                timeline_id,
                exc,
            )
            return None

    # -------------------------------------------------------------------------
    def list_session_timelines(self, session_id: int) -> list[dict[str, Any]]:
        return self.session_timeline_repository.list_session_timelines(session_id)

    # -------------------------------------------------------------------------
    def delete_session_timeline(self, session_id: int, timeline_id: int) -> bool:
        return self.session_timeline_repository.delete_session_timeline_record(
            session_id, timeline_id
        )

    # -------------------------------------------------------------------------
    def build_fallback_timeline(
        self,
        *,
        session_id: int,
        source: dict[str, Any],
        generation_note: str | None = None,
        generation_error_code: PatientTimelineGenerationErrorCode | None = None,
    ) -> PatientTimeline:
        events: list[PatientTimelineEvent] = []

        drugs_text = source.get("drugs")
        if normalize_text(drugs_text):
            events.extend(
                _fallback_section_events(
                    str(drugs_text),
                    prefix="therapy",
                    event_type="therapy",
                    title=lambda _: "Therapy context",
                    sort_base=1000,
                    exposure_ranges=True,
                )
            )

        anamnesis_text = source.get("anamnesis")
        if normalize_text(anamnesis_text):
            events.extend(
                _fallback_section_events(
                    str(anamnesis_text),
                    prefix="disease",
                    event_type="disease",
                    title=lambda _: "Clinical symptom context",
                    sort_base=2000,
                )
            )

        labs_text = source.get("laboratory_analysis")
        if normalize_text(labs_text):
            events.extend(
                _fallback_section_events(
                    str(labs_text),
                    prefix="lab",
                    event_type="lab",
                    title=lambda value: extract_lab_marker(value) or "Laboratory findings",
                    sort_base=3000,
                )
            )

        if not events:
            events.append(
                PatientTimelineEvent(
                    event_id="other-1",
                    title="Session clinical context",
                    description="Structured timeline was unavailable; fallback summary retained.",
                    event_type="other",
                    timing_type="uncertain",
                    source="fallback_parser",
                    source_evidence="No structured timeline-relevant fields were available.",
                    sort_order=100,
                )
            )

        return PatientTimeline(
            session_id=session_id,
            generated_at=datetime.now(UTC),
            generation_status="fallback",
            generation_note=generation_note
            or "Timeline extraction was unavailable; deterministic fallback events were built from persisted session fields.",
            generation_error_code=generation_error_code,
            events=events,
        )

    # -------------------------------------------------------------------------
    def _timeline_extractor_for_job(self) -> tuple[Any, bool]:
        """Concurrent jobs may run different agents' models, so each job binds
        its own client; injected extractors are reused as given."""
        shared = self.timeline_extractor
        if (
            type(shared) is not PatientTimelineExtractor
            or shared.client_provider == "injected"
        ):
            return shared, False
        extractor = PatientTimelineExtractor(
            temperature=shared.temperature, timeout_s=shared.timeout_s
        )
        extractor.extraction_retry_attempts = shared.extraction_retry_attempts
        return extractor, True

    # -------------------------------------------------------------------------
    def generate_session_timeline(
        self,
        session_id: int,
        *,
        force_regenerate: bool = False,
        source: dict[str, Any] | None = None,
        agent_context: AgentExecutionContext | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        stop_check: Callable[[], bool] | None = None,
        commit: Callable[[], bool] | None = None,
    ) -> PatientTimeline | None:
        _raise_if_stopped(stop_check)
        safe_session_id = int(session_id)
        now = time.monotonic()
        with self.timeline_generation_lock:
            cooldown_until = self.timeline_generation_cooldown_until.get(
                safe_session_id, 0.0
            )
            if now < cooldown_until:
                raise RuntimeError(
                    "Timeline regeneration is cooling down. Please wait a few seconds and retry."
                )
            if safe_session_id in self.timeline_generation_inflight:
                raise RuntimeError(
                    "Timeline regeneration is already in progress for this session."
                )
            self.timeline_generation_inflight.add(safe_session_id)
        try:
            if not force_regenerate:
                cached = self.get_session_timeline(session_id)
                if (
                    cached is not None
                    and self.session_timeline_repository.is_latest_timeline_current(
                        session_id,
                        agent_revision_id=(
                            agent_context.agent_revision_id if agent_context else None
                        ),
                    )
                ):
                    _raise_if_stopped(stop_check)
                    return cached
            _report_progress(progress_callback, 5, "Preparing session timeline source")
            _raise_if_stopped(stop_check)
            if source is None:
                source = self.session_timeline_repository.get_session_timeline_source(
                    session_id
                )
                if source is None:
                    return None
            source = with_input_sections(source)
            _raise_if_stopped(stop_check)
            # Budget every extractor attempt so retryable failures can be retried.
            extractor, owns_client = self._timeline_extractor_for_job()
            attempt_timeout_s = float(getattr(extractor, "timeout_s", 90.0))
            attempts = int(getattr(extractor, "extraction_retry_attempts", 1))
            timeline_timeout_s = max(
                20.0, min(330.0, attempt_timeout_s * max(1, attempts) + 15.0)
            )
            agent_context = agent_context or self.agent_service.resolve_for_execution(
                capability="timeline"
            )
            agent_overrides = LLMRuntimeConfig.agent_runtime_overrides(agent_context)
            with LLMRuntimeConfig.override_for_run(agent_overrides):
                model_provider, source_model = (
                    LLMRuntimeConfig.resolve_provider_and_model("timeline")
                )
            use_cloud = model_provider != "ollama"
            _report_progress(progress_callback, 15, "Configuring timeline model")

            try:
                _report_progress(
                    progress_callback, 25, "Extracting clinical timeline events"
                )
                with LLMRuntimeConfig.override_for_run(agent_overrides):
                    timeline = asyncio.run(
                        asyncio.wait_for(
                            _await_with_stop_check(
                                _extract_timeline(
                                    extractor,
                                    owns_client=owns_client,
                                    session_id=session_id,
                                    source_payload=source,
                                ),
                                stop_check=stop_check,
                            ),
                            timeout=timeline_timeout_s,
                        )
                    )
                timeline = timeline.model_copy(
                    update={
                        "generation_status": "llm_generated",
                        "source_model": source_model,
                        "source_kind": "cloud" if use_cloud else "local",
                        "model_provider": model_provider,
                    }
                )
            except TimelineGenerationCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                _raise_if_stopped(stop_check)
                error_code = _timeline_error_code(exc)
                logger.warning(
                    "Timeline extraction unavailable for session_id=%s, using deterministic fallback "
                    "error_code=%s error_type=%s",
                    session_id,
                    error_code,
                    type(exc).__name__,
                    exc_info=True,
                )
                diagnostic_method = cast(
                    Callable[[], str] | None,
                    getattr(exc, "user_message", None),
                )
                diagnostic = (
                    diagnostic_method() if callable(diagnostic_method) else None
                )
                timeline = self.build_fallback_timeline(
                    session_id=safe_session_id,
                    source=source,
                    generation_note=_timeline_fallback_note(
                        use_cloud_services=use_cloud,
                        provider=model_provider,
                        model=source_model,
                        error_code=error_code,
                        diagnostic=diagnostic,
                    ),
                    generation_error_code=error_code,
                )
                timeline = timeline.model_copy(
                    update={
                        "source_model": source_model,
                        "source_kind": "cloud" if use_cloud else "local",
                        "model_provider": model_provider,
                    }
                )
                _report_progress(
                    progress_callback, 82, "Using deterministic fallback chronology"
                )
            else:
                _report_progress(progress_callback, 82, "Timeline events extracted")
            _raise_if_stopped(stop_check)
            if commit is not None and not commit():
                raise TimelineGenerationCancelled("Timeline generation stopped.")
            _report_progress(progress_callback, 92, "Saving generated timeline")
            try:
                persisted = (
                    self.session_timeline_repository.create_session_timeline_record(
                        session_id,
                        timeline.model_dump(mode="json"),
                        source_text_hash=source.get("source_text_hash"),
                        agent_revision_id=agent_context.agent_revision_id,
                    )
                )
            except IntegrityError as exc:
                # The agent only gains a saved reference here, so it can be
                # deleted while generation runs.
                raise RuntimeError(
                    "The timeline could not be saved because its session or "
                    "agent was deleted during generation."
                ) from exc
            with self.timeline_generation_lock:
                self.timeline_generation_cooldown_until.pop(safe_session_id, None)
            if isinstance(persisted, dict):
                validated = PatientTimeline.model_validate(persisted)
                _report_progress(progress_callback, 98, "Timeline saved")
                return validated
            _report_progress(progress_callback, 98, "Timeline saved")
            return timeline
        finally:
            with self.timeline_generation_lock:
                self.timeline_generation_inflight.discard(safe_session_id)
