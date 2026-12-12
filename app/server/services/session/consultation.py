# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from common.utils.logger import logger
from configurations.startup import get_server_settings
from domain.clinical.entities import (
    PatientData,
    PatientDrugs,
    PatientRucamAssessmentBundle,
    PipelineIssue,
)
from services.clinical.hepatox_core import HepatoxConsultation
from services.clinical.job_progress import ClinicalConsultationProgressCallback
from services.llm.cloud import LLMError


###############################################################################
class ClinicalSessionConsultationMixin:

    # -------------------------------------------------------------------------
    async def run_consultation(
        self: Any,
        *,
        payload: PatientData,
        analysis_drugs: PatientDrugs,
        prepared_inputs,
        consultation_context: str | None,
        report_language: str,
        rag_query: dict[str, str] | None,
        rucam_bundle: PatientRucamAssessmentBundle,
        issues: list[PipelineIssue],
        progress_callback: Callable[[str, float], None] | None,
        stop_check: Callable[[], None] | None,
    ) -> tuple[HepatoxConsultation, str | None]:
        clinical_session = self.hepatox_consultation_cls(
            analysis_drugs,
            patient_name=payload.name,
        )
        effective_inputs = prepared_inputs
        if (
            prepared_inputs is not None
            and consultation_context is not None
            and prepared_inputs.clinical_context != consultation_context
        ):
            effective_inputs = replace(
                prepared_inputs,
                clinical_context=consultation_context,
            )
        final_report: str | None = None
        start_time = time.perf_counter()
        consultation_timeout_s = self._resolve_consultation_timeout()
        try:
            consultation_progress_callback = ClinicalConsultationProgressCallback(
                progress_callback=progress_callback,
            )
            drug_assessment = await asyncio.wait_for(
                clinical_session.run_analysis(
                    prepared_inputs=effective_inputs,
                    visit_date=payload.visit_date,
                    report_language=report_language,
                    rag_query=rag_query,
                    rucam_bundle=rucam_bundle,
                    progress_callback=consultation_progress_callback,
                ),
                timeout=consultation_timeout_s,
            )
            self.run_stop_check(stop_check)
            elapsed = time.perf_counter() - start_time
            logger.info("Hepato-toxicity consultation required %.4f seconds", elapsed)
            if isinstance(drug_assessment, dict):
                clinical_session.latest_drug_assessment_payload = drug_assessment
                raw_final_report = drug_assessment.get("final_report")
                if isinstance(raw_final_report, str):
                    final_report = raw_final_report.strip()
                elif raw_final_report is None:
                    final_report = None
                else:
                    final_report = str(raw_final_report).strip()
            issues.extend(getattr(clinical_session, "pipeline_issues", []))
        except TimeoutError as exc:
            self.append_warning_issue(
                issues,
                code="clinical_llm_timeout",
                message=(
                    "Clinical LLM analysis timed out; report generated without "
                    "per-drug synthesis."
                ),
            )
            logger.warning(
                "Clinical LLM timeout after %.1fs: %s",
                consultation_timeout_s,
                type(exc).__name__,
            )
        except LLMError as exc:
            self.append_warning_issue(
                issues,
                code="clinical_llm_unavailable",
                message=(
                    "Clinical LLM analysis is unavailable; report generated without "
                    "per-drug synthesis."
                ),
            )
            logger.warning(
                "Clinical LLM unavailable: %s",
                type(exc).__name__,
            )
        used_fallback_report = not bool(str(final_report or "").strip())
        if used_fallback_report:
            final_report = self._build_consultation_fallback_report(
                analysis_drugs=analysis_drugs,
                report_language=report_language,
            )
        return clinical_session, final_report

    # -------------------------------------------------------------------------
    @staticmethod
    def _build_consultation_fallback_report(
        *,
        analysis_drugs: PatientDrugs,
        report_language: str,
    ) -> str:
        unique_drugs: list[str] = []
        seen_drugs: set[str] = set()
        for entry in analysis_drugs.entries:
            name = (entry.name or "").strip()
            if not name or name.casefold() in seen_drugs:
                continue
            seen_drugs.add(name.casefold())
            unique_drugs.append(name)
            if len(unique_drugs) >= 8:
                break
        if report_language.lower().startswith("it"):
            if unique_drugs:
                return (
                    "Report finale generato in modalità di fallback per indisponibilità del motore clinico. "
                    f"Farmaci sospetti identificati nel testo: {', '.join(unique_drugs)}. "
                    "Rivedere manualmente la valutazione clinica e la conclusione specialistica originale."
                )
            return (
                "Report finale generato in modalità di fallback per indisponibilità del motore clinico. "
                "Non sono stati identificati farmaci sospetti affidabili; è necessaria revisione manuale."
            )
        if unique_drugs:
            return (
                "Final report generated in fallback mode because clinical synthesis was unavailable. "
                f"Suspected drugs detected from source text: {', '.join(unique_drugs)}. "
                "Manual review against the original specialist assessment is required."
            )
        return (
            "Final report generated in fallback mode because clinical synthesis was unavailable. "
            "No reliable suspected drugs were detected; manual specialist review is required."
        )

    # -------------------------------------------------------------------------
    @classmethod
    def _resolve_consultation_timeout(cls: type[Any]) -> float:
        runtime = get_server_settings().runtime
        configured = float(runtime.clinical_llm_timeout)
        return cls._resolve_runtime_timeout(
            base_timeout_s=configured,
            cloud_cap_s=float(runtime.cloud_llm_timeout_cap),
        )

