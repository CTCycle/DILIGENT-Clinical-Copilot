# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from functools import partial
from collections.abc import Callable
from typing import Any

from common.utils.logger import logger
from services.llm.runtime_config import LLMRuntimeConfig
from domain.clinical.entities import (
    ClinicalPipelineValidationError,
    ClinicalSectionExtractionResult,
    DrugRucamAssessment,
    PatientData,
    PipelineIssue,
)
from domain.clinical.robustness import NormalizedDocument
from services.clinical.job_progress import (
    CLINICAL_PROGRESS_MESSAGES,
    ClinicalJobCancelled,
)
from services.clinical.language import ClinicalLanguageDetector
from services.runtime.jobs import JobErrorSanitizer, JobManager

NOT_AVAILABLE = "Not available"
PATIENT_LINE_TEMPLATE = "- **Patient:** {value}"


###############################################################################
def build_failed_session_payload(
    *,
    payload: PatientData,
    patient_image_base64: str | None,
    issues: list[dict[str, Any]],
    error_message: str,
    elapsed_seconds: float,
    section_extraction: ClinicalSectionExtractionResult | None = None,
) -> dict[str, Any]:
    language_result = ClinicalLanguageDetector.detect(payload)
    input_character_counts = {
        "anamnesis": len(payload.anamnesis or ""),
        "drugs": len(payload.drugs or ""),
        "laboratory_analysis": len(payload.laboratory_analysis or ""),
    }
    safe_error_message = "Clinical analysis failed before completion."
    runtime_settings = {
        "text_extraction_model": LLMRuntimeConfig.get_text_extraction_model(),
        "clinical_model": LLMRuntimeConfig.get_clinical_model(),
        "resolved_runtime": {},
        "stage_elapsed_ms": {},
        "fallback_reasons": {},
        "structured_failure_kind": {},
    }
    return {
        "patient_name": payload.name,
        "patient_visit_date": payload.visit_date,
        "session_timestamp": datetime.now(UTC),
        "hepatic_pattern": "indeterminate",
        "anamnesis": None,
        "drugs": None,
        "laboratory_analysis": None,
        "text_extraction_model": LLMRuntimeConfig.get_text_extraction_model(),
        "clinical_model": LLMRuntimeConfig.get_clinical_model(),
        "total_duration": elapsed_seconds,
        "final_report": None,
        "detected_drugs": [],
        "matched_drugs": [],
        "issues": issues,
        "session_status": "failed",
        "session_result_payload": {
            "report": "",
            "issues": issues,
            "error": safe_error_message,
            "failure_metadata": {
                "failure_stage": "clinical_analysis",
                "error_code": "clinical_job_failed",
                "error_type": type(error_message).__name__,
                "input_character_counts": input_character_counts,
                "has_patient_image": bool(patient_image_base64),
            },
            "pattern_status": "failed",
            "detected_drugs": [],
            "anamnesis_drugs": [],
            "anamnesis_diseases": [],
            "matched_drugs": [],
            "rucam_assessments": [],
            "lab_timeline": [],
            "onset_context": None,
            "detected_input_language": language_result.detected_input_language,
            "report_language": language_result.report_language,
            "relevant_drugs": [],
            "excluded_drugs": [],
            "unresolved_drugs": [],
            "resolved_runtime": {},
            "stage_elapsed_ms": {},
            "fallback_reasons": {},
            "structured_failure_kind": {},
            "structured_case": {},
            "section_extraction": None,
            "runtime_settings": runtime_settings,
        },
    }


###############################################################################
class NarrativeBuilder:
    BUNDLES: dict[str, dict[str, str]] = {
        "en": {
            "no_data": "- No data provided.",
            "summary_title": "# Clinical Visit Summary",
            "patient": PATIENT_LINE_TEMPLATE,
            "visit_date": "- **Visit date:** {value}",
            "anamnesis_title": "## Anamnesis",
            "no_anamnesis": "_No anamnesis provided._",
            "pattern_title": "## Hepatotoxicity Pattern",
            "classification": "- **Classification:** {value}",
            "r_score": "- **R-score:** {value}",
            "therapy_title": "## Reported Therapy",
            "detected_drugs": "**Detected drugs ({count}):** {value}",
            "historical_title": "## Historical Drug Mentions",
            "historical_mentions": "- **Historical mentions ({count}):** {value}",
            "rucam_title": "## RUCAM Evidence",
            "rucam_scored_item": "- **{drug}**: patient-record score {score} ({category}); DILIGENT did not independently recalculate it.",
            "rucam_structured_item": "- **{drug}**: structured RUCAM score {score} ({category}); treat it as supportive evidence, not a dispositive diagnosis.",
            "rucam_evidence_item": "- **{drug}**: criterion-level RUCAM evidence captured; no numerical updated-RUCAM total was calculated (clinical review required).",
            "warnings_title": "## Warnings",
            "consistency_warning": "- Structured RUCAM classifies {drugs} as excluded despite their inclusion in the active analysis set. Review before clinical use.",
            "report_title": "## Clinical Report",
            "no_report": "No clinical report generated.",
            "none_detected": "None detected",
        },
        "it": {
            "no_data": "- Nessun dato fornito.",
            "summary_title": "# Sintesi Visita Clinica",
            "patient": "- **Paziente:** {value}",
            "visit_date": "- **Data visita:** {value}",
            "anamnesis_title": "## Anamnesi",
            "no_anamnesis": "_Anamnesi non fornita._",
            "pattern_title": "## Pattern di Epatotossicità",
            "classification": "- **Classificazione:** {value}",
            "r_score": "- **R-score:** {value}",
            "therapy_title": "## Terapia Riportata",
            "detected_drugs": "**Farmaci rilevati ({count}):** {value}",
            "historical_title": "## Menzioni Farmaci Anamnestiche",
            "historical_mentions": "- **Menzioni storiche ({count}):** {value}",
            "rucam_title": "## Evidenze RUCAM",
            "rucam_scored_item": "- **{drug}**: punteggio riportato nel record del paziente {score} ({category}); DILIGENT non lo ha ricalcolato in modo indipendente.",
            "rucam_structured_item": "- **{drug}**: punteggio RUCAM strutturato {score} ({category}); trattarlo come evidenza di supporto, non come diagnosi dispositiva.",
            "rucam_evidence_item": "- **{drug}**: acquisite evidenze RUCAM a livello di criterio; nessun totale numerico RUCAM aggiornato è stato calcolato (richiede revisione clinica).",
            "warnings_title": "## Avvisi",
            "consistency_warning": "- Il RUCAM strutturato classifica {drugs} come esclusi nonostante siano inclusi nell'analisi attiva. Verificare prima dell'uso clinico.",
            "report_title": "## Report Clinico",
            "no_report": "Nessun report clinico generato.",
            "none_detected": "Nessuno rilevato",
        },
        "de": {
            "no_data": "- Keine Daten angegeben.",
            "summary_title": "# Zusammenfassung des Klinischen Besuchs",
            "patient": PATIENT_LINE_TEMPLATE,
            "visit_date": "- **Besuchsdatum:** {value}",
            "anamnesis_title": "## Anamnese",
            "no_anamnesis": "_Keine Anamnese angegeben._",
            "pattern_title": "## Hepatotoxizitätsmuster",
            "classification": "- **Klassifikation:** {value}",
            "r_score": "- **R-Score:** {value}",
            "therapy_title": "## Angegebene Therapie",
            "detected_drugs": "**Erkannte Medikamente ({count}):** {value}",
            "historical_title": "## Historische Medikamentenerwähnungen",
            "historical_mentions": "- **Historische Erwähnungen ({count}):** {value}",
            "rucam_title": "## RUCAM-Evidenz",
            "rucam_scored_item": "- **{drug}**: im Patientenrecord dokumentierter Score {score} ({category}); DILIGENT hat ihn nicht unabhängig neu berechnet.",
            "rucam_structured_item": "- **{drug}**: strukturierter RUCAM-Score {score} ({category}); als unterstützende Evidenz, nicht als dispositive Diagnose behandeln.",
            "rucam_evidence_item": "- **{drug}**: RUCAM-Evidenz auf Kriterienebene erfasst; kein numerischer aktualisierter RUCAM-Gesamtwert berechnet (klinische Prüfung erforderlich).",
            "warnings_title": "## Warnhinweise",
            "consistency_warning": "- Der strukturierte RUCAM stuft {drugs} als ausgeschlossen ein, obwohl sie in der aktiven Analyse enthalten sind. Vor klinischer Verwendung prüfen.",
            "report_title": "## Klinischer Bericht",
            "no_report": "Kein klinischer Bericht erstellt.",
            "none_detected": "Keine erkannt",
        },
        "fr": {
            "no_data": "- Aucune donnée fournie.",
            "summary_title": "# Résumé de la Visite Clinique",
            "patient": PATIENT_LINE_TEMPLATE,
            "visit_date": "- **Date de visite:** {value}",
            "anamnesis_title": "## Anamnèse",
            "no_anamnesis": "_Aucune anamnèse fournie._",
            "pattern_title": "## Profil d’Hépatotoxicité",
            "classification": "- **Classification:** {value}",
            "r_score": "- **Score R:** {value}",
            "therapy_title": "## Traitement Rapporté",
            "detected_drugs": "**Médicaments détectés ({count}) :** {value}",
            "historical_title": "## Mentions Médicamenteuses Antérieures",
            "historical_mentions": "- **Mentions historiques ({count}) :** {value}",
            "rucam_title": "## Éléments probants RUCAM",
            "rucam_scored_item": "- **{drug}** : score du dossier patient {score} ({category}) ; DILIGENT ne l’a pas recalculé indépendamment.",
            "rucam_structured_item": "- **{drug}** : score RUCAM structuré {score} ({category}) ; le traiter comme un élément de soutien, et non comme un diagnostic décisif.",
            "rucam_evidence_item": "- **{drug}** : éléments RUCAM au niveau des critères recueillis ; aucun total numérique RUCAM actualisé n’a été calculé (révision clinique requise).",
            "warnings_title": "## Avertissements",
            "consistency_warning": "- Le RUCAM structuré classe {drugs} comme exclus alors qu'ils figurent dans l'analyse active. Vérifier avant usage clinique.",
            "report_title": "## Rapport Clinique",
            "no_report": "Aucun rapport clinique généré.",
            "none_detected": "Aucun détecté",
        },
        "es": {
            "no_data": "- No se proporcionaron datos.",
            "summary_title": "# Resumen de la Visita Clínica",
            "patient": "- **Paciente:** {value}",
            "visit_date": "- **Fecha de visita:** {value}",
            "anamnesis_title": "## Anamnesis",
            "no_anamnesis": "_No se proporcionó anamnesis._",
            "pattern_title": "## Patrón de Hepatotoxicidad",
            "classification": "- **Clasificación:** {value}",
            "r_score": "- **Puntuación R:** {value}",
            "therapy_title": "## Tratamiento Referido",
            "detected_drugs": "**Fármacos detectados ({count}):** {value}",
            "historical_title": "## Menciones Históricas de Fármacos",
            "historical_mentions": "- **Menciones históricas ({count}):** {value}",
            "rucam_title": "## Evidencia RUCAM",
            "rucam_scored_item": "- **{drug}**: puntuación registrada en el paciente {score} ({category}); DILIGENT no la recalculó de forma independiente.",
            "rucam_structured_item": "- **{drug}**: puntuación RUCAM estructurada {score} ({category}); tratarla como evidencia de apoyo, no como diagnóstico dispositiva.",
            "rucam_evidence_item": "- **{drug}**: evidencia RUCAM a nivel de criterios capturada; no se calculó un total numérico actualizado de RUCAM (requiere revisión clínica).",
            "warnings_title": "## Advertencias",
            "consistency_warning": "- El RUCAM estructurado clasifica {drugs} como excluidos aunque están incluidos en el análisis activo. Revisar antes del uso clínico.",
            "report_title": "## Informe Clínico",
            "no_report": "No se generó un informe clínico.",
            "none_detected": "Ninguno detectado",
        },
    }

    # -------------------------------------------------------------------------
    @staticmethod
    def bundle(report_language: str) -> dict[str, str]:
        if report_language.startswith("de"):
            return NarrativeBuilder.BUNDLES["de"]
        if report_language.startswith("fr"):
            return NarrativeBuilder.BUNDLES["fr"]
        if report_language.startswith("es"):
            return NarrativeBuilder.BUNDLES["es"]
        if report_language.startswith("it"):
            return NarrativeBuilder.BUNDLES["it"]
        return NarrativeBuilder.BUNDLES["en"]

    # -------------------------------------------------------------------------
    @staticmethod
    def build_bullet_list(content: str | None, *, no_data_label: str) -> list[str]:
        lines: list[str] = []
        if content:
            for entry in content.splitlines():
                stripped = entry.strip()
                if stripped:
                    lines.append(f"- {stripped}")
        if not lines:
            lines.append(no_data_label)
        return lines

    # -------------------------------------------------------------------------
    @staticmethod
    def compact_spacing(content: str) -> str:
        cleaned: list[str] = []
        previous_blank = False
        for raw_line in content.splitlines():
            line = raw_line.rstrip()
            if not line:
                if previous_blank:
                    continue
                previous_blank = True
                cleaned.append("")
                continue
            previous_blank = False
            cleaned.append(line)
        return "\n".join(cleaned).strip()

    # -------------------------------------------------------------------------
    @staticmethod
    def build_patient_narrative(
        *,
        patient_label: str,
        visit_label: str,
        anamnesis: str | None,
        drugs_text: str | None,
        pattern_score,
        pattern_strings: dict[str, str],
        detected_drugs: list[str],
        anamnesis_detected_drugs: list[str],
        rucam_assessments: list[DrugRucamAssessment] | None = None,
        report_language: str,
        issues: list[PipelineIssue],
        final_report: str | None,
    ) -> str:
        bundle = NarrativeBuilder.bundle(report_language)
        classification = getattr(pattern_score, "classification", NOT_AVAILABLE)
        r_score = pattern_strings.get("r_score", NOT_AVAILABLE)
        drug_summary = (
            ", ".join(detected_drugs) if detected_drugs else bundle["none_detected"]
        )

        sections: list[str] = []

        header_section = [
            bundle["summary_title"],
            "",
            bundle["patient"].format(value=patient_label),
            bundle["visit_date"].format(value=visit_label),
        ]
        sections.append("\n".join(header_section))

        anamnesis_content = anamnesis if anamnesis else bundle["no_anamnesis"]
        sections.append("\n".join([bundle["anamnesis_title"], "", anamnesis_content]))

        pattern_section = [
            bundle["pattern_title"],
            "",
            bundle["classification"].format(value=classification),
            bundle["r_score"].format(value=r_score),
        ]
        sections.append("\n".join(pattern_section))

        therapy_section = [bundle["therapy_title"], ""]
        therapy_section.extend(
            NarrativeBuilder.build_bullet_list(
                drugs_text,
                no_data_label=bundle["no_data"],
            )
        )
        therapy_section.extend(
            [
                "",
                bundle["detected_drugs"].format(
                    count=len(detected_drugs), value=drug_summary
                ),
            ]
        )
        sections.append("\n".join(therapy_section))

        anamnesis_drug_summary = (
            ", ".join(anamnesis_detected_drugs)
            if anamnesis_detected_drugs
            else bundle["none_detected"]
        )
        sections.append(
            "\n".join(
                [
                    bundle["historical_title"],
                    "",
                    bundle["historical_mentions"].format(
                        count=len(anamnesis_detected_drugs),
                        value=anamnesis_drug_summary,
                    ),
                ]
            )
        )
        if rucam_assessments:
            rucam_section = [bundle["rucam_title"], ""]
            for assessment in rucam_assessments:
                is_source_reported = (
                    assessment.calculation_method == "source_reported"
                    and not assessment.estimated
                    and assessment.total_score is not None
                )
                is_structured = (
                    assessment.calculation_method == "structured_rucam"
                    and not assessment.estimated
                    and assessment.total_score is not None
                )
                rucam_section.append(
                    bundle[
                        "rucam_scored_item"
                        if is_source_reported
                        else (
                            "rucam_structured_item"
                            if is_structured
                            else "rucam_evidence_item"
                        )
                    ].format(
                        drug=assessment.drug_name,
                        score=assessment.total_score,
                        category=assessment.causality_category,
                        confidence=assessment.confidence,
                    )
                )
            sections.append("\n".join(rucam_section))

        excluded_active_drugs = [
            assessment.drug_name
            for assessment in (rucam_assessments or [])
            if assessment.causality_category == "excluded"
            and assessment.drug_name in detected_drugs
        ]
        warning_messages = [f"- {issue.message}" for issue in issues]
        if excluded_active_drugs:
            warning_messages.append(
                bundle["consistency_warning"].format(
                    drugs=", ".join(excluded_active_drugs)
                )
            )
        if warning_messages:
            sections.append(
                "\n".join([bundle["warnings_title"], "", *warning_messages])
            )

        clinical_report_section = [bundle["report_title"], ""]
        clinical_report_section.append(
            final_report.strip() if final_report else bundle["no_report"]
        )
        sections.append("\n".join(clinical_report_section))

        return NarrativeBuilder.compact_spacing("\n\n".join(sections))


###############################################################################
def _failure_error(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


###############################################################################
async def _persist_clinical_failure(
    issues: list[dict[str, Any]],
    error_message: str,
    error: dict[str, str],
    *,
    service: Any,
    payload: PatientData,
    patient_image_base64: str | None,
    session_id: int,
    section_extraction: ClinicalSectionExtractionResult | None,
    job_started_at: float,
    commit: Callable[[], None],
) -> None:
    commit()
    failed = build_failed_session_payload(
        payload=payload,
        patient_image_base64=patient_image_base64,
        issues=issues,
        error_message=error_message,
        elapsed_seconds=(time.perf_counter() - job_started_at),
        section_extraction=section_extraction,
    )
    failed["lifecycle_error"] = error
    await asyncio.to_thread(
        service.session_repository.complete_clinical_session,
        session_id,
        failed,
    )


###############################################################################
async def execute_clinical_job(
    service: Any,
    payload: PatientData,
    patient_image_base64: str | None,
    job_id: str,
    session_id: int,
    section_extraction: ClinicalSectionExtractionResult | None = None,
    normalized_document: NormalizedDocument | None = None,
    report_mode: str = "faithful_only",
) -> dict[str, Any]:
    # The agent revision was validated at launch and its frozen runtime is
    # active here; nothing re-reads the global model configuration.
    logger.info(
        "Running clinical job %s with agent %s", job_id, LLMRuntimeConfig.active_agent()
    )
    service.reset_runtime_diagnostics()
    ensure_not_cancelled = partial(
        ensure_clinical_job_not_cancelled,
        job_manager=service.job_manager,
        job_id=job_id,
    )
    report_progress = partial(
        report_clinical_job_progress,
        job_manager=service.job_manager,
        job_id=job_id,
        record_stage=partial(service.session_repository.record_progress, session_id),
    )

    commit = partial(
        commit_clinical_job, job_manager=service.job_manager, job_id=job_id
    )
    ensure_not_cancelled()

    report_progress(
        stage="clinical",
        progress=2.0,
        detail="preflight.validated",
    )
    job_started_at = time.perf_counter()
    persist_failure = partial(
        _persist_clinical_failure,
        service=service,
        payload=payload,
        patient_image_base64=patient_image_base64,
        session_id=session_id,
        section_extraction=section_extraction,
        job_started_at=job_started_at,
        commit=commit,
    )

    try:
        result = await service.process_single_patient(
            payload,
            patient_image_base64=patient_image_base64,
            section_extraction=section_extraction,
            normalized_document=normalized_document,
            report_mode=report_mode,
            progress_callback=report_progress,
            stop_check=ensure_not_cancelled,
            commit=commit,
            session_id=session_id,
        )
    except ClinicalJobCancelled:
        service.job_manager.update_result(
            job_id,
            {
                "progress_status": "cancelled",
                "progress_message": "Clinical analysis cancelled.",
            },
        )
        return {}
    except ClinicalPipelineValidationError as exc:
        serialized_issues = [issue.model_dump() for issue in exc.issues]
        await persist_failure(
            serialized_issues,
            str(exc),
            _failure_error(
                "validation_failed",
                "The clinical input did not pass pipeline validation.",
            ),
        )
        service.job_manager.update_result(
            job_id,
            {
                "validation_error": str(exc),
                "issues": serialized_issues,
            },
        )
        raise
    except Exception as exc:
        if service.job_manager.should_stop(job_id):
            return {}
        failure_issue = PipelineIssue(
            severity="error",
            code="clinical_job_failed",
            message=str(exc).strip() or "Clinical analysis failed unexpectedly.",
        ).model_dump()
        await persist_failure(
            [failure_issue],
            str(exc),
            _failure_error(
                "clinical_job_failed",
                JobErrorSanitizer.build_safe_job_error_message(exc),
            ),
        )
        raise
    report_progress(stage="completed", progress=100.0)
    return result


###############################################################################
def ensure_clinical_job_not_cancelled(*, job_manager: JobManager, job_id: str) -> None:
    if job_manager.should_stop(job_id):
        raise ClinicalJobCancelled("Clinical job stop requested.")


###############################################################################
def commit_clinical_job(*, job_manager: JobManager, job_id: str) -> None:
    """Refuse further cancellation right before the session outcome is saved."""
    if not job_manager.try_commit(job_id):
        raise ClinicalJobCancelled("Clinical job stop requested.")


###############################################################################
def report_clinical_job_progress(
    stage: str,
    progress: float,
    detail: str | None = None,
    *,
    job_manager: JobManager,
    job_id: str,
    record_stage: Callable[..., None] | None = None,
) -> None:
    ensure_clinical_job_not_cancelled(job_manager=job_manager, job_id=job_id)
    bounded = min(100.0, max(0.0, float(progress)))
    effective_stage = detail if detail in CLINICAL_PROGRESS_MESSAGES else stage
    message = CLINICAL_PROGRESS_MESSAGES.get(
        effective_stage, effective_stage.replace("_", " ").strip()
    )
    job_manager.update_progress(job_id, bounded)
    snapshot = job_manager.get_job_status(job_id)
    elapsed_seconds = 0.0
    previous_stage = None
    if snapshot is not None:
        created_at = snapshot.get("created_at", 0.0)
        last_activity_at = snapshot.get("last_activity_at", 0.0)
        if last_activity_at > 0.0:
            elapsed_seconds = round(last_activity_at - created_at, 1)
        previous_stage = (snapshot.get("result") or {}).get("progress_stage")
    job_manager.update_result(
        job_id,
        {
            "progress_stage": effective_stage,
            "progress_message": message,
            "progress_elapsed": elapsed_seconds,
        },
    )
    # Persist stage changes only; fractional sub-stage ticks stay in memory.
    if record_stage is not None and effective_stage != previous_stage:
        record_stage(stage=effective_stage, percent=bounded, message=message)
    logger.info(
        "[job=%s] Progress: %.1f%% | %s",
        job_id,
        bounded,
        message,
    )
