# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

from common.utils.languages import (
    VALIDATION_MESSAGE_BUNDLES,
    resolve_supported_language_code,
)
from domain.clinical.entities import (
    ClinicalPipelineValidationError,
    PatientData,
    PipelineIssue,
)
from domain.clinical.validation import ValidationMessageBundle


###############################################################################
def build_validation_bundle(report_language: str) -> ValidationMessageBundle:
    language_code = resolve_supported_language_code(report_language)
    message_bundle = VALIDATION_MESSAGE_BUNDLES.get(
        language_code,
        VALIDATION_MESSAGE_BUNDLES["en"],
    )
    return ValidationMessageBundle(**message_bundle)


###############################################################################
def ensure_required_sections(
    payload: PatientData,
    *,
    bundle: ValidationMessageBundle,
) -> None:
    issues: list[PipelineIssue] = []
    if not (payload.anamnesis or "").strip():
        issues.append(
            PipelineIssue(
                severity="error",
                code="missing_anamnesis",
                message=bundle.missing_anamnesis,
                field="anamnesis",
            )
        )
    if payload.visit_date is None:
        issues.append(
            PipelineIssue(
                severity="error",
                code="missing_visit_date",
                message=bundle.missing_visit_date,
                field="visit_date",
            )
        )
    if issues:
        raise ClinicalPipelineValidationError(issues=issues, message=issues[0].message)


