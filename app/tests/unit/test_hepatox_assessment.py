# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import asyncio
from datetime import date

import pytest
from common.prompts.clinical_assessment import (
    LIVERTOX_CLINICAL_SYSTEM_PROMPT,
    LIVERTOX_CLINICAL_USER_PROMPT,
    LIVERTOX_CONCLUSION_SYSTEM_PROMPT,
    LIVERTOX_REVISION_CLINICAL_SYSTEM_PROMPT,
    LIVERTOX_REVISION_CLINICAL_USER_PROMPT,
    LIVERTOX_REVISION_CONCLUSION_SYSTEM_PROMPT,
)
from domain.clinical import (
    ClinicalLabEntry,
    DrugClinicalAssessment,
    DrugEntry,
    DrugRucamAssessment,
    DrugSuspensionContext,
    PatientDrugs,
    PatientLabTimeline,
    PipelineIssue,
    RucamComponentAssessment,
)
from services.clinical.drug_analysis import DrugAnalysisService
from services.clinical.analysis_runner import (
    MODEL_OUTPUT_INCOMPLETE,
    AnalysisRunner,
    assess_pattern_compatibility,
    assess_temporal_plausibility,
    resolve_livertox_data_for_entry,
    summarize_drug_source_context,
)
from services.clinical.hepatox_core import HepatoxConsultation
from services.clinical.pattern_analyzer import HepatotoxicityPatternAnalyzer
from services.clinical.report_finalizer import ReportFinalizer
from services.clinical.exposure_timeline import ExposureTimelineService
from services.clinical.rag_support import RagSupportService
from services.text.normalization import normalize_drug_query_name


###############################################################################
def build_test_consultation() -> HepatoxConsultation:
    consultation = HepatoxConsultation.__new__(HepatoxConsultation)
    consultation.report_finalizer = ReportFinalizer()
    consultation.exposure_timeline = ExposureTimelineService()
    consultation.similarity_search = None
    consultation.rag_support = RagSupportService(
        similarity_search=None,
        max_excerpt_length=10000,
        rag_candidate_k=10,
        rag_top_n=5,
        rag_use_reranking=False,
        pipeline_issues=[],
    )
    return consultation


###############################################################################
class FlakyChatClient:

    # -------------------------------------------------------------------------
    def __init__(self, *, fail_count: int, response: object) -> None:
        self.fail_count = max(int(fail_count), 0)
        self.response = response
        self.calls = 0

    # -------------------------------------------------------------------------
    async def chat(self, **kwargs):  # type: ignore[no-untyped-def]
        _ = kwargs
        self.calls += 1
        if self.calls <= self.fail_count:
            raise RuntimeError("temporary provider failure")
        return self.response


###############################################################################
def test_assess_payload_returns_determined_score_when_labs_present() -> None:
    analyzer = HepatotoxicityPatternAnalyzer()
    timeline = PatientLabTimeline(
        entries=[
            ClinicalLabEntry(
                marker_name="ALT",
                value=100.0,
                upper_limit_normal=50.0,
                sample_date="2025-01-10",
                source="laboratory_analysis",
            ),
            ClinicalLabEntry(
                marker_name="ALP",
                value=200.0,
                upper_limit_normal=100.0,
                sample_date="2025-01-10",
                source="laboratory_analysis",
            ),
        ]
    )

    assessment = analyzer.assess_payload(timeline)

    assert assessment.status == "ok"
    assert assessment.issues == []
    assert assessment.score.classification == "cholestatic"
    assert assessment.score.r_score == pytest.approx(1.0)


###############################################################################
def test_assess_payload_raises_when_labs_missing_and_not_overridden() -> None:
    analyzer = HepatotoxicityPatternAnalyzer()
    timeline = PatientLabTimeline(entries=[])

    assessment = analyzer.assess_payload(timeline)

    assert assessment.status == "undetermined_due_to_missing_labs"
    assert assessment.score.classification == "indeterminate"
    assert any(
        issue.code == "missing_hepatotoxicity_inputs" for issue in assessment.issues
    )
    assert any(issue.severity == "warning" for issue in assessment.issues)


###############################################################################
def test_request_drug_analysis_retries_on_transient_failure() -> None:
    consultation = build_test_consultation()
    consultation.llm_client = FlakyChatClient(
        fail_count=1,
        response={"content": "Recovered clinical paragraph."},
    )
    consultation.llm_model = "test-model"
    consultation.chat_supports_temperature = True
    consultation.temperature = 0.0
    consultation.analysis_retry_attempts = 2

    result = asyncio.run(
        DrugAnalysisService(
            llm_client=consultation.llm_client,
            llm_model=consultation.llm_model,
            exposure_timeline=consultation.exposure_timeline,
            retry_attempts=consultation.analysis_retry_attempts,
        ).request_drug_analysis(
            drug_name="Acetaminophen",
            canonical_name="acetaminophen",
            origins=["therapy"],
            extraction_metadata=[],
            livertox_status="matched",
            excerpt="Acetaminophen can cause dose-related liver injury.",
            rag_context=None,
            clinical_context="No additional context.",
            suspension=DrugSuspensionContext(suspended=False),
            visit_date=date(2025, 4, 14),
            pattern_summary="Observed liver injury pattern: hepatocellular.",
            metadata={"likelihood_score": "A"},
            rucam=DrugRucamAssessment(
                drug_name="Acetaminophen",
                injury_type_for_rucam="hepatocellular",
                total_score=7,
                causality_category="probable",
                confidence="moderate",
                components=[
                    RucamComponentAssessment(
                        component_key="time_to_onset",
                        label="Time to onset",
                        score=2,
                        status="scored",
                    )
                ],
                limitations=["Sparse follow-up"],
                summary="Structured RUCAM summary.",
                calculation_method="structured_rucam",
                estimated=False,
            ),
            report_language="en",
        )
    )

    assert result == "Recovered clinical paragraph."
    assert consultation.llm_client.calls == 2


###############################################################################
def test_livertox_prompt_removes_per_drug_management_recommendation_directive() -> None:
    assert "Do not speculate, add outside facts" in LIVERTOX_CLINICAL_SYSTEM_PROMPT
    assert "Use only the provided LiverTox excerpt" in LIVERTOX_CLINICAL_SYSTEM_PROMPT
    assert (
        "Language map: en=English, it=Italian, de=German, fr=French, es=Spanish."
        in LIVERTOX_CLINICAL_SYSTEM_PROMPT
    )
    assert (
        "Do not provide drug-level monitoring or management recommendations"
        in LIVERTOX_CLINICAL_USER_PROMPT
    )
    assert (
        "Do not invent data or output JSON, YAML, XML, tables, or fenced code"
        in LIVERTOX_CLINICAL_USER_PROMPT
    )
    assert "RUCAM evidence:" in LIVERTOX_CLINICAL_USER_PROMPT
    assert "Estimated RUCAM:" not in LIVERTOX_CLINICAL_USER_PROMPT
    assert "authoritative Hy's Law status" in LIVERTOX_CLINICAL_SYSTEM_PROMPT
    assert "Use the authoritative Hy's Law status" in LIVERTOX_CLINICAL_USER_PROMPT
    assert (
        "If a patient-record RUCAM score is supplied, treat it as supportive"
        in LIVERTOX_CLINICAL_USER_PROMPT
    )
    assert (
        "Do not mention drugs absent from the supplied report."
        in LIVERTOX_CONCLUSION_SYSTEM_PROMPT
    )
    assert (
        "treat prior report language as comparison-only context"
        in LIVERTOX_REVISION_CLINICAL_SYSTEM_PROMPT.lower()
    )
    assert (
        "Write a clinician-facing revision assessment body"
        in LIVERTOX_REVISION_CLINICAL_USER_PROMPT
    )
    assert (
        "Treat previous report wording as comparison-only context if present."
        in LIVERTOX_REVISION_CLINICAL_USER_PROMPT
    )
    assert (
        "writing the final integrated revision synthesis"
        in LIVERTOX_REVISION_CONCLUSION_SYSTEM_PROMPT
    )


###############################################################################
def test_render_matched_drug_section_contains_deterministic_rucam_summary() -> None:
    consultation = build_test_consultation()
    entry = DrugClinicalAssessment(
        drug_name="Pantozol",
        match_status="accepted_verified",
        match_confidence=0.92,
        match_reason="exact_alias_ranked",
        evidence_quality="weak_alias_or_class_match",
        evidence_warnings=["Drug match is not a direct canonical match."],
        matched_livertox_row={"likelihood_score": "C"},
        paragraph="Core clinical narrative.",
        rucam=DrugRucamAssessment(
            drug_name="Pantozol",
            injury_type_for_rucam="cholestatic",
            total_score=6,
            causality_category="probable",
            confidence="moderate",
            components=[
                RucamComponentAssessment(
                    component_key="course",
                    label="Course after withdrawal",
                    score=2,
                    status="scored",
                )
            ],
            limitations=["No confirmed rechallenge"],
            summary="Structured RUCAM for Pantozol.",
            calculation_method="structured_rucam",
            estimated=False,
        ),
    )

    rendered = consultation.report_finalizer.render_matched_drug_section(entry)

    assert "**RUCAM**: Structured RUCAM score: 6 (probable)." in rendered
    assert "Local evidence match: weak_alias_or_class_match" in rendered
    assert "Drug match is not a direct canonical match." in rendered
    # Sentence-final warnings are joined without doubled punctuation.
    assert ".." not in rendered and ".;" not in rendered


###############################################################################
def test_finalize_patient_report_uses_global_synthesis_section_header() -> None:
    consultation = build_test_consultation()

    async def fake_generate_conclusion(**kwargs):  # type: ignore[no-untyped-def]
        _ = kwargs
        return "Integrated recommendations."

    report = asyncio.run(
        consultation.report_finalizer.finalize_report(
            [
                DrugClinicalAssessment(
                    drug_name="Acetaminophen",
                    match_status="accepted_verified",
                    matched_livertox_row={"likelihood_score": "A"},
                    paragraph="Per-drug assessment.",
                )
            ],
            clinical_context="Clinical context",
            report_language="en",
            generate_conclusion=fake_generate_conclusion,
        )
    )

    assert report is not None
    assert "## Global Synthesis and Clinical Recommendations" in report
    assert "## Conclusion" not in report


###############################################################################
def test_empty_model_output_uses_fallback_text_and_flags_the_report() -> None:
    # A provider returning an empty structured object ({}) must never be
    # rendered as a drug section or as the global synthesis.
    drug_analysis = DrugAnalysisService(
        llm_client=FlakyChatClient(fail_count=0, response={"content": "{}"}),
        llm_model="test-model",
        exposure_timeline=ExposureTimelineService(),
        retry_attempts=1,
    )
    issues: list[PipelineIssue] = []
    runner = AnalysisRunner(
        drugs=PatientDrugs(entries=[DrugEntry(name="Amoxicillin")]),
        exposure_timeline=ExposureTimelineService(),
        drug_analysis=drug_analysis,
        rag_support=build_test_consultation().rag_support,
        report_finalizer=ReportFinalizer(),
        max_parallel_analyses=1,
        pipeline_issues=issues,
        resolve_livertox_data_for_entry=lambda **kwargs: {},
        emit_progress=lambda *args, **kwargs: None,
    )

    async def empty_analysis() -> str:
        return DrugAnalysisService.coerce_chat_text({"content": "{}"})

    async def prepare(*, idx, drug_entry, **context):  # type: ignore[no-untyped-def]
        _ = context
        entry = DrugClinicalAssessment(
            drug_name=drug_entry.name,
            match_status="accepted_verified",
            matched_livertox_row={"likelihood_score": "A"},
        )
        return entry, (idx, empty_analysis())

    result = asyncio.run(
        runner._build_clinical_assessment(
            {},
            normalized_context="Clinical context",
            visit_date=None,
            report_language="en",
            pattern_summary="Hepatocellular pattern.",
            rag_query=None,
            rucam_bundle=None,
            progress_callback=None,
            prepare_fn=prepare,
            finalize_fn=runner.report_finalizer.finalize_report,
            generate_conclusion=drug_analysis.generate_conclusion,
        )
    )

    assert result.final_report is not None
    assert "{}" not in result.final_report
    assert result.entries[0].paragraph == ReportFinalizer.build_error_paragraph(result.entries[0])
    assert "## Global Synthesis and Clinical Recommendations" not in result.final_report
    [issue] = issues
    assert issue.code == MODEL_OUTPUT_INCOMPLETE
    assert "Amoxicillin, global synthesis" in issue.message


###############################################################################
def test_finalize_patient_report_lists_drug_identification_with_original_names() -> None:
    consultation = build_test_consultation()

    async def fake_generate_conclusion(**kwargs):  # type: ignore[no-untyped-def]
        _ = kwargs
        return "Integrated recommendations."

    report = asyncio.run(
        consultation.report_finalizer.finalize_report(
            [
                DrugClinicalAssessment(
                    drug_name="Augmentin",
                    match_status="accepted_verified",
                    matched_livertox_row={"likelihood_score": "A"},
                    paragraph="Per-drug assessment.",
                    terminology_status="verified",
                    terminology_source="rxnorm",
                    resolved_ingredients=["amoxicillin", "clavulanate"],
                ),
                DrugClinicalAssessment(
                    drug_name="Hydroxazine",
                    match_status="ambiguous_requires_review",
                    ambiguous_match=True,
                    terminology_status="ambiguous",
                    resolved_ingredients=["hydroxyzine"],
                ),
            ],
            clinical_context="Clinical context",
            report_language="en",
            generate_conclusion=fake_generate_conclusion,
        )
    )

    assert report is not None
    assert "## Drug Identification" in report
    assert "| Augmentin | amoxicillin, clavulanate | verified | rxnorm |" in report
    # An ambiguous identity never shows a resolved ingredient.
    assert "| Hydroxazine | — |" in report


###############################################################################
def test_finalize_patient_report_renders_deterministic_matched_and_unresolved_sections() -> (
    None
):
    consultation = build_test_consultation()

    async def fake_generate_conclusion(**kwargs):  # type: ignore[no-untyped-def]
        _ = kwargs
        return None

    report = asyncio.run(
        consultation.report_finalizer.finalize_report(
            [
                DrugClinicalAssessment(
                    drug_name="Pantozol",
                    match_status="accepted_verified",
                    matched_livertox_row={"likelihood_score": "C"},
                    paragraph=(
                        "**Pantozol - LiverTox score C**\n\n"
                        "**Report**\n\n"
                        "**Pantozol - LiverTox score C**\n"
                        "Core clinical narrative.\n"
                        "**Bibliography source**: LiverTox\n"
                        "medication\n"
                        "- **Simvastatin** - 20 mg orally."
                    ),
                ),
                DrugClinicalAssessment(
                    drug_name="Carboplatin",
                    match_status="accepted_verified",
                    matched_livertox_row={"likelihood_score": "D"},
                    paragraph="Carboplatin narrative.",
                ),
                DrugClinicalAssessment(
                    drug_name="ulteriore ciclo (originariamente previsto il",
                    match_status="unresolved",
                    missing_livertox=True,
                    paragraph="Ignored unresolved paragraph.",
                ),
            ],
            clinical_context="Clinical context",
            report_language="en",
            generate_conclusion=fake_generate_conclusion,
        )
    )

    assert report is not None
    assert report.count("**Pantozol - LiverTox score C**") == 1
    assert report.count("**Carboplatin - LiverTox score D**") == 1
    assert report.count("**Report**") == 2
    assert "Simvastatin" not in report
    assert "## Unresolved Drug Mentions" in report
    assert "ulteriore ciclo (originariamente previsto il" in report
    assert "No matching drug record found in the local knowledge base." in report


###############################################################################
def test_finalize_patient_report_keeps_matched_drug_without_excerpt() -> None:
    consultation = build_test_consultation()

    async def fake_generate_conclusion(**kwargs):  # type: ignore[no-untyped-def]
        _ = kwargs
        return None

    report = asyncio.run(
        consultation.report_finalizer.finalize_report(
            [
                DrugClinicalAssessment(
                    drug_name="Valium",
                    match_status="accepted_verified",
                    missing_livertox=True,
                    matched_livertox_row={"likelihood_score": "D"},
                    paragraph="Valium: local LiverTox excerpt not available.",
                )
            ],
            clinical_context="Clinical context",
            report_language="en",
            generate_conclusion=fake_generate_conclusion,
        )
    )

    assert report is not None
    assert "**Valium - LiverTox score D**" in report
    assert (
        "Matched drug record found, but no local LiverTox excerpt is available."
        in report
    )


###############################################################################
def test_finalize_patient_report_renders_probable_identity_as_matched() -> (
    None
):
    consultation = build_test_consultation()

    async def fake_generate_conclusion(**kwargs):  # type: ignore[no-untyped-def]
        _ = kwargs
        return None

    report = asyncio.run(
        consultation.report_finalizer.finalize_report(
            [
                DrugClinicalAssessment(
                    drug_name="Abiraterone",
                    match_status="accepted_probable",
                    missing_livertox=False,
                    matched_livertox_row={"likelihood_score": "C"},
                    extracted_excerpts=["Abiraterone excerpt."],
                    paragraph="Abiraterone clinical narrative.",
                )
            ],
            clinical_context="Clinical context",
            report_language="en",
            generate_conclusion=fake_generate_conclusion,
        )
    )

    assert report is not None
    assert "**Abiraterone - LiverTox score C**" in report
    assert "Abiraterone clinical narrative." in report
    assert "## Unresolved Drug Mentions" not in report


###############################################################################
def test_livertox_data_resolution_rejoins_component_match_to_original_regimen() -> None:
    resolved = {
        "piperacillina tazobactam": {
            "normalized_name": "piperacillina tazobactam",
            "match_status": "unresolved",
            "missing_livertox": True,
            "raw_mentions": ["Piperacillina/tazobactam"],
        },
        "piperacillina": {
            "normalized_name": "piperacillina",
            "match_status": "accepted_verified",
            "missing_livertox": False,
            "raw_mentions": ["Piperacillina/tazobactam"],
            "matched_livertox_row": {"drug_name": "Piperacillin"},
            "extracted_excerpts": ["Piperacillin excerpt."],
        },
    }

    payload = resolve_livertox_data_for_entry(
        raw_name="Piperacillina/tazobactam",
        normalized_key="piperacillina tazobactam",
        resolved_drugs=resolved,
    )

    assert payload["match_status"] == "accepted_verified"
    assert payload["matched_livertox_row"]["drug_name"] == "Piperacillin"


###############################################################################
def test_component_evidence_keeps_the_combination_identity_unresolved() -> None:
    consultation = build_test_consultation()
    consultation.rag_support = type(
        "FakeRagSupport",
        (),
        {"select_excerpt": staticmethod(lambda excerpts: excerpts[0] if excerpts else None)},
    )()
    raw_name = "Amoxicillin-clavulanate"
    resolved = {
        normalize_drug_query_name(raw_name): {
            "normalized_name": "amoxicillin clavulanate",
            "match_status": "unresolved",
            "missing_livertox": True,
            "raw_mentions": [raw_name],
            "terminology": {"status": "unresolved"},
        },
        "amoxicillin": {
            "normalized_name": "amoxicillin",
            "match_status": "accepted_verified",
            "missing_livertox": False,
            "raw_mentions": [raw_name],
            "matched_livertox_row": {"drug_name": "Amoxicillin"},
            "extracted_excerpts": ["Amoxicillin excerpt."],
            "terminology": {
                "status": "verified",
                "source": "chembl",
                "ingredients": [{"name": "Amoxicillin"}],
            },
        },
    }

    entry, _, _ = asyncio.run(
        AnalysisRunner.build_drug_assessment_base(
            drug_entry=DrugEntry(name=raw_name, source="therapy"),
            resolved_drugs=resolved,
            visit_date=date(2026, 10, 22),
            pattern_summary="hepatocellular",
            rucam_by_key={},
            resolve_livertox_data_for_entry=resolve_livertox_data_for_entry,
            exposure_timeline=consultation.exposure_timeline,
            rag_support=consultation.rag_support,
        )
    )

    # The component's LiverTox evidence is used, but labelled as such; the
    # Drug Identification table reports the product's own (unresolved) identity.
    assert entry.matched_livertox_row == {"drug_name": "Amoxicillin"}
    assert entry.terminology_status == "unresolved"
    assert entry.terminology_source is None
    assert entry.resolved_ingredients == []
    assert any("via component amoxicillin" in warning for warning in entry.evidence_warnings)
    table = ReportFinalizer.render_drug_identification_section([entry], "en")
    assert table is not None
    assert "verified" not in table.split("\n")[-1]


###############################################################################
def test_build_drug_assessment_base_attaches_claim_narrative_for_matched_drug() -> None:
    consultation = build_test_consultation()
    consultation.rag_support = type(
        "FakeRagSupport",
        (),
        {
            "select_excerpt": staticmethod(
                lambda excerpts: excerpts[0] if excerpts else None
            )
        },
    )()
    resolved = {
        "abiraterone": {
            "normalized_name": "abiraterone",
            "match_status": "accepted_verified",
            "missing_livertox": False,
            "matched_livertox_row": {"drug_name": "Abiraterone"},
            "extracted_excerpts": ["Abiraterone has been linked to liver injury."],
            "raw_mentions": ["Abiraterone"],
        }
    }

    entry, knowledge_prompt, excerpts = asyncio.run(
        AnalysisRunner.build_drug_assessment_base(
            drug_entry=DrugEntry(
                name="Abiraterone",
                source="therapy",
                therapy_start_date="2024-05-31",
            ),
            resolved_drugs=resolved,
            visit_date=date(2025, 2, 18),
            pattern_summary="cholestatic",
            rucam_by_key={},
            resolve_livertox_data_for_entry=resolve_livertox_data_for_entry,
            exposure_timeline=consultation.exposure_timeline,
            rag_support=consultation.rag_support,
        )
    )

    assert entry.drug_name == "Abiraterone"
    assert entry.match_status == "accepted_verified"
    assert entry.narrative is not None
    assert entry.claims
    assert entry.claims[0].source == "source_text"
    assert entry.claims[0].evidence_quote == excerpts[0]
    assert knowledge_prompt == ""


###############################################################################
def test_build_drug_assessment_base_normalizes_oversized_match_reason() -> None:
    consultation = build_test_consultation()
    consultation.rag_support = type(
        "FakeRagSupport",
        (),
        {
            "select_excerpt": staticmethod(
                lambda excerpts: excerpts[0] if excerpts else None
            )
        },
    )()
    reasons = [
        "cache_hit_previous_match",
        "identity proposed by configured LLM",
        "identity accepted only after unique local evidence resolution",
    ]
    resolved = {
        "acetaminophen": {
            "normalized_name": "acetaminophen",
            "match_status": "accepted_verified",
            "match_reason": "; ".join(reasons),
            "match_notes": reasons,
            "missing_livertox": False,
            "matched_livertox_row": {"drug_name": "Acetaminophen"},
            "extracted_excerpts": ["Acetaminophen excerpt."],
            "raw_mentions": ["Acetaminophen"],
        }
    }

    entry, _, _ = asyncio.run(
        AnalysisRunner.build_drug_assessment_base(
            drug_entry=DrugEntry(name="Acetaminophen", source="therapy"),
            resolved_drugs=resolved,
            visit_date=date(2025, 2, 18),
            pattern_summary="indeterminate",
            rucam_by_key={},
            resolve_livertox_data_for_entry=resolve_livertox_data_for_entry,
            exposure_timeline=consultation.exposure_timeline,
            rag_support=consultation.rag_support,
        )
    )

    assert entry.match_reason == reasons[0]
    assert entry.match_notes == reasons


###############################################################################
def test_unresolved_mentions_include_rucam_summary_when_available() -> None:
    consultation = build_test_consultation()
    section = consultation.report_finalizer.render_unresolved_mentions_section(
        [
            DrugClinicalAssessment(
                drug_name="UnknownX",
                match_status="unresolved",
                missing_livertox=True,
                rucam=DrugRucamAssessment(
                    drug_name="UnknownX",
                    injury_type_for_rucam="indeterminate",
                    total_score=3,
                    causality_category="possible",
                    confidence="low",
                    components=[],
                    limitations=["Missing serial labs"],
                    summary="Structured RUCAM only.",
                    calculation_method="structured_rucam",
                    estimated=False,
                ),
            )
        ]
    )

    assert section is not None
    assert "UnknownX" in section
    assert "No matching drug record found in the local knowledge base." in section
    assert "Structured RUCAM score: 3 (possible)." in section
    assert "### UnknownX" in section
    assert "before causality is assigned" in section


###############################################################################
def test_unresolved_candidate_details_render_names_without_raw_payloads() -> None:
    consultation = build_test_consultation()
    section = consultation.report_finalizer.render_unresolved_mentions_section(
        [
            DrugClinicalAssessment(
                drug_name="Diazepam",
                match_status="ambiguous_requires_review",
                ambiguous_match=True,
                match_candidates=["Diazepam oral", "Diazepam intravenous"],
            )
        ]
    )

    assert section is not None
    assert "Diazepam oral, Diazepam intravenous" in section
    assert "{'drug_name':" not in section


###############################################################################
def test_sanitize_renderable_body_removes_structured_dili_section() -> None:
    consultation = build_test_consultation()
    entry = DrugClinicalAssessment(
        drug_name="Pembrolizumab",
        paragraph=(
            "Clinical narrative before appendix.\n\n"
            "### Structured DILI Assessment Report\n\n"
            "```json\n"
            '{"liver_injury_probable":"High"}\n'
            "```\n"
        ),
    )

    sanitized = consultation.report_finalizer.sanitize_renderable_body(entry)

    assert sanitized == "Clinical narrative before appendix."


###############################################################################
def test_remove_redundant_report_sentence_truncates_structured_dili_section() -> None:
    raw = (
        "Clinical narrative before appendix.\n\n"
        "### Structured DILI Assessment Report\n\n"
        "```json\n"
        '{"liver_injury_probable":"High"}\n'
        "```\n"
    )

    cleaned = ReportFinalizer.remove_redundant_report_sentence(raw)

    assert cleaned == "Clinical narrative before appendix."


###############################################################################
def test_source_text_evidence_produces_high_confidence_claim() -> None:
    narrative = AnalysisRunner.build_clinical_narrative(
        drug_name="Amoxicillin",
        excerpts=["Patient started amoxicillin before ALT increase."],
        rucam=None,
        missing_livertox=False,
        evidence_warnings=[],
    )

    assert narrative.claims[0].source == "source_text"
    assert (
        narrative.claims[0].evidence_quote
        == "Patient started amoxicillin before ALT increase."
    )
    assert narrative.claims[0].confidence == "high"
    assert narrative.claims[0].requires_review is False


###############################################################################
def test_long_source_text_evidence_is_truncated_for_claim_quote() -> None:
    long_excerpt = "OVERVIEW " + ("Abiraterone liver injury evidence. " * 80)

    narrative = AnalysisRunner.build_clinical_narrative(
        drug_name="Abiraterone",
        excerpts=[long_excerpt],
        rucam=None,
        missing_livertox=False,
        evidence_warnings=[],
    )

    evidence_quote = narrative.claims[0].evidence_quote
    assert evidence_quote is not None
    assert len(evidence_quote) <= 1000
    assert evidence_quote.endswith("[truncated]")
    assert long_excerpt.startswith(evidence_quote.removesuffix(" [truncated]"))


###############################################################################
def test_blank_source_text_evidence_falls_back_to_review_claim() -> None:
    narrative = AnalysisRunner.build_clinical_narrative(
        drug_name="Abiraterone",
        excerpts=["   \n\t  "],
        rucam=None,
        missing_livertox=False,
        evidence_warnings=[],
    )

    assert narrative.claims[0].source == "unknown"
    assert narrative.claims[0].evidence_quote is None
    assert narrative.claims[0].confidence == "low"
    assert narrative.claims[0].requires_review is True


###############################################################################
def test_missing_evidence_claim_requires_review_and_renders_warning() -> None:
    narrative = AnalysisRunner.build_clinical_narrative(
        drug_name="Unknown Herb",
        excerpts=[],
        rucam=DrugRucamAssessment(
            drug_name="Unknown Herb",
            total_score=None,
            causality_category="not assessable",
            confidence="low",
            calculation_method="structured_rucam",
            limitations=["insufficient follow-up labs"],
            data_sufficient=False,
        ),
        missing_livertox=True,
        evidence_warnings=["missing_livertox_match"],
    )
    entry = DrugClinicalAssessment(
        drug_name="Unknown Herb",
        match_status="unresolved",
        evidence_quality="weak",
        claims=narrative.claims,
        narrative=narrative,
    )

    assert narrative.claims[0].source == "unknown"
    assert narrative.claims[0].confidence == "low"
    assert narrative.claims[0].requires_review is True
    assert all(claim.confidence != "high" for claim in narrative.claims)
    rendered = ReportFinalizer.render_clinical_commentary(entry)
    assert "Clinical commentary" in rendered
    assert "Clinical review is required" in rendered
    assert "insufficient follow-up labs" in rendered


###############################################################################
def test_summarize_drug_source_context_uses_entry_source() -> None:
    therapy = DrugEntry(name="Drug A", source="therapy")
    anamnesis = DrugEntry(name="Drug B", source="anamnesis")
    assert "therapy" in summarize_drug_source_context(therapy).lower()
    assert "anamnesis" in summarize_drug_source_context(anamnesis).lower()


###############################################################################
def test_temporal_plausibility_reflects_available_timing_fields() -> None:
    rich = DrugEntry(
        name="Drug A",
        therapy_start_date="2026-01-01",
        suspension_status=True,
    )
    poor = DrugEntry(name="Drug B")
    assert "sequence" in assess_temporal_plausibility(rich, None).lower()
    assert "limited" in assess_temporal_plausibility(poor, None).lower()


###############################################################################
def test_pattern_compatibility_handles_missing_excerpt() -> None:
    entry = DrugEntry(name="Drug A")
    message = assess_pattern_compatibility(entry, "mixed", None)
    assert "unavailable" in message.lower()
