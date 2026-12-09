# DILI Assessment Workflow
Last updated: 2026-12-09

## Open The DILI Agent
Open **DILI Agent** from the sidebar.

This is the main assessment page. It collects clinical context and submits a structured request to the backend analysis endpoint.

Typical input areas include:
- patient identifier or case identifier
- patient age or demographics
- suspected medication or exposure
- clinical history
- laboratory values
- symptoms
- timing information
- notes or free-text clinical context
- optional file upload where enabled
- **Save as draft** and **Run DILI analysis** actions

On a first empty assessment, the page may show a small optional **Get started with DILI Agent** callout. Use **Show me** for the three-step tour of clinical input, patient name/date, and review/run, or use **Open Settings** to open model and provider setup. The tour can be closed with its X button and reopened from header **Help**.

## Enter Clinical Context
Use clear, specific, structured text. Prefer input like:

```text
Patient: 54-year-old adult
Suspected medication: ExampleDrug
Exposure timing: Started 21 days before liver enzyme rise
Labs: ALT 820, AST 610, ALP 160, total bilirubin 3.2
Symptoms: fatigue, jaundice
Relevant negatives: no known viral hepatitis in available records
Clinical question: assess whether this pattern is compatible with DILI
```

Avoid vague input like:

```text
Patient has liver issue. Check DILI.
```

When available, include the laboratory-specific upper limits of normal, pretreatment or baseline liver chemistry, exact drug start and stop dates, follow-up liver chemistry after discontinuation, and explicit alternative-cause workup. These details materially affect case qualification, R-ratio interpretation, dechallenge, and causality review.

## Run The Assessment
Select **Run DILI analysis**. A short setup dialog opens with three steps:
**Preflight → Agent → Review**. Nothing is sent to a model
until you select **Start analysis**.

1. **Preflight** runs the existing safety checks for the exact session
   configuration. Blocking issues stop the setup; use **Fix in input** to jump
   to the field, correct it, and reopen the dialog (it restarts at Preflight
   and re-runs the checks). Warnings can be accepted. Below the issues,
   **What DILIGENT understood** shows the deterministic section split
   (Anamnesis, Current therapy, Laboratory analysis) with each section's
   heading basis, line range, and source excerpt; sections flagged for review
   are expanded. **Edit in clinical input** closes the dialog and selects that
   passage in the original text. This is a preliminary section assignment, not
   the final clinical extraction.
2. **Agent** chooses the agent for this session (the default is
   preselected; only active agents with DILI Assessment enabled are listed).
   It shows the agent's revision, clinical and extraction models, instructions and evidence sources. The agent's retrieval
   policy decides the sources: **LiverTox**, **FDA DILIrank 2.0**, and
   **Indexed documents**; none means LLM knowledge only. If the agent excludes
   LiverTox, an accuracy warning is shown: its drug-level hepatotoxicity
   evidence is then removed from the causality assessment as well as from the
   narrative. Changing the agent re-runs the checks. Edit agents in **Agents**; nothing is changed from here.
3. **Review** summarizes patient, visit date, input readiness, the agent and
   revision, sources, and the preflight result. If you changed the agent,
   the checks re-run before **Start analysis** is enabled. Start can
   only be triggered once per run.

**Cancel** closes the dialog without starting and keeps your input; your
choices are kept until the analysis starts or you select **Clear all**.

**Start analysis** saves the input as a session, queues the analysis, and opens
that session's report page (`/report/:sessionId`). The DILI Agent page is then
cleared and ready for the next patient: you can start further analyses while
earlier ones keep running. Analyses run in the background up to the
**Maximum concurrent DILI analyses** limit in Settings → General; additional
analyses wait in a queue and start automatically, oldest first.

## Follow An Analysis On Its Report Page

The report page is where an analysis is monitored and controlled. Its compact header
stays visible while the page scrolls and shows the patient, the session
status, and the actions that apply:

- **Queued**: the position in the queue. The analysis starts when a slot frees.
- **Running**: a spinner with the current pipeline stage (for example
  *Normalizing drug names* or *Retrieving evidence*) and the backend message.
  The spinner disappears as soon as the session stops running.
- **Cancel analysis** (queued or running) asks for confirmation. A queued
  analysis is cancelled at once. A running one stops at its next safe step;
  a model call already in progress finishes first, and the page says so.
- **Completed**: the report, with **Copy** and **Download**.
- **Failed** or **Cancelled**: the reason, and any report produced before the
  stop. *Interrupted* means the application stopped while the analysis ran; it
  is not restarted automatically.

A collapsible **Clinical input** section shows exactly what was submitted.
You can leave the page, refresh, or close the browser: reopening the report
(or the session in Clinical Sessions) reconnects to the live progress.
If the connection to the backend drops, the page keeps the last loaded state
and shows **Connection lost, retrying…**; after repeated failures it says the
application cannot be reached, keeps retrying, and offers **Reconnect** to try
at once.

## Save And Reopen A Draft

Use **Save as draft** to keep an unfinished input without running anything.
The draft is a session with status *Draft*; later saves update the same
session, and the page shows when it was last saved or that there are unsaved
changes. Reopen a draft from **Clinical Sessions** → **Edit draft**; the page
address keeps the draft open after a refresh. Launching a draft turns that
same session into the analysis, so no duplicate is created. A draft can also
generate a Patient Timeline without running the analysis.

Drafts, like all sessions, are stored in the configured SQLite or PostgreSQL
database, not in browser storage. The case you are typing stays when you move
to another page and back, but an input that was never saved is lost on refresh:
the browser asks you to confirm before it refreshes or closes with unsaved
input, and opening another draft asks before it replaces what you typed.

Expected result:
- the application submits structured clinical input and the session
  configuration to the backend
- the backend uses the configured provider with any session model overrides
- the report page shows the generated DILI assessment or a clear error message

**Settings → Providers & Models** holds the shared index (RAG) settings of the document
library; the agent's evidence sources decide whether a given session uses it.
If the library is selected but unavailable, the setup blocks until you
deselect it or repair the cache. A selected source that is not imported
(for example DILIrank) is reported as unavailable in the report, which is not a
negative finding.

During evidence retrieval the progress message states whether selected
sources are being consulted or retrieval is skipped (LLM knowledge only). If
evidence preparation exceeds its bounded runtime, the assessment continues
without that prepared evidence and reports a warning for review.

If the run fails:
- confirm backend health
- confirm model provider configuration is saved
- confirm an active access key exists if required
- confirm Ollama is running for local Ollama models
- review backend console output for structured errors

## Review The Generated Report
Reports open on their session's page (`/report/:sessionId`), reached
automatically after **Start analysis** or through **Open report** in Clinical
Sessions. The header shows the patient, visit date, evidence sources, and
models used (session overrides are tagged). **← Clinical Sessions** returns to
the session list.

Treat the report as a decision-support draft, not a final diagnosis.

Review for:
- consistency between exposure timeline and reported interpretation
- correct interpretation of the presentation liver chemistry pattern
- correct use of laboratory-specific ULNs in the R ratio
- explicit handling of pretreatment or baseline abnormalities
- mention of confounders and alternative causes
- consistency between conclusion and supplied evidence
- unsupported assumptions or invented facts
- drug-resolution review flags for ambiguous, missing, or unvalidated RxNav/LiverTox matches
- explicit missing-data statements rather than silent negatives
- the twelve acceptance-question answers and their supporting quotes
- drug-specific rather than global attribution of dechallenge evidence

The main report is a readable clinical DILI evaluation with per-drug narrative
commentary and a concise deterministic adjudication summary. The full structured
DILI dossier is retained as an audit artifact in the session result payload and
should be used to verify the clinical narrative before reuse.

The structured dossier explicitly reports:
- liver-injury case qualification separately from drug causality
- pretreatment baseline status when dated baseline chemistry is available
- presentation R-ratio phenotype and longitudinal laboratory context
- longitudinal exposure and lab timeline events
- dose changes, restart or rechallenge mentions, and drug-specific dechallenge evidence
- Hy's Law state and why it is or is not met
- competing-cause states as `excluded`, `not_excluded`, `unknown`, or `missing_data`
- a patient-record RUCAM score only when one is explicitly supplied for the current patient
- otherwise a non-scoring RUCAM criterion-evidence checklist with limitations
- an internal structured causality synthesis for review, not a validated DILIN score

LiverTox likelihood is drug-level evidence about known hepatotoxic potential. It is not the current patient's causality probability and must not be interpreted as a patient-specific diagnosis or RUCAM score.

Drug matching statuses can include:
- `accepted_exact_livertox`
- `accepted_rxnav_validated`
- `accepted_livertox_without_rxnav`
- `ambiguous_requires_review`
- `missing_rxnav`
- `missing_livertox`
- `rejected_false_positive`

Ambiguous matches require review and are not treated as authoritative LiverTox evidence. A LiverTox excerpt indicates available monograph text, not automatic proof that the drug identity is clinically correct.

If the report is incomplete or wrong:
1. Add missing clinical details.
2. Correct the input.
3. Re-run the assessment.
4. Compare the new output with the previous one.

Agentic revisions are subject to the same deterministic clinical safety checks as the primary report before a revised report is persisted as successful. A revision cannot rely on LLM QA alone to override unresolved competing causes, unsupported Hy's Law assertions, overstated causality, LiverTox/RUCAM provenance conflicts, or rechallenge safeguards.

## Copy Or Export Output
Use **Copy**, **Expand**, and **Download** on the report page to move the report into the local workflow.
Plain-text copy removes Markdown formatting only: identifiers, hyphenated drug names and ISO dates are kept, and tables become tab-separated rows.
The report header's evidence sources come from the executed run, not from editable session metadata. The submitted medication list appears under **Reported Therapy** because it can include stopped drugs.
If the model returned no usable text for a drug section or the global synthesis, that section shows the insufficient-data fallback, the **Warnings** section names it, and the session is flagged for human review; rerun the assessment when the model is available.

Before reusing output:
- verify dates
- verify lab values, ULNs, and units
- verify drug names and dosing
- verify whether any RUCAM score was actually supplied for this patient
- remove placeholders and unsupported statements
- add human reviewer attribution according to local policy
