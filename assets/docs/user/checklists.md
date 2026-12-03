# User Checklists
Last updated: 2026-12-03

## Windows desktop launch checklist

1. Verify the portable EXE or MSI against the matching `.sha256` file.
2. Open the portable EXE, or launch the installed MSI application.
3. Confirm the window title is `DILIGENT Clinical Copilot` and the window responds.
4. If startup fails, inspect `%LOCALAPPDATA%\DILIGENT\data\cache\logs\desktop-backend.log` and `state\desktop-backend-ready.json`.
5. Confirm the ready-file port returns `200` from `/api/health`.

## Recommended End-to-end Journey
1. Start DILIGENT with the packaged desktop app, or run `setup_and_maintenance.ps1` for source/development mode.
2. Confirm the UI opens.
3. In source mode, confirm backend health at `http://127.0.0.1:7690/api/health`; in packaged mode, use the port recorded in `desktop-backend-ready.json`.
4. Open **Settings → Providers & Models** and add and activate any required access key.
5. Open **Agents** and check the models and evidence sources of the default agent.
6. Open **DILI Agent**.
7. Enter patient context, medication exposure, labs, symptoms, and timing.
8. Run the assessment.
9. Review the generated report.
10. Correct or enrich the input if needed.
11. Re-run if needed.
12. Copy the final reviewed output.
13. Open **Clinical Sessions** to confirm the session was saved.
14. Open the selected session's **Timeline** tab, or use **Knowledge**, for supporting review when needed.

## Good Input Checklist
- patient age or relevant demographic context
- suspected drug or exposure
- exposure start date or approximate timing
- symptom onset date or approximate timing
- ALT, AST, ALP, bilirubin, and INR if available
- relevant baseline labs if available
- relevant comorbidities
- alternative causes if known
- dechallenge or rechallenge information if available
- current clinical question

## Output Review Checklist
- verify all dates
- verify lab values
- verify units and reference ranges
- verify medication names
- verify that alternative causes were considered
- verify that the model did not invent facts
- verify that the conclusion follows from the entered evidence
- add human clinical interpretation before formal use

## What Not To Do
- Do not treat generated output as a final diagnosis.
- Do not enter real patient data into cloud workflows without approval.
- Do not share provider access keys.
- Do not manually edit the local database while the app is running.
- Do not ignore backend or provider errors.
- Do not assume saved sessions exist unless the assessment completed successfully.
- Do not copy model output into clinical documentation without human review.

## Where To Go Next
- Installation and developer setup: `README.md`
- Architecture, runtime, coding, and UI reference: `assets/docs/project_index.md`
