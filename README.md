<p align="center">
  <img src="app/client/public/diligent-logo.png" alt="DILIGENT logo" width="150">
</p>

<h1 align="center">DILIGENT Clinical Copilot</h1>

<p align="center">A local, single-user workspace for structured review of possible drug-induced liver injury (DILI).</p>

<p align="center">
  <a href="https://github.com/CTCycle/DILIGENT-Clinical-Copilot/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/CTCycle/DILIGENT-Clinical-Copilot?style=flat-square"></a>
  <a href="https://github.com/CTCycle/DILIGENT-Clinical-Copilot/commits"><img alt="Last commit" src="https://img.shields.io/github/last-commit/CTCycle/DILIGENT-Clinical-Copilot?style=flat-square"></a>
  <a href="https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases"><img src="https://img.shields.io/github/v/release/CTCycle/DILIGENT-Clinical-Copilot?label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue" alt="GPL 3.0 or later"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14%2B-3776AB" alt="Python 3.14 or newer">
  <img src="https://img.shields.io/badge/Angular-21-DD0031" alt="Angular 21">
  <a href="https://www.microsoft.com/windows"><img alt="Platform: Windows" src="https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows&logoColor=white&style=flat-square"></a>
  <a href="https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/workflows/ci.yml"><img src="https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

<p align="center">
  <a href="#what-it-does">Overview</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#run-on-windows">Run on Windows</a> ·
  <a href="#typical-workflow">Workflow</a> ·
  <a href="#documentation">Documentation</a>
</p>

> **Clinical decision support only.** DILIGENT does not diagnose or replace clinical judgment. Review the source data and every generated statement. Before entering patient information, check your institution’s policy: text sent to a hosted model provider leaves the local machine.

## What it does

DILIGENT brings a structured DILI assessment workflow, saved clinical sessions, and local knowledge resources into one desktop application. It helps clinicians organize medication exposure and liver-test timelines, review a model-generated report, and keep the source material available for follow-up.

- **DILI Agent** – enter or paste the anamnesis, therapy, and dated laboratory results; choose the agent that runs the assessment; review preflight checks, then run the assessment. Unfinished input can be saved as a draft.
- **Clinical Sessions** – every analysis is a session with a visible lifecycle (queued, running, completed, failed, cancelled). Search and filter sessions, open the report, review metadata and attachments, and revise the report with version tracking.
- **Patient Timeline** – a date-grounded chronology of medication, clinical, and laboratory events with source evidence, available as a list or a horizontal timeline.
- **Knowledge** – local drug and liver-injury references (RxNav, LiverTox, FDA DILIrank 2.0), a drug terminology mapper (RxNorm, DrugCentral, ChEMBL, Swissmedic) with reviewer decisions, and optional RAG over your own documents.
- **Agents** – reusable, versioned agents that bundle the models, reasoning levels, instructions, and retrieval policy for the DILI assessment, report review, and timeline capabilities.
- **Settings** – provider access keys and model catalogs, shared RAG index settings, runtime and network options, drug matching, and a SQLite or PostgreSQL database.

The app runs as a single-user application on Windows, either as the packaged desktop app or from source in a browser. The interface is available in English and Italian, switched from the header. Navigation wraps and workspaces can stack vertically in compact windows.

## Screenshots

All screenshots show the running application at 1440 × 900 with fictional patients and synthetic cases; no real patient data is shown. The model catalog and drug knowledge are small test fixtures, not a full production import.

### Run an assessment

**DILI Agent** collects the anamnesis, therapy, and dated laboratory results for one patient. Before anything is sent to a model, **Run DILI analysis** opens a short setup dialog (Preflight → Agent → Review) that shows how the input was split into sections.

<p align="center">
  <img src="assets/figures/01-dili-agent.jpg" alt="DILI Agent with a fictional case entered and ready to run" width="900"><br>
  <em>DILI Agent with a fictional case ready to run.</em>
</p>

<p align="center">
  <img src="assets/figures/02-preflight.jpg" alt="Prepare analysis dialog showing passed preflight checks and the detected input sections" width="900"><br>
  <em>Preflight checks and the section split DILIGENT detected in the input.</em>
</p>

### Review sessions, reports, and timelines

Every analysis is saved as a clinical session that you can search, reopen, and revise. The report summarizes the hepatic injury pattern, per-drug evidence, missing data, and limitations; the patient timeline orders medication, clinical, and laboratory events by date with their source evidence.

<p align="center">
  <img src="assets/figures/03-clinical-sessions.jpg" alt="Clinical Sessions list with the saved report preview of a completed session" width="900"><br>
  <em>Clinical Sessions with the saved report preview.</em>
</p>

<p align="center">
  <img src="assets/figures/04-report.jpg" alt="Completed DILI report showing the adjudication summary" width="900"><br>
  <em>Completed DILI report with the adjudication summary.</em>
</p>

<p align="center">
  <img src="assets/figures/05-patient-timeline.jpg" alt="Patient Timeline in horizontal view with medication, clinical, and laboratory events" width="900"><br>
  <em>Patient Timeline in horizontal view.</em>
</p>

### Agents, models, and retrieval

An agent bundles the models, instructions, and retrieval policy for the DILI assessment, report review, and timeline capabilities. Settings → Providers & Models holds the provider access keys, model catalogs, and shared RAG index settings; provider availability depends on the configured endpoint and credentials.

<p align="center">
  <img src="assets/figures/06-agents.jpg" alt="Agents workspace listing a default agent and a custom agent" width="900"><br>
  <em>Agents workspace.</em>
</p>

<p align="center">
  <img src="assets/figures/07-agent-editor.jpg" alt="Agent editor on the DILI Assessment tab with custom instructions and model selection" width="900"><br>
  <em>Agent editor: instructions, models, reasoning level, and evidence sources per capability.</em>
</p>

<p align="center">
  <img src="assets/figures/09-model-settings.jpg" alt="Providers and Models settings with the local model catalog" width="900"><br>
  <em>Providers &amp; Models settings with the local model catalog.</em>
</p>

Shared RAG settings control chunking, embeddings, and the vector index; each agent's retrieval policy chooses its evidence sources. DILIrank is a drug-level hepatotoxicity reference, not a patient-specific causality result.

<p align="center">
  <img src="assets/figures/10-rag-settings.jpg" alt="RAG settings dialog showing the embedding settings" width="900"><br>
  <em>Shared RAG settings for chunking, embeddings, and the vector index.</em>
</p>

### Knowledge and drug terminology

Knowledge → Terminology resolves a drug name, brand, or abbreviation against the locally imported terminology. Ambiguous matches can be confirmed or rejected by a reviewer.

<p align="center">
  <img src="assets/figures/08-knowledge-terminology.jpg" alt="Knowledge terminology resolving a drug name to a verified concept" width="900"><br>
  <em>Knowledge terminology resolving a drug name to a verified concept.</em>
</p>

## Run on Windows

### Packaged release

Download one of the Windows x64 builds from [Releases](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases) and verify it against the published `.sha256` file:

| Download | Use it when |
| --- | --- |
| `DILIGENT-vX.Y.Z-windows-x64.msi` | You want a standard installation with an uninstall entry. Installing a newer MSI upgrades in place and keeps your data. |
| `DILIGENT-vX.Y.Z-windows-x64-portable.exe` | You want a single executable with no installation. It extracts its runtime under `%LOCALAPPDATA%\DILIGENT\rt` on first launch. |

Both builds are unsigned, so Windows SmartScreen may show an unknown-publisher prompt. Both use the Windows WebView2 runtime and keep settings and data in `%LOCALAPPDATA%\DILIGENT\data`; uninstalling the MSI or deleting the portable EXE does not remove that data. Upgrades are supported from v3.6.0 onward; data from an earlier release must first be opened with v3.6.0 (see the [Changelog](CHANGELOG.md)).

### Run from source

The repository includes a PowerShell launcher. From the repository root, run:

```powershell
.\start_on_windows.bat
```

The batch launcher prepares and starts the local app. Keep its window open while using DILIGENT. If the interface looks out of date after a source change, run `.\start_on_windows.bat -RebuildFrontend` to force a frontend rebuild. Run pwsh .\setup_and_maintenance.ps1 to open the setup and maintenance menu. By default, the source app is available at `http://127.0.0.1:7690`. See [Getting started](assets/docs/user/getting_started.md) for setup details and [runtime modes](assets/docs/runtime/modes.md) for development options.

## Typical workflow

1. In **Agents**, review the default agent or create one, and choose a model for each role. Add provider access keys in **Settings → Providers & Models** if you use a hosted provider.
2. In **DILI Agent**, enter the clinical context, dated laboratory results, and suspected medication exposures.
3. Resolve or acknowledge the preflight warnings, then run the assessment.
4. Follow progress from the session page; queued or running analyses can be cancelled.
5. Review the generated report against the source data; revise it as needed and continue follow-up from **Clinical Sessions** and its **Timeline**.

Reports are drafts for clinician review. A model’s output can be incomplete or incorrect.

## Data and configuration

DILIGENT stores application data locally by default. In source mode, the default data directory is `data`; set `DILIGENT_DATA_PATH` to use another location. Packaged builds store data under `%LOCALAPPDATA%\DILIGENT\data`. SQLite is the default database, and PostgreSQL can be configured in Settings. Database connection configuration is stored separately from application settings.

Local storage does not mean every operation stays local: a hosted model provider may receive the clinical text sent for an assessment. Review your organization’s policy before using real patient data. See [configuration](assets/docs/runtime/configuration.md) for data paths and settings.

## Technology

| Area | Implementation |
| --- | --- |
| Desktop shell | Tauri 2 |
| API and local server | Python 3.14+, FastAPI |
| Web interface | Angular 21, TypeScript |
| Database | SQLite by default; optional PostgreSQL |
| Knowledge retrieval | Optional RAG over configured sources |

## Documentation

- [Getting started](assets/docs/user/getting_started.md)
- [DILI assessment workflow](assets/docs/user/dili_assessment_workflow.md)
- [Clinical sessions, timeline, and data](assets/docs/user/sessions_timeline_and_data.md)
- [Runtime modes](assets/docs/runtime/modes.md)
- [Configuration](assets/docs/runtime/configuration.md)
- [Changelog](CHANGELOG.md)
- [Project documentation index](assets/docs/project_index.md)

## Contributing

Issues and pull requests are welcome. For a focused change, include the relevant reproduction steps or screenshots and describe which workflow you verified.

## License

DILIGENT is distributed under the [GNU General Public License v3.0 or later](LICENSE).

---

_Last updated: 2026-12-28_
