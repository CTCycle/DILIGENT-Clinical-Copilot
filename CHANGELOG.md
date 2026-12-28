# Changelog

Release notes for DILIGENT Clinical Copilot. Earlier releases (v3.5.1 and before) are described on the [GitHub Releases](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases) page.

## 3.9.0 (2026-12-28)

Compared with v3.8.1 (2026-12-15). Minor release: the interface is available in English and Italian. There are no database migrations, and v3.8.1, v3.8.0, v3.7.1, v3.7.0 and v3.6.0 installations upgrade in place.

### Highlights

- **English and Italian interface.** The EN/IT button in the header switches every page at once, without a reload, and unsaved input is kept. The first launch follows the system language, falling back to English; the choice is remembered on this computer. It changes the interface only: reports, clinical text and some detailed backend messages keep their original language.

### Fixes

- **Clinical Sessions:** a listed session keeps updating after it leaves the 90-day window.
- **Clinical Sessions:** the agent selectors and the instruction field in the Revision and Timeline tabs follow the light and dark themes, and a local timeline no longer reads "Local · Local".
- **Knowledge:** the RAG update button stays visible when the documents folder has a long path.

### Maintenance

- Dependency security updates: `pypdf` 7.4.2 (CVE-2026-150312) in the backend, `zbus` 5.19.1 (RUSTSEC-2026-0724) in the desktop lock file, and `vite`, `domutils`, `parse5` and `hono` in the client development toolchain.
- Refreshed the README screenshots.

### Upgrade notes

- Install over v3.8.1, v3.8.0, v3.7.1, v3.7.0 or v3.6.0; data is kept. Earlier releases must first be upgraded to v3.6.0.
- Both MSI and portable builds remain unsigned.

## 3.8.1 (2026-12-15)

Compared with v3.8.0 (2026-12-11). Patch release: desktop startup fixes, correct local times, and removal of code nothing used. There are no database migrations, and v3.8.0, v3.7.1, v3.7.0 and v3.6.0 installations upgrade in place.

### Fixes

- **Desktop:** the packaged backend now starts when `%LOCALAPPDATA%` is a long path, and its worker processes start, which parallel LiverTox parsing needs. The extracted runtime folder name is shortened to keep the executable path under the Windows path limit.
- **Times:** session, report and other stored UTC timestamps are returned with a time zone and shown in your local time instead of as UTC.
- **Appearance:** the dark-theme empty state of the access-key list and the timeline error, RAG folder and input styles use the defined theme tokens.
- **Launcher:** the release cleanup removes the extracted desktop runtime under `rt` and takes its choices as parameters.

### API

- The per-source job status and cancel routes of the knowledge-update, terminology and model-download APIs are removed; `GET /api/jobs/{job_id}` and `DELETE /api/jobs/{job_id}` cover them. The bundled client is the only consumer.

### Maintenance

- Removed unused code across backend, client and launcher (an unused revision consultation pipeline, input extractor, uncalled helpers, dead styles and settings) and refreshed the matching tests and documentation.

### Upgrade notes

- Install over v3.8.0, v3.7.1, v3.7.0 or v3.6.0; data is kept. Earlier releases must first be upgraded to v3.6.0.
- Both MSI and portable builds remain unsigned.

## 3.8.0 (2026-12-11)

Compared with v3.7.1 (2026-12-01). Minor release: background work is tracked application-wide and survives navigation, refreshes and connection loss. There are no database migrations, and v3.7.1, v3.7.0 and v3.6.0 installations upgrade in place.

### Highlights

- **Background jobs follow you across the app.** A single job store now tracks model downloads, knowledge updates, report revisions, timelines and timetable generation. Leaving and returning to a page, refreshing, a short connection loss or a backend restart no longer loses or misreports a job; a job that vanished with a restart is shown as interrupted. Outcomes are announced once, whichever page is open.
- **Queued analyses appear in Background jobs** while they wait for a free slot, and can be cancelled from there.
- **Unsaved edits are protected.** Leaving a clinical session or switching to another one with unsaved report or metadata edits asks first, and closing or refreshing the app asks first while the case form, a clinical session or the Database settings form holds unsaved input.
- **Launcher:** `start_on_windows.bat -RebuildFrontend` forces a frontend rebuild, and frontend dependencies are reinstalled whenever `package-lock.json` or the pinned Node version changes. Cache cleanup and uninstall planning are about twice as fast.

### Fixes

- A job is never reported as cancelled after it has saved its result; cancel requests at that point return a conflict.
- Failed or truncated model downloads are reported as failures, and a refused duplicate start attaches to the download or knowledge update already running.
- Knowledge updates: an older "Update all" run no longer overrides a newer single-source run, a cancelled run is no longer labelled Completed, and alias decisions or deletes run one at a time.
- Settings and agents: saves made while leaving a page report failures instead of redirecting, an unedited RAG index draft is never written over stored settings, and stale connection-test results are cleared.
- Late responses no longer overwrite newer state in inspection resources, the access-key dialog or the catalog busy indicator.
- Sessions with a running timeline or revision cannot be deleted; finished jobs are cleared when switching databases.

### API

- `GET /api/inspection/jobs` is removed; `GET /api/jobs` lists every job, including queued analyses, and `GET /api/jobs/{job_id}` reads one. The bundled client is the only consumer of these routes.

### Maintenance

- Dependency updates for advisories: `filelock` 4.5.0 (Python), `serde_json` 1.0.157 (desktop shell) and a `tar` 8.1.7 override for the Angular CLI (development only).
- README screenshots retaken (ten views, including preflight, Agents and the agent editor); runtime, API and testing documentation updated.
- Leaner automated test suites with the same coverage; the release upgrade test now starts from the published v3.7.1 installer.

### Upgrade notes

- Install over v3.7.1, v3.7.0 or v3.6.0; data is kept. Earlier releases must first be upgraded to v3.6.0.
- Both MSI and portable builds remain unsigned.

## 3.7.1 (2026-12-01)

Compared with v3.7.0 (2026-11-30). Patch release: fixes, performance and dependency updates only. There are no database migrations, and v3.7.0 and v3.6.0 installations upgrade in place.

### Fixes

- The Agents list no longer fails when one stored agent configuration is invalid; that agent is skipped and logged.
- Deleting an agent while a session or revision is starting returns a clear conflict and leaves no empty revision draft behind.
- Retrying a report revision reruns the original agent revision with the original selected text instead of switching to the default agent.
- Setting the default agent is serialized, so concurrent changes on PostgreSQL cannot leave two defaults.
- The DILI, revision, and timeline agent pickers say when the chosen agent was deleted or disabled, and which agent is used instead.
- A missing local Ollama model is reported as "model not found" in the timeline fallback note, with an actionable hint.
- The drug terminology search index is rebuilt after switching to another database.

### Performance

- Session lists, details, and timelines no longer load the patient image unless it is shown or edited.
- Cloud provider SDKs and the embedding runtime (ONNX Runtime, tokenizers) load on first use, lowering the backend's idle memory by about 65 MB on Windows.
- The agent list counts references with one query.

### Maintenance

- Development dependency updates for npm advisories (`cross-spawn`, `hono`, `glob`, Vitest 4.1.12). None of them ship in the application bundle.
- Refreshed README screenshots for Settings → Providers & Models and RAG settings.
- The release upgrade test now starts from the published v3.7.0 installer.

### Upgrade notes

- Install over v3.7.0 or v3.6.0; data is kept. Earlier releases must first be upgraded to v3.6.0.
- Both MSI and portable builds remain unsigned.

## 3.7.0 (2026-11-30)

Compared with v3.6.0 (2026-11-03). Minor release: the stack, packaging, and data locations are unchanged, and v3.6.0 data is upgraded automatically. The planned 3.6.1 patch was never published; its changes are included here.

### Highlights

- **Agents workspace.** Models, per-model reasoning levels, instructions, report template, and retrieval policy now live in reusable, versioned agents instead of Settings. One agent bundles three independently enabled capabilities (DILI Assessment, DILI Revision, Timeline) and has an active, locked, or archived lifecycle. The DILI Agent wizard, report revision, and Patient Timeline regeneration each let you pick the agent; every run freezes the exact agent revision, instructions, and report template in its snapshot.
- **Simpler revision and timeline configuration.** The revision pipeline (stages, task and tool-iteration limits, tools) is fixed by the application; a revision agent takes one model and optional custom instructions. A timeline agent takes one model. Batch/concurrency, LLM timeout, and the Ollama seed remain global settings.
- **Settings → Providers & Models** keeps provider access keys, model catalogs, and the shared RAG index settings. Catalogs are contacted only when you load or refresh them, and the last result is cached.
- **More robust desktop runtime.** Startup recovers from an interrupted runtime extraction, every launch verifies the extracted runtime against the manifest embedded in the executable, and the MSI blocks downgrades. Packages now include the project license and frontend dependency notices.

### Improvements

- Report integrity: the report header reads evidence sources and agent from the executed run (editable metadata can no longer change provenance); a neutral **Reported Therapy** heading; ISO start/stop dates are read from each drug's own line; empty model output is replaced by fallback text with a `model_output_incomplete` warning and a human-review flag; combination products keep one parent identity; Markdown tables render; plain-text **Copy report** keeps hyphens and ISO dates.
- Patient Timeline fallback keeps distinct explicit dates as separate events and is labelled as a fallback in the jobs list.
- Revision cancellation shows *Stopping* until the worker has released its slot.
- Responsive layout for compact viewports, lazy-loaded pages, and a persisted light/dark theme choice.
- Clear All asks for confirmation before discarding unsaved input; cancelled RAG and update jobs report their state consistently.
- Smaller embedding batches for steadier RAG indexing.
- Launchers: `start_on_windows.bat` starts the application; setup, maintenance, and release builds moved to `setup_and_maintenance.ps1`.

### Fixes and security

- Concurrent timeline jobs each use their own model client, and simultaneous revision or timeline starts return 409 instead of a database-lock error.
- Agent pickers and timeline regeneration stay on the selected agent; missing provider catalogs load in the agent editor without substituting models.
- Validation errors and logs are redacted, and invalid visit dates are rejected.
- Desktop dependencies updated for RUSTSEC-2026-0486 (`rustix`), RUSTSEC-2026-0592 (`url`), and RUSTSEC-2026-0548 (`zip`).

### Removed

- Settings → Models (replaced by Agents) and its per-session model overrides.
- Compatibility code for databases older than v3.6.0, pre-agent session payloads, per-request revision limits, and the automatic switch to another installed Ollama model when the configured one is missing.

### Upgrade notes

- **Upgrade from v3.6.0 only.** Databases from earlier releases are refused; open them with v3.6.0 first. Back up `%LOCALAPPDATA%\DILIGENT\data` (or `data/` in source mode) before upgrading; migrations are forward-only and the MSI refuses downgrades.
- Your v3.6.0 model settings become the **Default agent** on first start. Review it in **Agents**.
- Let queued analyses finish, or cancel them, before upgrading. Runs still queued from v3.6.0 have no agent and fail on resume with "No agent runtime is active"; relaunch them from the session.
- Execution settings moved from `/api/model-config` to `/api/agents`. This affects only API clients other than the bundled interface.
- Both MSI and portable builds remain unsigned.

## 3.6.0 (2026-11-03)

Compared with v3.5.1 (2026-10-22). Minor release: the stack, packaging, and data locations are unchanged, and existing data is upgraded automatically.

### Highlights

- **Session lifecycle.** The DILI Agent now creates a session for every run. Sessions move through draft, queued, running, completed, failed, and cancelled; queued or running analyses can be cancelled, and runs interrupted by a restart are marked as such. The report page follows progress, keeps working through brief connection loss, and reconnects automatically.
- **Database-backed drug terminology.** Drug names resolve against a locally imported terminology (RxNorm Prescribable, DrugCentral, ChEMBL, Swissmedic, curated aliases) with explicit LiverTox links, a strict spelling-correction gate, and a bounded RxNav fallback. Ambiguous matches can be confirmed by a reviewer in Knowledge → Terminology.
- **FDA DILIrank 2.0** is available as a structured drug-level hepatotoxicity source; unlinked or ambiguous rows stay inspectable but never become patient-level causality evidence.
- **Per-session evidence sources and model overrides** can be chosen in the pre-run setup dialog.
- **Redesigned report, sessions, and timeline views.** A full-width report page with sticky actions; Clinical Sessions with multi-select status and date filters, server-side search, and a 90-day recent view with "Search older"; a Patient Timeline rail with collapsible panels and a horizontal timeline view, with dates and evidence grounded in the clinician-entered source.
- **Persisted attachments** on sessions (images, PDF, JSON; active content such as HTML is rejected).
- **Status bar and jobs monitor** showing backend, provider, model, local Ollama, and resource state; local Ollama can be started and stopped from the status bar.
- **Database and network settings.** Settings gains a Database page (SQLite or PostgreSQL, with test and controlled live switching) and runtime network configuration.

### Improvements

- Clinical logic: competing-cause, dechallenge, and date handling in DILI adjudication; hepatic injury pattern calculation shared with the evidence bundle; dated same-episode Hy's Law pairing with baseline awareness; laboratory normalization and RUCAM extraction; narrative claim checks limited to patient-level statements; merge of duplicate laboratory observations.
- Resumable clinical input drafts and a compact DILI workspace with a setup dialog.
- Revision workflow with lineage, evidence-safety audit, and QA artifacts.
- Launcher: timing reports, supervised backend console, hardened shutdown, and maintenance cleanup.
- Design-token cleanup, improved contrast, compact controls, and settings autosave feedback.
- NCBI contact email for LiverTox updates is now optional.

### Fixes and security

- Pre-release audit remediation: atomic session deletion that refuses parents with revisions, `expected_version` on manual report edits (stale saves return 409 and keep the draft), cancelled-before-start sessions finalized and the next queue entry dispatched, attachment downloads with `no-store` and restrictive CSP headers.
- Manual edits keep saved session metadata.
- Patched dependency advisories (pypdf, certifi).
- Unified single-page-app startup and shutdown.

### Upgrade notes

- Database migrations run automatically on first start and are forward-only. Back up `%LOCALAPPDATA%\DILIGENT\data` (or `data/` in source mode) before upgrading; a database upgraded to 3.6.0 cannot be used with an earlier release.
- Database access is configured only through Settings → Database (`<data-root>/database_config.json`); `.env` and process environment variables no longer select the database.
- The legacy draft routes and the draft `use_rag` flag were removed; drafts are now sessions. This affects only API clients other than the bundled interface.
- Both MSI and portable builds remain unsigned. The MSI upgrades an existing installation in place; the portable build is independent of any installation.
