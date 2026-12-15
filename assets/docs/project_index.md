# Project Overview
Last updated: 2026-12-15

## Purpose
This file is the root index for `assets/docs`. Read it first, then open the smallest topic file that matches the task.

## Current Codebase Snapshot

This documentation describes the checked-out source tree, not a release claim.
The exact source commit is intentionally read from git (`git rev-parse
develop`) rather than duplicated here, so this index does not become a stale
branch-status record.

- Backend, frontend, and desktop source manifests report synchronized version `3.8.1`.
- Release versions use strict `major.minor.patch` SemVer and must remain synchronized across the frontend, backend, and desktop manifests; the backend exposes the frontend package version unless `DILIGENT_RELEASE_VERSION` is explicitly set for packaging.
- The latest published desktop release is `v3.8.1` (2026-12-15). Release identities, artifact digests, hosted gates, native acceptance, waivers, and historical release notes are consolidated in the [desktop release record](runtime/desktop_release.md).
- Execution settings (models per role, each with its own reasoning level, instructions, retrieval policy; configuration schema 4) live in reusable, versioned **agents** (`agent_definitions`/`agent_revisions`, managed through `/api/agents` and the Agents workspace). One agent bundles three independently enabled capabilities (DILI Assessment, DILI Report Review, Timeline) with its own lifecycle (active, locked, archived). Every clinical session, revision job and timeline runs one capability of an immutable agent revision that is frozen into its run snapshot; only active, non-archived agents with the capability enabled can be selected. v3.6.0 singleton model settings are converted into the default agent by migration `202611200001`; a database without agents gets a default agent at initialization (`repositories/agent_seed.py`). Databases older than v3.6.0 are not upgraded. The revision pipeline (stages, 8-task / 24-tool-iteration limits, tools) is fixed by the application; the revision capability takes one optional `custom_instructions` field and one model. Batch/concurrency, LLM timeout and Ollama seed settings remain global Settings.
- Model configuration (`/api/model-config`) now carries only the shared provider catalogs and the shared RAG index settings; its reads are cache-only and non-cacheable. Provider contact is limited to explicit catalog load/refresh operations, and catalog attempts persist in `provider_model_catalog_cache`.
- Runtime-managed application settings are persisted in the active database's
  `application_configuration` singleton. The selected backend and its
  connection settings live independently in `<data-root>/database_config.json`;
  `.env` and process environment variables do not configure database access.
- The Settings area includes a Database section for SQLite and PostgreSQL
  (`psycopg`) connection setup, testing, and controlled live switching. A
  switch drains API work, blocks while background jobs are active, reloads
  database-backed settings, and restores the prior backend on activation failure.
- The revision workflow is a bounded, persisted agentic workflow with context, planning, allow-listed tool traces, deterministic patch validation, QA, artifacts, and optional `agentic_revision` session finalization.
- Running job cancellation is cooperative: pending jobs can become terminal immediately, while a running stop-requested worker remains active and occupies its concurrency scope until it exits.
- The standard CI workflow runs the existing Angular/Vitest suite with `npm run test -- --no-watch` in addition to the frontend build.
- The mandatory regression matrix uses the shared deterministic Windows browser harness (`run_browser_e2e.ps1 -Suite Full`), including seeded session/timeline prerequisites, a fake Ollama protocol fixture, and the synthetic access-key lifecycle; the real OpenCode Go path is a separate `LiveProvider` integration lane.
- Deterministic hepatic injury-pattern calculation is shared by the clinical workflow and DILI evidence; nonqualifying laboratory pairs remain indeterminate rather than being promoted to a qualifying anchor.
- Combined structured-source updates are backend-owned and ordered RxNav -> LiverTox -> Terminology -> DILIrank; RAG has a separate job and control. Each source's records are reconciled only after a complete successful snapshot is prepared.
- Drug identity is resolved against a locally imported terminology (RxNorm Prescribable, DrugCentral, ChEMBL, Swissmedic, curated aliases) with explicit LiverTox links, a strict spelling-correction gate, and a bounded RxNav fallback; see [`architecture/drug_terminology.md`](architecture/drug_terminology.md).
- Desktop release uses manual `prepare`/`publish` workflow modes. Preparation validates synchronized `main`/`develop`, backend/frontend, browser/provider E2E, security, explicit signing status, and Windows lifecycle gates; publication promotes the exact candidate after protected-environment operator review. Any unavailable host checks are recorded as waivers, not passes. These are release prerequisites, not product validation gates.
- Angular page and component state uses signals/computed state in current Agents, provider-resource, access-key, clinical-session preview, and runtime-settings surfaces.
- The primary UI navigation has five workspaces: DILI Agent, Clinical Sessions, Agents, Knowledge, and Settings; Patient Timeline is opened from a selected session's Timeline tab. Settings contains General, Data Processing, Integrations, Providers & Models, Drug Matching, Advanced, and Database pages with persistent left navigation.
- FDA DILIrank 2.0 is a structured drug-level hepatotoxicity knowledge source. Its complete source snapshot is persisted separately, only canonical or trusted LiverTox/RxNorm identity links are eligible for clinical use, and unlinked or ambiguous source rows remain inspectable without becoming patient-level causality evidence.
- The canonical current operational status of these capabilities is maintained in [`project_status_ledger.md`](project_status_ledger.md). This index and the detailed validation documents describe the ontology and evidence that support that status; they do not replace the ledger.

## How To Navigate
1. Start with this file only.
2. Read [`project_status_ledger.md`](project_status_ledger.md) when the task concerns current capability, validation, blockers, or release readiness.
3. Choose the topic branch that matches the task.
4. Open the narrowest leaf document that answers the question.
5. Expand to sibling files only when the task clearly crosses topic boundaries.
6. Keep documentation updates aligned with implementation changes.

## Naming Rules
- All files and folders under `assets/docs` use lower-case names.
- Topic folders group related leaf documents by subject.
- Root-level files are reserved for entry-point documents only.

## Documentation Ontology
### Root
- `project_index.md`
  - Entry point and master index for the full documentation tree.
- `project_status_ledger.md`
  - Canonical current operational status catalog for stable project components, active issues, validation debt, and resolved findings.

### Architecture
- `architecture/system_overview.md`
  - Repository layout, maintained code structure, and entry points.
- `architecture/drug_terminology.md`
  - Drug terminology sources and licensing, schema, import pipeline, runtime resolver, clinical decision statuses, reviewer decisions, configuration, and troubleshooting.
- `architecture/dili_assessment_pipeline.md`
  - Production DILI extraction audit design, tool registry, strategy decisions, hepatic pattern resolution, match audit, and testing matrix.
- `architecture/api_surface.md`
  - Backend route catalog and stable HTTP boundaries.
- `architecture/backend_layers.md`
  - Layer responsibilities, request flow, and async or sync execution rules.
- `architecture/persistence.md`
  - Database, vectors, data files, and persisted artifact locations.
- `architecture/background_jobs.md`
  - Centralized job lifecycle, polling, cancellation, and active job types.

### Coding
- `coding/shared_rules.md`
  - Cross-language rules for scope, boundaries, imports, and cleanup.
- `coding/python.md`
  - Python runtime, typing, validation, async, and structure rules.
- `coding/typescript.md`
  - Angular TypeScript architecture, UI-state, and UX behavior rules.
- `coding/testing_and_quality.md`
  - Test expectations and cross-language quality gates.
- `coding/error_handling.md`
  - Failure-class, timeout, logging, cleanup, and safe-error rules.

### Runtime
- `runtime/modes.md`
  - Supported local runtime target and operating boundaries.
- `runtime/startup.md`
  - Launcher-first startup procedures for local development, Codex sessions, browser-driven UI work, and manual fallback commands only when the launcher path is unsuitable or already diagnosed as failing.
- `runtime/configuration.md`
  - Environment variables, ports, runtime settings, and catalog inputs.
- `runtime/settings_ui.md`
  - Centralized Settings routes, JSON-backed runtime-managed fields, source-of-truth precedence, persistence behavior, Models integration, and explicit `.env` exclusion.
- `runtime/generation_policy.md`
  - Immutable provider/model/task sampling policy and run provenance.
- `runtime/deployment.md`
  - Local deployment constraints and dependency notes.
- `runtime/desktop_release.md`
  - Windows Tauri packaging, artifacts, extraction, and release validation.
- `runtime/troubleshooting.md`
  - Startup failures, port conflicts, backend launch recovery steps, and Angular sandbox-build fallback guidance for `spawn EPERM`.
- `runtime/validation_ledger.md`
  - Cross-cutting validation boundaries and durable findings linked to the product concepts they support. It is not a run-by-run diary or a second status catalog.

### UI
- `ui/design_tokens.md`
  - Typography, spacing, sizing, and color tokens.
- `ui/components_and_patterns.md`
  - Controls, navigation, modal, and page composition rules.
- `ui/experience.md`
  - Core journeys, desktop viewport behavior, accessibility, and design principles.
- `ui/ui_standards.md`
  - Practical spacing, typography, color, component, and do/don't rules for frontend UI work.

### User
- `user/getting_started.md`
  - Purpose, audience, prerequisites, safety, layout, and startup basics.
- `user/model_setup.md`
  - Model provider selection and access-key workflows.
- `user/dili_assessment_workflow.md`
  - DILI Agent data entry, run flow, report review, and export guidance.
- `user/sessions_timeline_and_data.md`
  - Clinical Sessions, Patient Timeline, Knowledge, and maintenance usage.
- `user/troubleshooting.md`
  - User-facing troubleshooting for startup, health, providers, sessions, and data.
- `user/checklists.md`
  - End-to-end journey, input checklist, output checklist, and usage cautions.

## Reading Order
1. Read this root index.
2. Open the smallest leaf file that covers the current question.
3. Expand to adjacent files only when the task crosses topic boundaries.
4. Return here when switching branches.

## Context Rules
- Read documentation files only when required by the active task.
- Defer reading until the task proves the file is needed.
- Keep all affected documents updated whenever behavior, architecture, runtime, or UX changes.
- Treat `project_status_ledger.md` as the canonical current operational status. Before substantial implementation or validation work, inspect it; after a meaningful change or test, update the affected component or issue and its concept links.
- Put durable behavior, guarantees, and known limits in the existing architecture, runtime, coding, or user document for that concept. Use `runtime/validation_ledger.md` only for cross-cutting validation boundaries that do not belong to one leaf document.
- Durable validation knowledge belongs in the status ledger, validation ledger, and concept documents. Local run logs, screenshots, databases, caches, and scratch files are temporary; preserve their durable conclusions in those documents and remove the generated files when the run is complete.
- Always include a `Last updated: YYYY-MM-DD` line when modifying a document.
- Pre-select files to read by folder structure and task intent before opening them.

## Environment Rules
- Windows is the default operating environment for this repository.
- Support both PowerShell and CMD guidance where commands differ.
- Keep runtime guidance aligned with `setup_and_maintenance.ps1` and `app/tests/*.ps1` or `.bat`.
