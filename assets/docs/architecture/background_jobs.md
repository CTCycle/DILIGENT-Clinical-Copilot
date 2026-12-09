# Background Jobs
Last updated: 2026-12-09

## Scope
DILIGENT uses a centralized thread-based job manager for long-running operations.

## Core Components
- Manager: `app/server/services/runtime/jobs.py`
- Shared in-process access point: `get_job_manager()`
- API models: `app/server/domain/jobs.py`
- Runtime state: `app/server/services/runtime/state.py`

## Job State Contract
Each job tracks:
- `job_id`
- `job_type`
- `status`: `pending`, `running`, `completed`, `failed`, `cancelled`
- `progress`
- `result`
- `error`
- `created_at`
- `completed_at`
- `version`
- `stop_requested`

`stop_requested` is a control signal, not a terminal status. A running job
continues to report `running` while its worker is unwinding, which keeps its
concurrency scope occupied and makes the API truthful about worker lifetime.
Clients therefore keep a cancelled run busy ("Stopping…") and keep polling until
the job is terminal; the revision page offers **Start revision** again only then,
because a start while the stopping worker still owns `revision:{root_session_id}`
is rejected with 409.

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: worker admitted
    pending --> cancelled: cancel before start
    running --> running: stop_requested = true
    running --> completed: worker returns successfully
    running --> failed: worker raises
    running --> cancelled: worker exits after stop request
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

## Execution Behavior
- Jobs run in daemon threads.
- Job execution state is process-local. Update job ids are not durable across backend restarts. Clinical analyses are durable as persisted session lifecycle rows (see below); their job ids are internal.
- Revision runs are persisted separately from the in-memory job state; startup reconciliation marks stale `running` revision runs as failed/recoverable when no in-process worker can own them.
- `start_job` can auto-inject `job_id` into runners.
- `update_result` merges interim patches with final payload.
- Unhandled runner exceptions mark the job `failed` unless cancellation was requested.
- Detailed exception traces remain in server logs only.

## Active Job Types
- `clinical` (one job per admitted session, scope `clinical:{session_id}`)
  - Preflight: `POST /api/clinical/validate-input`
  - Launch: `POST /api/clinical/sessions/{session_id}/launch`
  - Poll or cancel: `GET .../status`, `POST .../cancel`
- `ollama_pull`
  - Start: `POST /api/models/pull/jobs`
  - Poll or cancel: `GET|DELETE /api/models/jobs/{job_id}`
- `rxnav_update` (RxNorm Prescribable Content and curated aliases)
  - Start: `POST /api/inspection/rxnav/jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/rxnav/jobs/{job_id}`
- `livertox_update`
  - Start: `POST /api/inspection/livertox/jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/livertox/jobs/{job_id}`
- `terminology_update` (DrugCentral, ChEMBL, Swissmedic, curated aliases)
  - Start: `POST /api/inspection/terminology/jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/terminology/jobs/{job_id}`
- `dilirank_update`
  - Start: `POST /api/inspection/dilirank/jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/dilirank/jobs/{job_id}`
- `structured_sources_update`
  - Start: `POST /api/inspection/structured-sources/jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/structured-sources/jobs/{job_id}`
- `rag_update`
  - Start: `POST /api/inspection/rag/jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/rag/jobs/{job_id}`
- `session_timeline`
  - Start: `POST /api/inspection/sessions/{session_id}/timeline-jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/sessions/{session_id}/timeline-jobs/{job_id}`
- `session_revision`
  - Start: `POST /api/inspection/sessions/{session_id}/revision/jobs`
  - Poll or cancel: `GET|DELETE /api/inspection/sessions/revision/jobs/{job_id}`

## Polling Contract
1. Start endpoints return `JobStartResponse` with `job_id`, `status`, and `poll_interval`.
2. Status endpoints return `JobStatusResponse`.
3. Cancel endpoints return `JobCancelResponse`.

Additional rules:
- Clinical status responses are explicitly non-cacheable through `Cache-Control: no-store`.
- Clients should treat `version` as monotonic and ignore out-of-order older snapshots.
- Clinical progress snapshots expose canonical granular stage keys such as `drugs.extracting`, `retrieval.evidence`, `report.generating`, `session.saving`, and terminal `completed`; generic internal wrapper stages are not persisted as the user-facing stage.
- Inspection update jobs may include `phase`, `step_index`, `step_count`, `progress_message`, and `summary`.
- Inspection update runners use cooperative cancellation and progress callbacks consistently across `rxnav`, `livertox`, `terminology`, `dilirank`, and `rag` through the same `DataInspectionService` and `DataInspectionUpdateJobRunner` path.
- The combined structured-source job owns the dependency order `RxNav -> LiverTox -> Terminology -> DILIrank`; DILIrank linking starts only after the preceding identity/catalog phases complete. RAG remains an independent job and is not part of this sequence.
- Full RxNav, LiverTox and terminology refreshes prepare source snapshots before replacing source-owned canonical rows. Each terminology source commits in its own transaction, records a `terminology_import_runs` report, and is skipped when its upstream version is unchanged unless `force_full` is set. A failing terminology source does not block the others in the same job. Cancellation or failure before the final transaction leaves the previous usable snapshot intact. The LiverTox job rebuilds `drug_livertox_links` after its snapshot commits; see [drug_terminology.md](drug_terminology.md).
- Clients distinguish a transient polling failure from a lost in-memory job: only a confirmed `404` on `GET /api/jobs/{job_id}`, or a changed backend `instance_id`, marks a job interrupted. Any other failure is retried indefinitely.
- DILIrank refreshes validate a downloaded candidate workbook before promoting it to the stable cache. Validation failure or cancellation before promotion removes the candidate and preserves the last-known-good cached workbook and metadata.
- Session revision jobs start the bounded revision agent. It creates a draft
  version and run, persists context and a plan, executes allow-listed tool
  iterations, validates the draft report, runs QA, and persists step, trace,
  and artifact data before finalizing or retaining the draft.
- Missing in-memory revision job status returns a recoverable failed status instead of a bare not-found response so the frontend can reload the persisted revision run and offer retry when the draft shell is still valid.
- Clinical and session revision jobs must persist their successful result payloads before returning completion. Persistence failures move the job to failed state with sanitized error metadata.

Frontend tracking is owned by one root service, `JobMonitorService`
(`app/client/src/app/core/services/job-monitor.service.ts`); see
[Client Job Store](#client-job-store). No page or component polls a job of its
own. The DILI report page polls its session's `/status` (the persisted session
row is authoritative for clinical analyses); the URL `/report/:sessionId` is
the reattach mechanism for that page.

## Global Jobs Monitor
`GET /api/jobs` (`api/jobs.py`) returns the backend `instance_id`, every active job (queued clinical analyses appear as `pending`) and the 20 most recent terminal jobs as `JobSummary` rows. A row carries wall-clock `started_at`/`finished_at`, `phase` and `message` taken from the job `result`, `cancellable`, `stop_requested`, `version`, a `resource_key` naming what the job works on, a public `result` (never patient text), and the owning `session_id` for clinical, timeline and revision jobs. `GET /api/jobs/{job_id}` returns one row or `404`. `progress` is `null` until a worker reports a positive value, so clients render an indeterminate bar rather than a fabricated percentage. There is no retry action: a retry is a fresh start request from the owning page.

Resource keys: `clinical:{session_id}`, `catalog:{source}`, `catalog:structured_sources`, `session_timeline:{session_id}`, `revision:{root_session_id}`, `ollama_pull:{model}`. `start_job` checks the key and registers the job atomically, so two starts cannot both run; a refused start raises `JobScopeBusyError` (HTTP 409) and the client attaches to the running job by `resource_key`.

## Client Job Store
`JobMonitorService` is the only holder of job state in the browser and is started from `App`.

- One request covers every job: `GET /api/jobs` every 1 s while jobs are active or the panel is open, every 10 s when idle, backing off to 30 s after failures, and immediately again on `online`, `visibilitychange` and route changes. Concurrent jobs are therefore independent and add no requests.
- Pages read it with `find(types, {jobId | sessionId | resourceKey})`, register a started job with `track(startResponse, {sessionId, resourceKey})` and subscribe to `settled$` (one emission per job that was seen active and reached `completed`, `failed`, `cancelled` or `interrupted`) with `takeUntilDestroyed`. `await refresh()` resolves after the next read. A mounted page shows the running state from `find`, so returning to it needs no restore step.
- `App` subscribes once to `settled$` to raise the outcome notification from any page and refresh the Ollama catalog after a pull.
- A tracked job that vanishes (backend restart, `404`, changed `instance_id`) becomes `interrupted`; job history itself is not persisted. `sessionStorage` holds only the instance id and the active jobs' ids, types and resource keys, so a refresh followed by a restart is still reported. No patient text is written to browser storage.
- Knowledge updates, model pulls, revision, timelines and the timetable page all derive their state from this store; cancelling is an explicit action (`cancel(job)`), never a side effect of leaving a page.

## Shutdown
On application shutdown the lifespan stops new jobs, requests cooperative stops, and joins workers for up to 5 s off the event loop. Workers that outlive the join are abandoned with the process; any `running` revision runs are then marked `failed` with a shutdown-specific message (never `completed`), the embedding runtime is closed, and the database engine is disposed. Job state itself is in memory.

## Cancellation Rules
- Pending jobs can be marked `cancelled` immediately.
- Running jobs receive `stop_requested=True` and remain `running` until the worker reaches a terminal transition.
- `is_job_running()` and scope admission continue to count a stop-requested
  worker until its thread has exited; a conflicting job cannot start during
  that shutdown window.
- Runner code must check `get_job_manager().should_stop(job_id)` or an injected `JobManager` at safe checkpoints.

If a runner does not check stop requests, cancellation is delayed.

RAG updates check for stop requests before updater construction, before preparation, and between embedding batches. Embedding-backend validation (which may download the model) and vector initialization are not interruptible, so a stop requested during them takes effect afterward, and the temporary build collection is then dropped. A cancelled job always reports `Update cancelled.` regardless of its last progress message.

`JobManager.try_commit(job_id)` is the point of no return before a job's single final durable write: it refuses (the job is cancelled instead) when a stop was requested, and otherwise blocks later cancellation, so a job is never reported `cancelled` after it saved. Clinical, timeline, revision and RAG jobs call it; catalog updates deliberately do not.

## Clinical Session Lifecycle

DILI analyses are persisted sessions. `clinical_sessions.session_status` is the
single authoritative lifecycle; `JobManager` only executes admitted sessions.

```mermaid
stateDiagram-v2
    [*] --> draft: create
    draft --> draft: edit input
    draft --> queued: launch (validated)
    queued --> running: scheduler claim
    queued --> cancelled: cancel
    running --> completed: report persisted
    running --> failed: error, soft-fail gate, or interrupted
    running --> cancelled: worker exits after stop request
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

- Every transition is a guarded conditional `UPDATE` (`transition_session`,
  `launch_draft`, `claim_next_queued`, `complete_clinical_session`), so a
  repeated launch or a racing dispatcher cannot start a session twice.
  Terminal states never transition again.
- **Queue and admission.** Queued rows, ordered by `queued_at`, are the queue.
  `ClinicalSessionScheduler` (`services/session/scheduler.py`) claims the
  oldest queued row while fewer than `jobs.max_concurrent_clinical_jobs`
  sessions are `running`, then starts its `clinical` job. `dispatch()` runs
  after a launch, after every worker exit, after a General settings save, at
  startup, and after a database switch. Lowering the limit never stops running
  work; it only gates new starts.
- **Launch.** Launch-time checks are unchanged (overrides, provider key,
  catalogs, sections, RAG readiness). The validated request and the frozen
  runtime snapshot are stored in `run_request_json`, so settings edits made
  while a session waits do not alter it. The worker re-runs the deterministic
  input preparation before the pipeline.
- **Isolation.** Each run builds its own `ClinicalSessionService`. Extractors
  hold event-loop-bound LLM clients and per-run diagnostics; sharing them
  between concurrent runs would close or corrupt another run's clients. The
  final save updates the session's own row (`complete_clinical_session`).
- **Progress.** Each stage change is written to the row (`progress_stage`,
  `progress_percent`, `progress_message`); finer progress stays in memory and
  is merged into `/status` while the worker is alive.
- **Cancellation** is cooperative. A queued session is cancelled immediately.
  A running one keeps `running` with `stop_requested` until the worker reaches
  a checkpoint; an in-flight provider call is not aborted. Its capacity slot
  stays occupied until then. A job cancelled after the claim but before its
  worker enters the runner calls the job's `on_cancelled_before_start`
  callback, which persists the session through the guarded transition and
  dispatches the next queued session, so no `running` row is left unowned.
- **Failure.** Failed runs persist the sanitized `error` (`clinical_job_failed`
  or `validation_failed`) and the existing failure payload. The session keeps
  its clinician-entered input; intermediate extraction artifacts are not
  persisted mid-run.
- **Shutdown and recovery.** A stop caused by shutdown is not a user
  cancellation: the worker persists `failed` with error code `interrupted`.
  Workers that outlive the shutdown join are failed the same way, and startup
  reconciles any remaining `running` row without a live worker. Queued sessions
  never started, so they stay queued and are admitted after startup.
- A database switch is refused while sessions are queued or running.
- Completed results include database-backed evidence-lock artifacts and gate fields such as `manual_review_required`, `blocking_issues`, `pipeline_artifacts`, and `run_bundle_index`.
- DILI sessions perform deterministic section validation before clinical extraction and may parallelize parser-model extraction only when parser batch preflight marks concurrency as safe; otherwise the workflow falls back to sequential execution.
- DILI LiverTox/evidence preparation has a hard bounded timeout. Timeout records a sanitized timeout warning and continues without prepared evidence; it must not be reported as an unavailable or empty knowledge base. RAG-off progress explicitly states that vector retrieval is disabled.
- Revision concurrency is scoped per root clinical session; a second revision for the same root session conflicts. The job manager does not enforce scope keys, so the inspection service makes the running-job check and the start atomic for revision and timeline jobs: simultaneous starts admit one job and return `409` for the rest.
- Timeline jobs for different sessions may run concurrently with different agents' models, so each job binds its own LLM client to the shared extractor settings and closes it when extraction ends.
- Structured catalog update concurrency uses one shared catalog scope, so individual RxNav, LiverTox, terminology, DILIrank, and combined jobs cannot overlap while shared identity data are changing.

## New Job Checklist
1. Add a runner function returning `dict[str, Any]`.
2. Check `should_stop(job_id)` during long steps.
3. Publish interim progress or result updates.
4. Expose start, poll, and cancel routes.
5. Start through `start_job` with a `resource_key` so duplicate starts are refused atomically.
6. Call `try_commit(job_id)` before the final durable write.
7. Add the type to the client's job-type table (`core/utils/job-types.ts`) and read it through `JobMonitorService`; do not add a page-level poll.

## Revision Agent Runtime

`RevisionAgentRunner` is an implemented bounded workflow rather than an
issue-scan-only placeholder. It persists context and a plan, selects allow-listed tools from
`RevisionToolRegistry`, records observations and tool traces, drafts a revised
report, applies deterministic patch validation, runs QA, and persists revision
artifacts. Planner, editor, and QA attempts record latency and retry metadata.
An unchanged or QA-blocked draft receives at most one evidence-focused repair
attempt against the original canonical report. A non-dry run can create an
`agentic_revision` session only after a validated patch and blocker-free QA;
dry runs, no-op drafts, and QA-blocked runs retain an auditable draft and do not
replace the source session. The configured provider and model remain fixed for
the run, with the revision transport retry budget capped at two transient retries.
