# API Surface
Last updated: 2026-12-11

`/api/agents` manages reusable versioned agents that bundle the DILI Assessment, DILI Report Review and Timeline capabilities (see
Agent Routes below). `/api/model-config` manages only the shared provider
catalogs and the shared RAG index settings; models, reasoning and per-agent
retrieval live on agents, and it does not expose sampling temperature. `GET`
returns the rich catalog and runtime-status view. `PUT` (`rag_settings` only;
agent-owned fields are rejected with 422) is a persistence-only response
containing the saved configuration and timestamp; catalog and embedding
refreshes remain explicit GET/status operations.

Revision and Timeline job requests carry no model settings; each job runs the
model of the agent revision it resolves when it starts. Revision requests also
carry no limits or tool lists: the review pipeline owns its 8-task and
24-tool-iteration limits and its tool set. Cloud model descriptors expose
capability data through the canonical `model_capabilities` object only.

## Stable Boundary
All business APIs are mounted under `/api`. The frontend uses `/api` as the stable frontend-backend boundary.

## Root and OpenAPI Routes
- `GET /`
- `GET /docs`
- `GET /redoc`
- `GET /openapi.json`

## Session And Clinical Routes
- `GET /api/health`
- `GET /api/system/status` (non-cacheable, always HTTP 200: provider availability, Ollama reachability and `ollama_control` state/ownership, and system-wide CPU, RAM and GPU VRAM; unavailable readings are `null`)
- `POST /api/system/ollama/start` (launches `ollama serve` on a loopback endpoint; HTTP 409 with a message when it cannot start)
- `POST /api/system/ollama/stop` (stops only the process DILIGENT launched; HTTP 409 otherwise)
- `GET /api/jobs` (non-cacheable `JobSummaryListResponse`: `instance_id` of the backend job manager plus active jobs and the 20 most recent finished ones. Each `JobSummary` carries `resource_key`, `version`, `cancellable` and `result` (always `null` for clinical jobs). Queued clinical sessions without a worker are listed as pending `clinical` jobs with id `session-{session_id}`; they are cancelled through the clinical session route.)
- `GET /api/jobs/{job_id}` (non-cacheable `JobSummary` for one job; 404 when unknown)
- `DELETE /api/jobs/{job_id}` (cooperative cancel; 404 when unknown; 409 for `session_revision` and `session_timeline`, which use their own cancel routes, and 409 once a job is committing its result). Clinical rows carry `session_id`.
- `GET /api/clinical/section-template`
- `POST /api/clinical/validate-input`
- `POST /api/clinical/sessions` (create a `draft` session; 201)
- `GET /api/clinical/sessions/{session_id}/input`
- `PUT /api/clinical/sessions/{session_id}/input` (draft only; `expected_updated_at` token)
- `POST /api/clinical/sessions/{session_id}/launch` (draft → queued; 202)
- `GET /api/clinical/sessions/{session_id}/status`
- `POST /api/clinical/sessions/{session_id}/cancel`

`POST /api/clinical/validate-input` and `POST .../launch` accept the
same session configuration:

- `agent_id` / `agent_revision`: optional agent and the revision that
  preflight checked. Omitted means the default agent. The agent must be
  active, not archived and have the Assessment capability enabled. The agent's
  retrieval policy is authoritative for `evidence_sources` (any of `livertox`,
  `dilirank`, `documents`; an empty list means LLM knowledge only). The request
  body carries only `name`, `visit_date`, `report_mode`, `clinical_input`,
  `agent_id`, `agent_revision` and `patient_image_base64`; the sections and
  evidence sources are derived on the server.
  Launch returns a conflict when the agent changed after preflight.

Preflight validates the exact configuration that will run. The response adds
an `evidence_sources` list (`source`, `label`, `selected`, `available`,
`message`) and keeps `rag_readiness` for the document library. Selecting
`documents` while the embedding cache is unavailable is blocking (code from
`rag_readiness`, field `evidence_sources`); an unimported DILIrank is the
non-blocking `dilirank_unavailable`. `runtime_settings` echoes the resolved
`agent_id`, `agent_name` and `agent_revision`.

Every lifecycle route returns `ClinicalSessionState`: `session_id`, `status`
(`draft|queued|running|completed|cancelled|failed`), patient name and visit
date, `created_at`/`updated_at`/`queued_at`/`started_at`/`finished_at`,
`queue_position` (queued only), `progress` (null = indeterminate),
`progress_stage` (canonical step key such as `drugs.resolving` or
`report.generating`), `progress_message`, `stop_requested`, `error`
(`{code, message}`; `interrupted` marks a run stopped by an application
shutdown), `has_report`, a monotonic `version`, and `poll_interval`. Clients
poll only `/status`; there are no clinical job ids on the frontend.

- Draft input is created and edited without preflight or model calls. Edits
  require the `updated_at` the client last read and return `409` when the
  session is no longer a draft or the token is stale.
- `launch` runs the same launch checks as before (overrides, provider key,
  catalogs, sections, RAG readiness). Failures return `4xx` and leave the
  draft unchanged; a session that is no longer a draft returns `409`, so a
  repeated request can never start a second analysis. An agent deleted between
  resolution and queueing also returns `409` and leaves the draft unchanged.
- `cancel` makes a queued session `cancelled` at once. A running session keeps
  `running` with `stop_requested: true` until its worker exits, then becomes
  `cancelled`. Drafts and terminal sessions return `409`.
- Responses use `Cache-Control: no-store`; validation errors on these routes
  do not echo submitted clinical text.

## Model Catalog And Pull Routes
- `GET /api/models/list`
- `POST /api/models/pull/jobs`
- `GET /api/models/jobs/{job_id}`
- `DELETE /api/models/jobs/{job_id}`

## Agent Routes
- `GET /api/agents` (query `include_archived`, `selectable_for=assessment|revision|timeline`; the latter returns only agents that are active, not archived and have that capability enabled). An agent whose stored configuration no longer validates is skipped and logged instead of failing the list. Reference counts come from one grouped query.
- `POST /api/agents` (name, description, full configuration)
- `GET /api/agents/{agent_id}`
- `PUT /api/agents/{agent_id}` (requires `expected_revision`; appends a new revision, `409` on a stale revision)
- `POST /api/agents/{agent_id}/duplicate`
- `PUT /api/agents/{agent_id}/default` (locks the agent rows, so concurrent changes serialize on PostgreSQL too)
- `PUT /api/agents/{agent_id}/lifecycle` (any of `is_active`, `is_locked`, `is_archived`; never blocked by lock, inactivity or archive, but the default agent cannot become inactive or archived; lifecycle changes do not create revisions)
- `DELETE /api/agents/{agent_id}` (`204`; `409` for the default agent, a locked agent, or an agent referenced by sessions, revision runs or timelines, including a reference written while the delete runs)
- `GET /api/agents/{agent_id}/revisions`

An agent has one configuration with three independently enabled capability
slices (`assessment`, `revision`, `timeline`), each with its own `enabled`
flag. `assessment` carries instructions, extraction/clinical model references
with per-stage overrides and a retrieval policy; `revision` carries one
optional `custom_instructions` field (review focus plus writing style,
terminology and tone) and a single model reference used for every review
stage; `timeline` carries only a model reference. Configuration schema is 4:
each model reference carries its own reasoning level (`Model default` sends no
reasoning preference), and there is no capability-level reasoning or per-agent
Ollama seed (the Ollama seed is a global setting). The revision pipeline
(stages, limits and tool availability) is fixed by the application; agents carry
no stage overrides, execution limits or tool allow-list, and revision job
requests carry none either. Timeline extraction is
scripted and has no instructions. Disabling a capability keeps its values. Configuration is
editable (`PUT`) only while the agent is active, unlocked and not archived
(`409` otherwise). Session revision jobs and timeline jobs accept optional
`agent_id`/`agent_revision` and use the default agent when omitted; the agent
must be active, not archived and have the matching capability enabled. A
revision start whose agent is deleted before the run is saved returns `409`
and leaves no draft shell. A pipeline-run retry reruns the original agent
revision with the original instruction and `selected_text`, and returns `409`
when that revision no longer exists; it never falls back to the default agent.

## Model Configuration Routes
- `GET /api/model-config`
- `PUT /api/model-config`
- `POST /api/model-config/catalogs/{provider}/load`
- `POST /api/model-config/catalogs/{provider}/refresh`
- `GET /api/model-config/embedding-status`
- `POST /api/model-config/connectivity-check`

`GET /api/model-config` returns each cloud provider's model catalog together with
freshness status and a user-safe message. Catalogs are refreshed through the
provider's official model-list API; a successful in-process result is returned
as `cached` if a later refresh fails. Successful and failed catalog attempts are
persisted in the SQLAlchemy-backed provider catalog cache, so cached catalog
state survives a backend restart.
If a persisted model is no longer present in its provider's refreshed catalog,
the GET response still returns that saved selection together with the current
catalog so clients can present a valid replacement. Catalog membership remains
strictly validated when a new provider or model selection is saved. Responses
are non-cacheable so model selectors and their Retry actions always observe the
latest saved configuration and provider-catalog state.

## Access Key Routes
- `GET /api/access-keys`
- `POST /api/access-keys`
- `PUT /api/access-keys/{key_id}/activate`
- `DELETE /api/access-keys/{key_id}`

`GET /api/access-keys` accepts the optional `provider` query parameter with
one of `openai`, `gemini`, `deepseek`, `anthropic`, `opencode`, or `brave`.

## Runtime Settings Routes
- `GET /api/settings`
- `PATCH /api/settings`
- `POST /api/settings/reset/{category}`

## Database Routes
- `GET /api/database/configuration` returns the active backend and saved connection state.
- `POST /api/database/test` tests a SQLite or PostgreSQL target without switching.
- `PUT /api/database/configuration` saves the target and performs the controlled live switch (see [persistence](persistence.md)).

## Desktop Runtime Routes
- `POST /api/desktop/bootstrap`
- `POST /api/desktop/shutdown`

## Inspection Routes
- `GET /api/inspection/sessions` (`status` is repeatable and combines with OR; `sort` is `updated_desc` (default), `created_desc` or `created_asc`; `date_field` is `created` (default), `updated` or `visit` with a half-open `date_from`/`date_to` window; `created_before` bounds historical queries; `search` matches name, `#id` and content; items include `visit_date`)
- `GET /api/inspection/sessions/{session_id}`
- `GET /api/inspection/sessions/{session_id}/versions`
- `GET /api/inspection/sessions/{session_id}/versions/{version_id}`
- `PUT /api/inspection/sessions/{session_id}`
- `PUT /api/inspection/sessions/{session_id}/report` (requires `expected_version`; a stale version returns 409)
- `GET /api/inspection/sessions/{session_id}/manual-edits`
- `GET|POST /api/inspection/sessions/{session_id}/attachments` and `GET|DELETE .../attachments/{attachment_id}` (base64 JSON upload, 10 MB limit, idempotent by content hash; active formats return 422; verified raster images are served inline and everything else as a download, with `Cache-Control: no-store`, `nosniff`, and a sandboxing CSP; clients fetch content through the authenticated HTTP helper, never by bare link)
- `POST /api/inspection/sessions/{session_id}/revision/jobs`
- `GET /api/inspection/sessions/revision/pipeline-runs/{pipeline_run_id}`
- `POST /api/inspection/sessions/revision/pipeline-runs/{pipeline_run_id}/retry`
- `GET /api/inspection/sessions/revision/pipeline-runs/{pipeline_run_id}/steps`
- `PUT /api/inspection/sessions/{session_id}/versions/{version_id}/clinical-review`
- `GET /api/inspection/sessions/revision/jobs/{job_id}`
- `DELETE /api/inspection/sessions/revision/jobs/{job_id}`
- `GET /api/inspection/sessions/{session_id}/versions/{version_id}/entities`
- `GET /api/inspection/sessions/{session_id}/versions/{version_id}/reviews`
- `GET /api/inspection/sessions/{session_id}/versions/{version_id}/artifacts`
- `GET /api/inspection/sessions/{session_id}/timelines`
- `GET /api/inspection/sessions/{session_id}/timelines/{timeline_id}`
- `DELETE /api/inspection/sessions/{session_id}/timelines/{timeline_id}`
- `POST /api/inspection/sessions/{session_id}/timeline-jobs`
- `GET /api/inspection/sessions/{session_id}/timeline-jobs/{job_id}`
- `DELETE /api/inspection/sessions/{session_id}/timeline-jobs/{job_id}`
- `DELETE /api/inspection/sessions/{session_id}`
- `GET /api/inspection/rxnav`
- `GET /api/inspection/rxnav/{drug_id}/aliases`
- `DELETE /api/inspection/rxnav/{drug_id}`
- `GET /api/inspection/rxnav/update-config`
- `POST /api/inspection/rxnav/jobs`
- `GET /api/inspection/rxnav/jobs/{job_id}`
- `DELETE /api/inspection/rxnav/jobs/{job_id}`
- `GET /api/inspection/terminology/summary`
- `GET /api/inspection/terminology/runs`
- `GET /api/inspection/terminology/conflicts`
- `POST /api/inspection/terminology/resolve`
- `POST /api/inspection/terminology/aliases/confirm`
- `POST /api/inspection/terminology/aliases/reject`
- `GET /api/inspection/terminology/update-config`
- `POST /api/inspection/terminology/jobs`
- `GET /api/inspection/terminology/jobs/{job_id}`
- `DELETE /api/inspection/terminology/jobs/{job_id}`
- `GET /api/inspection/livertox`
- `GET /api/inspection/livertox/{drug_id}/excerpt`
- `DELETE /api/inspection/livertox/{drug_id}`
- `GET /api/inspection/livertox/update-config`
- `POST /api/inspection/livertox/jobs`
- `GET /api/inspection/livertox/jobs/{job_id}`
- `DELETE /api/inspection/livertox/jobs/{job_id}`
- `GET /api/inspection/dilirank`
- `GET /api/inspection/dilirank/{drug_id}`
- `GET /api/inspection/dilirank/update-config`
- `POST /api/inspection/dilirank/jobs`
- `GET /api/inspection/dilirank/jobs/{job_id}`
- `DELETE /api/inspection/dilirank/jobs/{job_id}`
- `POST /api/inspection/structured-sources/jobs`
- `GET /api/inspection/structured-sources/jobs/{job_id}`
- `DELETE /api/inspection/structured-sources/jobs/{job_id}`
- `GET /api/inspection/reference-catalogs/runtime-observations`
- `GET /api/inspection/reference-catalogs/runtime-observations/{category}`
- `PUT /api/inspection/reference-catalogs/runtime-observations/{category}`
- `DELETE /api/inspection/reference-catalogs/runtime-observations/{category}/{term}`
- `GET /api/inspection/rag/update-config`
- `GET /api/inspection/rag/documents`
- `GET /api/inspection/rag/vector-store`
- `GET /api/inspection/rag/browse`
- `POST /api/inspection/rag/jobs`
- `GET /api/inspection/rag/jobs/{job_id}`
- `DELETE /api/inspection/rag/jobs/{job_id}`

## Notes
- DILIrank inspection is read-only at record level. `GET /api/inspection/dilirank` exposes the complete persisted FDA snapshot, including rows that are intentionally unlinked to the local canonical drug catalog. The update routes use the same centralized inspection job manager as RxNav, LiverTox, terminology, the combined structured-source workflow, and RAG. `redownload=true` forces a fresh FDA workbook; otherwise conditional HTTP metadata is used when a validated cache exists.
- `POST /api/inspection/structured-sources/jobs` starts the dependency-aware `RxNav -> LiverTox -> Terminology -> DILIrank` sequence and returns child source state in the job result. The optional `include_terminology` flag (default true) omits the terminology step; the skipped source is reported with status `skipped`. RAG is intentionally excluded and remains independently controllable.
- Terminology routes: `summary` reports per-source versions, last runs, counts, license and attribution, open conflicts and fuzzy-index statistics; `resolve` is the try-it resolver (takes only `name`; the RxNav fallback follows Settings → Drug Matching); `aliases/confirm` and `aliases/reject` store reviewer decisions as `reviewer` aliases (`404` for an unknown concept). `POST /api/inspection/rxnav/jobs` accepts only `force_full`; `POST /api/inspection/terminology/jobs` accepts `force_full`, `drugcentral_enabled`, `chembl_enabled` and `swissmedic_enabled`. See [drug_terminology.md](drug_terminology.md).
- `POST /api/inspection/sessions/{session_id}/timeline-jobs` accepts
  `force_regenerate` and returns a job for polling. The job resolves the
  timeline configuration of the selected agent (`agent_id` up to 64 characters
  and `agent_revision`, default agent when omitted) at start and stores the
  agent revision with the timeline; models are managed in Agents. Agent
  readiness failures (for example a cloud model without active credentials)
  return `422`, as for session launch and revision jobs; `409` is reserved for
  a stale `agent_revision` or a timeline job already running for the session. Timeline previews include source-evidence,
  missing-evidence, uncertain, and undated counts, plus `is_stale` when the
  session input changed after generation. Drafts can generate timelines from
  the deterministic section split of their input; this never changes the
  session status. A non-forced request reuses the latest timeline only while
  it is current. Timeline job status and cancel resolve only for the job's own
  session (admission scope `session_timeline:{session_id}`).
- `DELETE /api/inspection/sessions/{session_id}` returns 409 while the session
  is queued or running. Revision jobs and manual report edits return 409 until
  the session has a report.
- Timeline deletion is scoped by both session and timeline identifiers and returns 404
  when that exact persisted timeline does not exist.
- Clinical and inspection workflows rely on job polling for long-running work.
  The Angular client keeps all job state in the root `JobMonitorService`.
- Inspection update, revision and timeline cancel routes return 409 once the
  job is committing its result ("being saved"), and 404 for an unknown or
  finished job.
- Revision jobs expose the implemented bounded revision workflow: start and
  status, persisted run/context/plan/step/tool-trace/artifact reads, draft
  report validation, QA, optional `agentic_revision` session creation, and
  lineage/review reads. Dry runs and QA-blocked runs retain an auditable draft;
  an accepted non-dry run finalizes the revision lineage.
- Research has no active route inventory in the current architecture source and should not be documented as an active API surface until implemented.

### Session revision agent
`POST /api/inspection/sessions/{session_id}/revision/jobs` starts an agentic
revision job. Existing status, cancellation, pipeline-run, step, artifact,
entity, and clinical-review routes remain stable. The job returns
revision/version identifiers and task, tool, QA, and human-review summaries.

```mermaid
sequenceDiagram
    participant UI as Angular UI
    participant API as Revision API
    participant S as Inspection service
    participant A as RevisionAgentRunner
    participant RR as Revision persistence
    participant CR as Clinical persistence

    UI->>API: Start revision
    API->>S: Request
    S->>RR: Create version and run shell
    S->>A: Run bounded agent
    A->>RR: Context, plan, steps, traces
    A->>A: Draft and deterministic patch validation
    alt no-op or QA blocker
        A->>A: One bounded evidence-focused repair
        A->>RR: Repair attempt and latency metadata
    end
    A->>RR: QA and final artifacts
    alt accepted non-dry run
        A->>CR: Save agentic_revision session
        A->>RR: Finalize lineage
    else dry run or QA blocked
        A->>RR: Keep auditable draft
    end
    API-->>UI: Job status and revision identifiers
```
