# System Overview
Last updated: 2026-12-14

## System Summary
DILIGENT is a local-first clinical application with:
- FastAPI backend in `app/server`
- Angular standalone frontend in `app/client`
- PowerShell launcher and maintenance menu in `setup_and_maintenance.ps1`
- Isolated Windows desktop release project under `app/desktop`

Primary flow:
1. The user submits clinical data in the Angular UI.
2. The backend validates and normalizes the input, then runs clinical analysis.
3. Long-running work executes through background jobs with poll and cancel APIs.
4. Results, catalogs, and session data are persisted for later review.

## Runtime Topology

DILIGENT is a modular monolith. The desktop shell, Angular client, FastAPI
application, and persistence adapters are packaged together for local use;
there is no runtime microservice boundary or message broker.

```mermaid
flowchart LR
    User[User]

    subgraph Desktop["Desktop packaging"]
        Tauri[Tauri 2 host]
    end

    subgraph Frontend["Angular client"]
        Pages[Pages / components]
        State[Signals / trackers]
        ApiClients[HTTP API clients]
    end

    subgraph Backend["FastAPI backend"]
        API[HTTP / API layer]
        Services[Application services]
        Domain[Domain contracts]
        Repositories[Persistence adapters]
        Jobs[Process-local JobManager]
    end

    subgraph Storage["Persistence"]
        SQL[(SQLite / PostgreSQL)]
        Lance[(LanceDB)]
        Files[(Runtime data)]
    end

    subgraph External["External systems"]
        Ollama[Ollama]
        LLMs[Cloud LLM providers]
        RxNav[NIH RxNav]
    end

    User --> Pages
    Tauri --> Pages
    Tauri --> API
    Pages --> State
    State --> ApiClients
    ApiClients --> API
    API --> Services
    Services --> Domain
    Services --> Repositories
    Services --> Jobs
    Repositories --> SQL
    Repositories --> Lance
    Repositories --> Files
    Services --> Ollama
    Services --> LLMs
    Services --> RxNav
```

## Repository Structure
Maintained source-level structure, with build and cache artifacts omitted:

```text
.
|-- setup_and_maintenance.ps1
|-- settings/
|   |-- .env
|   |-- .env.example
|   `-- (operator settings live in application_configuration)
|-- app/
|   |-- client/
|   |   |-- package.json
|   |   `-- src/
|   |-- desktop/
|   |   |-- build/             # runtime payload and PyInstaller inputs
|   |   `-- src-tauri/         # Tauri shell, backend lifecycle, and extraction
|   |-- server/
|   |   |-- app.py
|   |   |-- source_entry.py    # source launcher lifecycle and graceful shutdown
|   |   |-- api/
|   |   |-- configurations/
|   |   |-- domain/
|   |   |-- repositories/
|   |   |-- services/
|   |   `-- common/
|   |-- scripts/           # database initialization and launcher cleanup module
|   `-- tests/
|       |-- run_tests.bat
|       |-- ci/
|       |-- unit/
|       |-- persistence/
|       `-- e2e/
|-- data/
|   |-- catalogs/
|   `-- sources/
|       |-- archives/
|       |-- documents/
|       `-- vectors/
`-- assets/docs/
    |-- architecture/
    |-- coding/
    |-- runtime/
    |-- ui/
    `-- user/
```

## Application Entry Points
- Backend app: `app/server/app.py`
  - Builds the FastAPI app through `create_app()`, initializes settings, registers middleware and error handlers, mounts routers under `/api`, and runs startup checks through the FastAPI lifespan path.
- Frontend app: `app/client/src/main.ts`
  - Bootstraps Angular `App` with `appConfig`.
- Frontend routing: `app/client/src/app/app.routes.ts`
- Current routes: `/`, `/report/:sessionId`, `/clinical-sessions`, `/agents` (Agents grid), `/agents/new` and `/agents/:id` (shared agent create/edit page), `/data`, `/settings` (General, Data Processing, Integrations, Providers & Models, Drug Matching, Advanced, Database), `/sessions/:sessionId/timetable`, and `/sessions/:sessionId/timetable/:timelineId`. Per-agent model, instruction and retrieval choices live in Agents; shared provider catalogs, access keys and RAG index settings are Settings → Providers & Models. There is no standalone models page and no `/model-config` UI route alias. The backend exposes `/api/agents` and `/api/model-config`.
- Windows launch wrapper: start_on_windows.bat; setup and maintenance entry point: setup_and_maintenance.ps1.

### Runtime entry points

- Source production: `setup_and_maintenance.ps1` owns one FastAPI process started through `app/server/source_entry.py`. FastAPI serves the built Angular SPA and API on `FASTAPI_PORT`; the launcher waits for health and a built asset, opens that origin, and requests authenticated shutdown on Exit or Ctrl+C. Backend logs go to `runtimes/cache/logs/`.
- Development: run FastAPI with Uvicorn reload and the Angular development server with `npm run dev`. The development server uses `UI_PORT` and proxies `/api` to FastAPI. The preview server is not the production server.
- Packaged desktop: the Tauri shell in `app/desktop/src-tauri` embeds the Angular build and startup splash as Tauri assets, extracts the API-only `DILIGENTBackend.exe` runtime, and starts it on a random localhost port. The shell passes the API origin and one-time session token to the bundled SPA, authorizes only the exact Tauri origin for CORS, and owns the backend shutdown and process-tree fallback. Node.js is not part of the packaged runtime.

The release pipeline produces a no-install portable EXE, an MSI, and a SHA-256 manifest. The EXE and MSI share the same embedded deterministic runtime archive; the shell keeps mutable user data outside that archive under `%LOCALAPPDATA%\DILIGENT\data`.

`.github/workflows/release.yml` is manually dispatched in `prepare` and `publish` modes. Preparation builds and validates an immutable candidate; after protected-environment approval, publication promotes that same candidate without rebuilding, creates the tag, and attaches the portable EXE and MSI. Pushing a tag alone does not publish a release.

Backend ownership is explicit: API endpoints call services, services
orchestrate domain contracts, and focused repositories own persistence.
`ClinicalKnowledgePreparation` coordinates cross-repository drug resolution and
records unresolved drug mentions for vocabulary review; it never learns
terminology aliases from sessions. `ClinicalSessionRepository` persists
already-resolved mentions. `DataInspectionService` coordinates the
session and revision repositories for inspection responses. Repository helpers
are not all pure serializers: `access_keys.py` and model-configuration adapters
own SQL sessions and transactions, while other helpers remain pure row or value
converters. The deterministic `ExposureTimelineService` and explicitly
injected Hepatox subservices remain independent of the HTTP layer. The local
database is recreated with
`app/scripts/initialize_database.py --drop-existing --seed-catalogs --force-reseed-catalogs`
when a clean schema cutover is required.
