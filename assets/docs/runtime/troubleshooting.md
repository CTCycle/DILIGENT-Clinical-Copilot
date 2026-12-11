# Runtime Troubleshooting
Last updated: 2026-12-11

## Scope
This file covers recurring local startup and launch failures.

## Portable Desktop Window Does Not Appear
### Symptom

Opening `release\DILIGENT-v<version>-windows-x64-portable.exe` produces no visible window and no backend process.

### Checks

1. Check **Event Viewer → Windows Logs → Application** for an `Application Error` entry naming the portable executable.
2. Inspect `%LOCALAPPDATA%\DILIGENT\rt\<version>` for a hash directory containing `extraction.complete`.
3. Inspect `%LOCALAPPDATA%\DILIGENT\data\cache\logs\desktop-backend.log` and `state\desktop-backend-ready.json`.

The packaged shell extracts the runtime before starting the backend. A stale `.extract-*` directory means extraction or validation was interrupted; close any running DILIGENT process and remove only those temporary directories under the matching version before retrying. Do not remove `%LOCALAPPDATA%\DILIGENT\data` unless a full user-data reset is intentional.

If Event Viewer reports exception `0xc00000fd` (stack overflow) from the portable executable, use a newly built artifact from the current release pipeline. This indicates an obsolete desktop binary, not a model provider or development-port failure.

## Packaged Backend Health Fails

The packaged backend uses a random localhost port rather than `7690`. Read the port from:

```powershell
$ready = Get-Content "$env:LOCALAPPDATA\DILIGENT\data\state\desktop-backend-ready.json" | ConvertFrom-Json
Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$($ready.port)/api/health"
```

If the ready file is absent, inspect the packaged backend log. If it is present but health fails, close the desktop application and retry after confirming that no stale `DILIGENTBackend.exe` remains.

## WebView2 Is Unavailable

The portable executable uses the system WebView2 runtime. The standard MSI uses the WebView2 bootstrapper and may require network access during installation. Maintainers can build an MSI with `-OfflineWebView2` when an offline installer is available. This setting applies only to MSI packaging, not the portable EXE.

## RAG Embedding Cache Is Missing or Invalid

The canonical runtime uses only the pinned Granite 97M multilingual ONNX artifact at `runtimes/cache/embeddings/<revision>/onnx/model_quint8_avx2.onnx` in source mode, or the equivalent packaged `data/cache/embeddings` path. A missing cache requires network access followed by a RAG rebuild. A dependency error requires reinstalling the synchronized Python environment. For an invalid digest or incomplete snapshot, remove only that revision directory and rebuild. The runtime never substitutes another artifact or backend; disable RAG for the current assessment while repairing the cache.

## Expected Local Ports
- Production source SPA and API: `127.0.0.1:7690`
- Angular development UI: `127.0.0.1:9847`

The production launcher checks only the configured API port before starting
FastAPI. It lists the owning PID and asks once before attempting to stop it; a
decline or noninteractive launch leaves the listener untouched and aborts. The
Angular development server uses `UI_PORT` separately.

For stale repository-owned DILIGENT process trees, the explicit cleanup action
remains available from an interactive PowerShell console:

```powershell
.\setup_and_maintenance.ps1 -Action KillApplicationProcesses
```

If launch is redirected or noninteractive, it cannot confirm stopping owned
processes and fails without terminating anything.

## Frontend build is rebuilt during launch

Source-mode launch reuses `app/client/dist/browser/index.html` only when
`app/client/dist/.diligent-build-state.json` is valid and its deterministic
fingerprints match the current production inputs. The marker does not use
timestamps. A missing output, missing/corrupt marker, changed production source
or configuration, changed dependency manifest, changed pinned Node version, or
changed build contract causes a rebuild. Before rebuilding, `npm ci` runs from
`package-lock.json` only when `app/client/node_modules/.diligent-dependency-state`
is missing or no longer matches `package.json`, `package-lock.json`, and the
pinned Node version; otherwise `node_modules` is reused. Delete that stamp to
force a clean dependency install on the next rebuild.

Changes to `*.spec.ts`, `tsconfig.spec.json`,
`scripts/preview-server.mjs`, `scripts/ng-serve.mjs`, `settings/.env`, backend
Python, documentation, and QA files do not cause an Angular production rebuild.
Use `start_on_windows.bat -RebuildFrontend` to force a rebuild while launching,
`-Action RebuildFrontend` for an unconditional rebuild without launching, or
`-Action Install` to resynchronize all install dependencies and rebuild.

## Source SPA is blank or a built asset returns 404

The production FastAPI server serves `index.html`, JavaScript, CSS, and `/assets/*`
from `app/client/dist/browser`. Check the source backend logs under
`runtimes/cache/logs/`, then confirm the build is current:

```powershell
.\setup_and_maintenance.ps1 -Action RebuildFrontend
```

The launcher rebuilds automatically when its build-state marker is missing or
stale. It prepares Node only for that rebuild. A client-side route should return
the SPA entry page; a missing `.js`, `.css`, or other static asset is a 404. An
unknown `/api/*` path remains an API 404.

## Backend Fails To Bind With WinError 10048
### Symptom

```text
[Errno 10048] ... only one usage of each socket address ... ('127.0.0.1', 7690)
```

### Cause
Port `7690` is already occupied, often by a stale Python process or another
local service. The source launcher will display the owning PID and ask once
before attempting direct termination when the launch is interactive.

### Fix
1. Check the current listener:

```powershell
Get-NetTCPConnection -LocalPort 7690 | Select-Object LocalAddress,LocalPort,State,OwningProcess
```

2. Inspect the owning process:

```powershell
Get-Process -Id <PID>
```

3. If you want the launcher to request termination, start
   `setup_and_maintenance.ps1 -Launch` from an interactive PowerShell console
   and review the listed PID/port mapping. A `No` answer leaves the process
   untouched. For a stale DILIGENT process tree, the explicit cleanup action is:

```powershell
.\setup_and_maintenance.ps1 -Action KillApplicationProcesses
```

4. If the health endpoint returns `200` and the service is the one you want to use, decline the launcher stop prompt and open its configured backend origin directly. The launcher does not attach to an existing process:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:7690/api/health
Get-Process -Id <PID> | Select-Object Id,ProcessName,Path
```

5. If the holder is a stale DILIGENT process tree, use the launcher cleanup action. For a different service, stop it through its own process or service manager.

6. Restart the source launcher.

## Backend Startup Is Inconsistent
### Symptom
Backend startup works only from some directories or only with specific commands.

### Backend development command
From repository root, start FastAPI with reload:

```powershell
Set-Location app/server
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 7690 --reload --log-level info
```

In a second terminal, run `npm run dev` from `app/client`. The development UI
uses `UI_PORT` and proxies `/api` to FastAPI.

## SQLite Fails With `disk I/O error`
### Symptom

```text
sqlite3.OperationalError: disk I/O error
```

This can occur on startup while loading `reference_catalog_entries`, or during direct `sqlite3` reads against `data/database.db`.

### Cause
A stale `data/database.db-journal` can remain after an interrupted write or failed process shutdown. If direct reads fail on `database.db` but a copied database file opens successfully, the live file and journal state are the likely cause.

### Fix
1. Confirm no backend process is using the embedded database:

```powershell
Get-Process -Name python -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,Path
Get-NetTCPConnection -LocalPort 7690 -ErrorAction SilentlyContinue
```

2. Validate whether the database copy is readable before replacing anything:

```powershell
$checkDb = Join-Path $env:TEMP 'diligent-database-recovery-check.db'
Copy-Item -LiteralPath data/database.db -Destination $checkDb -Force
& .\app\server\.venv\Scripts\python.exe -c 'import sqlite3, sys; c = sqlite3.connect(sys.argv[1]); print(c.execute("select count(*) from sqlite_master").fetchone()[0]); c.close()' $checkDb
```

3. If a reset is acceptable, remove `data/database.db` and `data/database.db-journal`, then let startup recreate the embedded SQLite database or restore a known-readable copy.

4. Restart the backend and verify health:

```powershell
app/server/.venv/Scripts/python.exe -m uvicorn app:app --app-dir app/server --host 127.0.0.1 --port 7690 --log-level info
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:7690/api/health
```

## Angular Build Fails With `spawn EPERM`
### Symptom

```text
ng build
Building...
[FAILED: spawn EPERM]
```

### Cause
In this repository, Angular CLI child-process spawning can fail inside the Codex sandbox even when the project and dependencies are otherwise healthy.

### Fix
1. First confirm the code still type-checks from `app/client`:

```powershell
..\..\runtimes\nodejs\node.exe .\node_modules\typescript\bin\tsc -p .\tsconfig.app.json --noEmit
```

2. If the TypeScript check passes but `ng build` still fails with `spawn EPERM`, rerun the build outside the sandbox:

```powershell
..\..\runtimes\nodejs\npm.cmd run build
```

3. Treat this as an environment-execution issue, not an automatic signal that the Angular code is broken.

## Angular Dev Server Fails With `spawn EPERM`
### Symptom

```text
npm run dev
> node ./scripts/ng-serve.mjs
Building...
× Building... [FAILED: spawn EPERM]
An unhandled exception occurred: spawn EPERM
```

### Cause
`ng serve` can hit the same Codex sandbox child-process restriction as `ng build`.

### Fix
1. Keep the backend running and confirm it responds first:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:7690/api/health
```

2. Relaunch the frontend dev server outside the sandbox:

```powershell
Set-Location app/client
..\..\runtimes\nodejs\npm.cmd run dev
```

3. Verify the development UI is listening on the configured UI port:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:9847
```

4. Confirm browser-side API communication through the frontend origin:

```javascript
await fetch('/api/health').then(async (response) => ({
  ok: response.ok,
  status: response.status,
  body: await response.text(),
}));
```
