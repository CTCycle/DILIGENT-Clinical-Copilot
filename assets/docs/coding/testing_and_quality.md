# Testing and Quality
Last updated: 2026-12-11

## Testing standards

- Add unit tests for backend service and repository changes.
- Add API and rendered-browser coverage for user-visible behavior and workflows.
- Use deterministic assertions and isolate external integrations in explicitly named lanes.
- Group related backend and frontend behaviors into subsystem suites; keep provider-backed validation in explicit integration lanes.
- Keep evidence claims scoped to the code, environment, and workflows actually exercised.
- Put durable behavior and limitations in their existing product-concept documents. Local logs, caches, and screenshots belong in ignored scratch space; do not add a tracked report for every run.

## Mandatory regression matrix

The Windows CI workflow is the required source-regression gate. It covers:

- backend compilation, Alembic upgrade/head and metadata-drift checks, Ruff, Pyright (`standard` mode, zero errors required), and backend unit tests;
- SQLite and PostgreSQL persistence contracts;
- the consolidated Angular/Vitest suite, including runtime network configuration contracts, and the Angular production build;
- deterministic Windows browser E2E and the synthetic access-key lifecycle;
- Python, frontend, and desktop dependency/security audits.

The canonical browser command, from the repository root, is:

~~~powershell
.\app\tests\ci\run_browser_e2e.ps1 -Suite Full
~~~

The Full harness seeds an isolated SQLite database through repositories, starts a controlled Ollama protocol fixture (`app/tests/ci/fake_ollama.py`, port 11435) and the application services on ports 7690/9847, runs every test under `app/tests/e2e` except `test_live_provider_flow.py` and `test_multilingual_embedding_runtime.py`, validates JUnit results, emits diagnostics, and cleans up its process trees. It fails when a mandatory test is skipped. It seeds one real drug (amoxicillin) from `app/tests/fixtures/amoxicillin_knowledge_base.json` so preflight passes. `test_local_ollama_flow.py` runs in Full against the fixture, which serves the default `qwen3.5:2b`; only the LocalOllama lane proves a real model. `test_job_persistence.py` drives model downloads through the fixture's controllable pull stream to check that background jobs survive navigation, refresh, failure away from their page, and a connection loss, and that unsaved case input asks before it is discarded. Logs and JUnit output go to `runtimes/cache/pytest/browser-e2e-logs/`.

If the Chromium build in `runtimes/cache/playwright` does not match the installed Playwright package (Playwright reports that the browser executable does not exist), run the lane against an installed browser instead of reinstalling: `.\app\tests\ci\run_browser_e2e.ps1 -Suite Full -BrowserChannel msedge` (`chrome` is also accepted). CI installs a matching Chromium and does not pass a channel.

Run backend unit tests from `app/server` with `.\.venv\Scripts\python.exe -m pytest ..\tests\unit -q`. Run frontend unit tests from the repository root with `npm.cmd --prefix app/client run test -- --no-watch`. Runtime network configuration tests are part of the Vitest suite; there is no separate Node test command. `app\tests\run_tests.bat` is a local menu runner; it first runs `app\tests\test_launcher_cleanup.ps1`, the launcher cleanup safety fixtures, which are not part of CI.

Reference local timings after the 2026-12-09 suite trim, on a developer workstation: backend unit about 90 s, persistence (SQLite only) about 15 s, Vitest about 20 s, browser Full (msedge channel) about 175 s.

The deterministic fixture supplies the model API responses needed by mandatory browser coverage. It does not prove compatibility with an installed Ollama model or real embedding execution.

## External integration lanes

The hosted PostgreSQL job supplies PostgreSQL for the persistence contract. A local SQLite-only persistence run may skip PostgreSQL parameterizations when TEST_DATABASE_URL is absent; that local convenience does not replace hosted coverage.

To exercise the live provider route, use the explicit LiveProvider lane:

~~~powershell
.\app\tests\ci\run_browser_e2e.ps1 -Suite LiveProvider
~~~

It runs the live-provider flow and requires DILIGENT_LIVE_PROVIDER_E2E=1 plus OPENCODE_GO_API_KEY in the hosted secret store. Never copy provider credentials into source, logs, or evidence. Synthetic access-key lifecycle tests prove DILIGENT's storage and redaction behavior, not provider-side credential validity.

To exercise a completed assessment on an installed local Ollama model (default `qwen3.5:2b`, override with `DILIGENT_LOCAL_OLLAMA_MODEL`), start Ollama and run the LocalOllama lane:

~~~powershell
.\app\tests\ci\run_browser_e2e.ps1 -Suite LocalOllama
~~~

It seeds the isolated database with the one-drug amoxicillin knowledge-base fixture, drives the analysis wizard, waits for the clinical job to complete, and checks the rendered report and persisted session. Synthetic text stays on the machine. Heavyweight embedding behavior runs with `DILIGENT_RUN_EMBEDDING_INTEGRATION=1` against `app/tests/e2e/test_multilingual_embedding_runtime.py`. A deterministic fixture or a successful API response is not a substitute for those lanes.

## Local persistence slice

For SQLite-only work, from the repository root:

~~~powershell
Set-Location .\app\server
.\.venv\Scripts\python.exe -m pytest ..\tests\persistence -q
~~~

Without TEST_DATABASE_URL, PostgreSQL parameterizations are intentionally skipped. The hosted persistence contract remains the acceptance gate for both engines.

## Launcher frontend rebuild check

After changing launcher build or dependency logic, run real `.\setup_and_maintenance.ps1 -Launch` invocations, stop each after the readiness line, and confirm that port 7690 is released. Expected outcomes:

| Scenario | Expected frontend phase |
|---|---|
| No build marker and no dependency stamp | `npm ci`, then build |
| Warm relaunch | dependencies and build skipped (well under 1 s) |
| `*.spec.ts` edit | skipped |
| Production source edit (for example `src/main.ts`) | build only; `node_modules` reused |
| Deleted `dist/browser` asset | build (`BuildArtifactsMissing`) |
| Stale dependency stamp with missing build marker | `npm ci`, then build |
| `-Launch -RebuildFrontend` | forced build; `node_modules` reused |
| Syntax error in source | build fails, no marker written; next launch rebuilds |
| `-Action RebuildFrontend` | dependency-stamp check, then build |

## Quality and documentation review

- Keep API-to-service-to-repository layering intact and validate requests through domain models.
- For model-configuration changes, cover persistence/cache and API contracts; assert provider contact only for explicit load, refresh, or connectivity operations.
- Database schema changes require a reviewed Alembic revision and upgrade/head/drift coverage.
- For UI changes, inspect rendered behavior and keyboard/accessibility behavior at the supported desktop widths.
- Check documentation links, routes, version claims, and commands after documentation changes.
- Use [desktop release](../runtime/desktop_release.md) for portable/MSI build, lifecycle, publication, and downloaded-byte gates. Source regression does not establish package parity, signing, clean-machine installation, or release publication.
