# Local Deployment
Last updated: 2026-12-11

## Supported Runtime
- DILIGENT supports local single-user operation.
- On Windows, `setup_and_maintenance.ps1` prepares only the warm-launch runtime prerequisites on a normal launch; backend/runtime repair and explicit installation use the tracked `app/server/uv.lock`. The frontend build is normally produced by Install dependencies menu option, can be rebuilt independently with Rebuild frontend menu option or `-Action RebuildFrontend`, or forced during launch with `-Launch -RebuildFrontend`, and is rebuilt by direct launch only when its deterministic build state is missing, unreadable, stale, or its output is missing. Option 5 checks origin/main without changing the checkout, while option 6 updates source only from a non-detached, clean `main` checkout with `git pull --ff-only origin main`; it does not switch branches or modify local changes.
- The release frontend runtime is Node.js 22.13.0, matching the launcher and CI.
- Desktop release builds use Rust 1.95.0 with the `x86_64-pc-windows-msvc` target, Python 3.14.7, uv 0.11.30, and PyInstaller 6.21.0.
- RAG requires `numpy`, `onnxruntime`, and `tokenizers`; the canonical artifact is a pinned AVX2 `uint8` ONNX model. PyTorch and Sentence Transformers are not required.
- Manual macOS and Linux startup requires compatible Python, Node.js, and npm installations.

## Dependency Locks
- `app/server/uv.lock` is tracked and release-relevant workflows use `uv sync --locked`.
- `app/client/package-lock.json`
- `app/desktop/package-lock.json`
- `app/desktop/src-tauri/Cargo.lock`

## Source-mode frontend build policy

The source-mode Angular output is current only when both
`app/client/dist/browser/index.html` and
`app/client/dist/.diligent-build-state.json` exist. The state marker records
`schema_version`, a deterministic `build_fingerprint`, a separate
`dependency_fingerprint`, the pinned `node_version`, and the canonical
`build_command` (`npm run build`). Fingerprints use sorted normalized relative
paths and SHA-256 content digests; mtimes are not used.

The build fingerprint covers production files under `app/client/src/` except
`*.spec.ts`, `app/client/public/**`, `package.json`, `package-lock.json`,
`angular.json`, `tsconfig.json`, `tsconfig.app.json`, `scripts/build.mjs`,
`scripts/runtime-config.mjs`, the pinned launcher Node version, the build
command, and the effective `VITE_API_BASE_URL`. Changes to spec files, `tsconfig.spec.json`,
preview/dev-server scripts, `settings/.env`, backend
Python, documentation, and QA files do not invalidate the production build.

Automatic source-mode behavior is:

- valid current marker and output: reuse exactly as-is; no Angular build or npm dependency synchronization
- missing output, missing marker, corrupt marker, or fingerprint/contract mismatch: rebuild
- `-Launch -RebuildFrontend` (also `start_on_windows.bat -RebuildFrontend`): rebuild unconditionally during launch; the switch is rejected without `-Launch` or `-Action Launch`
- before any rebuild: run `npm ci` from the tracked lockfile only when `app/client/node_modules/.diligent-dependency-state` is missing or does not match the fingerprint of `package.json`, `package-lock.json`, and the pinned Node version, or `@angular/cli` is not installed; otherwise reuse `node_modules`
- Install dependencies / -Action Install: synchronize backend and frontend dependencies and rebuild
- Rebuild frontend menu option / `-Action RebuildFrontend`: check the dependency stamp, then rebuild unconditionally
- update/check-for-update actions: do not build the frontend

The launcher calculates the source fingerprint before and after `npm run build`
and writes the marker only when the inputs stayed stable. The marker is written
through an atomic replacement. Desktop-release staging output keeps its
existing output contract and does not require this source-mode marker.

## Database migrations

- Alembic revisions live under `app/server/migrations` and are bundled into the
  frozen backend. The application uses the synchronous SQLAlchemy engine and
  runs `upgrade head` before serving requests.
- From `app/server`, generate development revisions with `uv run alembic -c
  alembic.ini revision --autogenerate -m "describe the schema change"`, review
  the script, then run
  `uv run alembic -c alembic.ini upgrade head` and
  `uv run alembic -c alembic.ini current --check-heads`, followed by
  `uv run alembic -c alembic.ini check`.
- Keep one linear head. Back up production data before upgrades. Databases
  created by v3.6.0 or later upgrade through the checked-in history; older
  databases are refused and must first be upgraded with v3.6.0. Populated databases without a revision and databases
  with unknown or divergent revisions are rejected; the runtime does not
  guess or stamp unversioned migration history.
- Use Alembic downgrade commands only for reviewed development or recovery
  procedures. The initializer's `--drop-existing` option is the explicit reset
  workflow and destroys application rows before rebuilding to head.

## Deployment Constraints
- Network deployment, reverse proxies, and unauthenticated multi-user access are unsupported.
- No supported container deployment path exists.
- Backend data files and the frontend build must remain aligned within the local repository checkout.
- Offline source deployments must pre-populate and verify `runtimes/cache/embeddings/<revision>/`; packaged deployments use `%LOCALAPPDATA%\DILIGENT\data\cache\embeddings\<revision>\`. A complete rebuild is mandatory after this model migration.

## Windows desktop distribution

The latest published desktop release is `v3.5.0`. It contains a Tauri portable EXE and MSI built from synchronized source. Current release status, exact artifact hashes, hosted and native validation, unsigned disclosure, and the WebView2 waiver are recorded in the [desktop release document](desktop_release.md).

```powershell
.\setup_and_maintenance.ps1 -Action BuildDesktopRelease -Version 3.6.0 -DesktopTarget All
```

For a later release, use the synchronized version from the source manifests. The build produces a portable EXE, MSI, and matching `.sha256` file under `release/`. Use `-DesktopTarget Portable` or `-DesktopTarget Msi` for one artifact. Add `-OfflineWebView2` only for an MSI that must carry an offline WebView2 installer. Release builds reject dirty worktrees unless `-AllowDirtyTree` is supplied intentionally.

The portable executable embeds the frozen backend and deterministic runtime archive. It extracts immutable content under `%LOCALAPPDATA%\DILIGENT\rt\<version>\<payload-sha256>`, starts the backend on a random localhost port, and keeps mutable user data under `%LOCALAPPDATA%\DILIGENT\data`. MSI uninstall removes installed program files but preserves user data.

Use the [desktop release procedure](desktop_release.md) for the required prepare/publish gates and Windows lifecycle checks. A source build or successful local smoke does not establish signing, clean-machine compatibility, or publication.
