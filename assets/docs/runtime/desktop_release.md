# Windows Desktop Release
Last updated: 2026-12-28

The latest published release is [v3.9.0](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.9.0), published on 2026-12-28. This document is the durable record of release identity, hosted gates, local acceptance, unsigned status, and waivers. From v3.7.1 on, this record is committed before the release is prepared, so the tag, `main`, and `develop` point to the same commit after publication; run IDs, artifact digests, and the local acceptance of the exact candidate are published in the GitHub release notes.

## Published release: v3.9.0 (minor, latest)

The public [v3.9.0 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.9.0) is a minor release on v3.8.1: the interface switches live between English and Italian, a listed session keeps updating after it leaves the 90-day window, a few Clinical Sessions and RAG layout defects are fixed, and dependency advisories in `pypdf`, `zbus` and the client development toolchain are closed. It has no database migration (head `202611200001`) and no API change. The tag is the commit that contains this record, and `main` and `develop` were left on that commit. The hosted prepare run uses the published v3.8.1 MSI as its upgrade baseline. Before preparation the CI-equivalent gates passed locally (994 backend unit and SQLite persistence tests with 26 PostgreSQL parameterizations skipped, 261 frontend tests, the Angular production build, 5 cargo tests, dependency audits and 66 Full browser tests on the Edge channel); the source-mode check in both languages is recorded in the `test.automated-regression` row of the [status ledger](../project_status_ledger.md). Binaries are unsigned. The prepare and publish run IDs, artifact SHA-256 digests, hosted gate results, and local acceptance of the exact candidate are in the [release notes](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.9.0). The v3.7.0 waivers still apply: clinician-adjudicated cases, assistive technology, clean-host WebView2, real-model native analysis and revision finalization, and local elevated MSI install.

## Published release: v3.8.1 (patch, historical)

The public [v3.8.1 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.8.1) is a patch on v3.8.0: the packaged backend starts under a long `%LOCALAPPDATA%` and its worker processes start, stored UTC timestamps are returned with a time zone so they display in local time, a few styles use defined theme tokens, the per-source job status and cancel routes superseded by `/api/jobs/{job_id}` are removed (the bundled client is their only consumer), and unused code was removed. It has no database migration (head `202611200001`). The tag is the commit that contains this record, and `main` and `develop` were left on that commit. The hosted prepare run uses the published v3.8.0 MSI as its upgrade baseline. Before preparation the CI-equivalent gates passed locally on the release tree (994 backend unit and SQLite persistence tests with 26 PostgreSQL parameterizations skipped, 254 frontend tests, the Angular production build, 5 cargo tests and 65 Full browser tests on the Edge channel); the source-mode launch check recorded in the `test.automated-regression` row of the [status ledger](../project_status_ledger.md) covers the UI. Binaries are unsigned. The prepare and publish run IDs, artifact SHA-256 digests, hosted gate results, and local acceptance of the exact candidate are in the [release notes](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.8.1). The v3.7.0 waivers still apply: clinician-adjudicated cases, assistive technology, clean-host WebView2, real-model native analysis and revision finalization, and local elevated MSI install.

## Published release: v3.8.0 (minor, historical)

The public [v3.8.0 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.8.0) is a minor release on v3.7.1: one application-wide background-job store (model downloads, knowledge updates, revisions, timelines and timetable generation survive navigation, refreshes, connection loss and backend restarts), queued analyses listed as jobs, guards before unsaved edits are lost, the launcher `-RebuildFrontend` switch with an independent frontend dependency fingerprint, faster launcher cleanup, and dependency updates for `filelock`, `tar` (development only) and `serde_json` advisories. `GET /api/inspection/jobs` was removed in favour of `GET /api/jobs` and `GET /api/jobs/{job_id}`; the bundled client is their only consumer, so this is not treated as a breaking change. It has no database migration (head `202611200001`). The tag is the commit that contains this record, and `main` and `develop` were left on that commit. The hosted prepare run uses the published v3.7.1 MSI as its upgrade baseline. Before preparation the CI-equivalent gates passed locally, the Full browser suite passed repeatedly after two test races were fixed, and a source-mode launch was checked in the browser (see the `test.automated-regression` row of the [status ledger](../project_status_ledger.md)). Binaries are unsigned. The prepare and publish run IDs, artifact SHA-256 digests, hosted gate results, and local acceptance of the exact candidate are in the [release notes](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.8.0). The v3.7.0 waivers still apply: clinician-adjudicated cases, assistive technology, clean-host WebView2, real-model native analysis and revision finalization, and local elevated MSI install.

## Published release: v3.7.1 (patch, historical)

The public [v3.7.1 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.7.1) is a patch on v3.7.0: agent edge-case fixes, deferred patient-image loading, lazy provider SDK and embedding-runtime imports, terminology index invalidation on a database switch, and development-dependency advisory updates. It has no database migration (head `202611200001`). The tag is the commit that contains this record, and `main` and `develop` were left on that commit. The hosted prepare run used the published v3.7.0 MSI as its upgrade baseline. Before preparation, the populated upgrade fixture was reproduced locally from the v3.7.0 source: sessions, versions and settings were preserved and the database kept one active default agent at head `202611200001`. Binaries are unsigned. The prepare and publish run IDs, artifact SHA-256 digests, hosted gate results, and local acceptance of the exact candidate are in the [release notes](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.7.1). The v3.7.0 waivers still apply: clinician-adjudicated cases, assistive technology, clean-host WebView2, real-model native analysis and revision finalization, and local elevated MSI install.

## Published release: v3.7.0 (minor, historical)

The public [v3.7.0 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.7.0) is a minor release. Tag v3.7.0 resolves to source commit `6b1534baf478b5e5631c4d32edb6cff2c30483d0` (`main` and `develop` at publication). Prepare run [46436765149](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/46436765149) and the owner-approved publish run [46443127824](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/46443127824) succeeded. An earlier prepare run ([46432181100](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/46432181100)) failed only at the populated upgrade gate: the fixture seeder still wrote the v3.5.0-era status `successful`, which the v3.6.0 baseline rejects. It now seeds `completed`, and the post-upgrade check also requires exactly one active default agent. Published assets were downloaded and their digests match the candidate receipt.

| Published artifact | SHA-256 |
|---|---|
| DILIGENT-v3.7.0-windows-x64-portable.exe | 07dfb58ff3312a7614723d28fade5604bf5658a214c8aaf5d01a02b369399f80 |
| DILIGENT-v3.7.0-windows-x64.msi | 8200f1e45d89a1187ea809a60f1b57474ae1c8ef80b0753b0b92f624bae83505 |
| DILIGENT-v3.7.0-windows-x64.sha256 | d197fc7919b2b90f24f535d64ab4201198ead4b7d5ec0bb8f75f99c61a45f354 |

Binaries are unsigned. The hosted candidate run passed the backend, persistence (SQLite and PostgreSQL), frontend, Windows Full browser (66), LiveProvider and security gates, the portable and deep-path smoke, the MSI install/uninstall/reinstall lifecycle, and an in-place upgrade from the published v3.6.0 MSI (digest `1583e9b0…`) with sessions, versions, settings, integrity, migration head `202611200001` and the migrated default agent verified, and user data surviving uninstall. Local acceptance of the exact candidate on Windows 11 Pro verified checksums, passed `smoke_release.ps1` for the portable and a deep path, and passed a 17-check CDP UI run against an isolated `LOCALAPPDATA` (styled UI, Default agent listed, `/clinical-sessions` full reload, a settings change surviving reload, no HTTP >= 400 responses or console errors, cooperative close with backend exit and port release). A scan of the extracted runtime found no credentials, databases, logs, tests, virtual environments or `node_modules`; the only key-like files are the public certifi CA bundle and the tracked, empty `.env.example`. Before preparation, local checks passed 1041 backend unit, 27 SQLite persistence, 248 frontend, 4 cargo and 66 Windows Full browser tests. The owner waived clinician-adjudicated cases, an assistive-technology pass, clean-host WebView2, a populated native analysis and successful revision finalization with a real model, and a local elevated MSI install; the [status ledger](../project_status_ledger.md) keeps the clinical-use hold open for those lanes.

## Published release: v3.5.0 (historical)

The public [v3.5.0 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.5.0) was published on 2026-10-20. Tag v3.5.0 resolves to source commit `7a1b23e6f27b3d1987f1106eb2fb5f9aa40b2820`. Prepare run [39382912130](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/39382912130) and protected, approved publish run [39419567722](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/39419567722) succeeded.

| Published artifact | SHA-256 |
|---|---|
| DILIGENT-v3.5.0-windows-x64-portable.exe | 981fe5e3bf1db072f0e210de85c63b6baaa17be5f6a1027915124ac846435204 |
| DILIGENT-v3.5.0-windows-x64.msi | 4c6ff76d69693564b7889c26bec4784602324b404d539886ded5ab7716df8916 |
| DILIGENT-v3.5.0-windows-x64.sha256 | 8ee62e76c9f1e175a975f01dc46e4616899e4259d8cc314dde4554031286487e |

The publication workflow promoted the immutable prepare candidate without rebuilding. Its distribution verification succeeded, and the published asset digests match the candidate receipt. The candidate EXE opened DILI Agent and the other inspected pages on the local Windows 11 Pro host, returned `{"status":"ok"}` from `/api/health`, and closed cleanly. The hosted prepare run passed the required MSI lifecycle, portable/deep-path smoke, backend and browser gates, PostgreSQL persistence, dependency audits, and LiveProvider E2E.

The binaries are unsigned. The public release notes disclose the missing publisher signature and warn of a possible unknown-publisher or SmartScreen prompt.

The release owner explicitly waived a candidate-specific populated native analysis and clean-host Windows 11/WebView2 run, relying on the tested feature coverage in the [project status ledger](../project_status_ledger.md). The v3.5.0 local smoke verifies package launch and health only; it is not a populated analysis or clean-host compatibility result. The approval comment recorded these waivers. The earlier v3.4.0 release is summarized below.

Release acceptance recorded a manual-edit metadata issue that remains in the current source. Its current behavior and user workaround are in the [status ledger](../project_status_ledger.md) and [session guide](../user/sessions_timeline_and_data.md); it was not changed in v3.4.0.

## Published release: v3.5.1 (patch, historical)

The public [v3.5.1 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.5.1) was published on 2026-10-22. Tag v3.5.1 resolves to source commit `49f3a7f4a14b808586288ffd59befc680f8d88bd` (`main` and `develop`). Prepare run [39827941660](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/39827941660) and the approved publish run [39832496262](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/39832496262) succeeded; published asset digests match the candidate receipt.

| Published artifact | SHA-256 |
|---|---|
| DILIGENT-v3.5.1-windows-x64-portable.exe | 13daabd0ad2ca7f14998c66ef9980ef12bf85d810ee6d1e6d60c4075555b1074 |
| DILIGENT-v3.5.1-windows-x64.msi | 11a5a90297a365bf24ca6dc155ae490671c354e7b74cc3cf1487b7efbd0a2810 |
| DILIGENT-v3.5.1-windows-x64.sha256 | 01f508ca8f475bdcfb46eadd68e4b1068fc49e3f29f6ed1bbedae6c2c53ddfcd |

Binaries are unsigned. Before preparation, local checks passed (892 backend unit tests, 112 frontend tests, 57-test Windows Full browser suite). Local inspection of the first candidate build found the packaged window showing `asset not found`: the staged Tauri config set `frontendDist` to an absolute drive-letter path, which Tauri does not embed. The build now writes a path relative to `src-tauri`, and the smoke script no longer applies the current API-boundary assertions to the v3.5.0 upgrade baseline. The exact published portable EXE was launched natively (WebView2 inspection showed the bundled DILI Agent UI, `/api/health` ok, clean close, no orphan processes). The existing smoke checks only window title and health, so UI rendering is not automated; the owner-approved waivers were populated native analysis, clean-host WebView2, and local MSI install (needs elevation; hosted MSI lifecycle and v3.5.0 upgrade gates passed). The [v3.5.0 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.5.0) remains documented below.

## Published release: v3.6.0 (minor, historical)

The public [v3.6.0 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.6.0) is a minor release. Tag v3.6.0 resolves to source commit `b487b98465a799f9ae1a7772fc28cb08355451f9` (`main` and `develop`). Prepare run [41637519430](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/41637519430) and the approved publish run [41684111486](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/41684111486) succeeded. An earlier prepare run failed only at the LiveProvider gate because the test used the retired `deepseek-v4-flash` id (HTTP 400); the test now uses `deepseek-v4.1-flash`. Published assets were downloaded and their digests match the candidate receipt.

| Published artifact | SHA-256 |
|---|---|
| DILIGENT-v3.6.0-windows-x64-portable.exe | c8732936bb5bf2fd8fd7b17ed56ea91f6d92656d4f17154c2d8437cf0bdaa9a1 |
| DILIGENT-v3.6.0-windows-x64.msi | 1583e9b081592b8f4d720cfc96aa1f16d0d3b6d7bbab0035b2ec4f8e5e169c7e |
| DILIGENT-v3.6.0-windows-x64.sha256 | b566bb2f3bf1efa95ae60d1a625d1d477806d834eb57245280d63e2bfac24ffc |

Binaries are unsigned. Local validation of the exact candidate on Windows 11 included portable smoke with a deep path, a 13-check UI run against an isolated `LOCALAPPDATA` (styled UI, route reload, draft persistence across reload and restart, clean close), and an elevated MSI lifecycle with in-place upgrade from the published v3.5.1 MSI (sessions, versions and settings preserved, migration head verified), uninstall, and reinstall. The local release validation also recorded 1034 backend unit and persistence tests passed with 26 PostgreSQL parameterizations skipped, 194 frontend tests passed, the Angular production build passed, and 63 Windows Full browser tests passed. Seven README screenshots were captured from a running build with fictional data; the Knowledge screenshot used a small fixture rather than a full terminology import. Markdown links were checked in 42 tracked files with no broken links. The owner waived a clean-host WebView2 test and a populated native analysis.

## Published release: v3.4.0 (historical)

The public [v3.4.0 release](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/releases/tag/v3.4.0) was published on 2026-10-18 from tag commit `d4efa5e0bccfa552c80a5edeff2168bfaa718639`. Hosted prepare run [39109627873](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/39109627873) and approved publish run [39125173765](https://github.com/CTCycle/DILIGENT-Clinical-Copilot/actions/runs/39125173765) passed. The published portable EXE digest was `702f8df1ff1520fe3a43aafc8cfbc589c10a9502cdf2eb2d0264d78a049acd26`; the MSI digest was `3587f93c019e9983e11a5b54955d88e747d0dfbc08b3d369e0447d12e502243d`. Downloaded bytes matched the published assets.

The hosted prepare gates passed 864 backend tests, 53 browser tests, Angular/Vitest and production build, PostgreSQL persistence, LiveProvider E2E, dependency/security checks, portable/deep-path smoke, and MSI install, launch, upgrade, uninstall, and reinstall. On one Windows 11 host, an isolated synthetic DILI assessment persisted and exported a review-required report; a missing visit date blocked session/job creation; settings, sessions, versions, and timelines survived restart; and RAG cited two indexed documents while skipping a byte-identical duplicate. The local qwen3.5:9b timeline request timed out twice and saved a deterministic, source-backed fallback. The binaries were unsigned, and clean-host WebView2 compatibility was waived because only one Windows machine was available. This release evidence does not establish clinical validity or clean-host compatibility.

## Packaging architecture

The Windows desktop application uses a Tauri 2 shell under `app/desktop/src-tauri`. The build creates the Angular production bundle, stages the SPA and startup splash as Tauri frontend assets, freezes the API backend with PyInstaller, verifies the frozen service against an isolated SQLite database, places the backend and required catalogs into an allowlisted deterministic runtime archive, and embeds that archive in the portable executable and optional MSI. The backend archive excludes `app/client/dist/browser`; Tauri owns the frontend files and resolves client-side routes to its bundled `index.html`.

The packaged runtime excludes source, tests, documentation, credentials, .env files, databases, logs, models, vectors, documents, caches, and development runtimes. The shell uses the system WebView2 runtime. The MSI can include an offline WebView2 installer when built with the offline option.

## Runtime and user data

At launch, the shell shows the bundled startup splash, verifies and extracts the embedded backend runtime beneath:

~~~text
%LOCALAPPDATA%\DILIGENT\rt\<version>\<payload-id>
~~~

It starts the backend on a random localhost port, waits for the ready file and health response, then loads the bundled Angular interface from Tauri's local origin. The shell passes the API origin and one-time session token to the frontend; API requests include `X-DILIGENT-Desktop-Session`. The backend accepts CORS only from `http://tauri.localhost` and keeps the API bound to loopback. The backend is attached to a Windows Job Object and is asked to shut down cooperatively when the shell exits, with a bounded process termination fallback recorded in the backend log.

The shell starts the backend through the `\\?\` extended-length form of its executable path, because without the prefix Windows refuses a library whose full path nears 260 characters, whether or not long paths are enabled. The prefix does not cover everything: the backend's working directory, and GPU driver libraries loaded into the backend (NVIDIA's `nvdlistx.dll` aborts the process when the executable path exceeds 260 characters), stay bound by the limit. `<payload-id>` is therefore only the first 16 characters of the payload SHA-256; the extraction marker records the full digest. The release smoke's deep-path run uses a 190-character `LOCALAPPDATA`.

The shell hands the one-time bootstrap URL to the SPA once. The SPA then keeps the loopback API origin and session token in the window's `sessionStorage`, so a full page reload (for example F5 on `/clinical-sessions`) continues to call the loopback API instead of the Tauri origin. The packaged CSP disables Tauri's nonce rewriting for `style-src` only (`dangerousDisableAssetCspModification`), because Angular injects component styles at runtime, and the production Angular build does not inline critical CSS because its `onload` handler is blocked by the CSP; without both, the packaged UI renders unstyled. The backend's packaged CORS allow-list covers every request header the client sends, including `Cache-Control` and `Pragma` on no-cache reads.

Starting with v3.7.0, Windows releases the extraction lock when the process exits. Each launch hashes every extracted file against the manifest embedded in the executable (a startup cost proportional to the runtime size) and rebuilds the runtime cache if validation fails. The MSI blocks downgrades to protect data migrated by newer versions.

Local candidate validation on 2026-11-07 confirmed recovery after closing the window during extraction, repair of a same-length cache change, and removal of an unlisted DLL. The portable passed the normal and deep-path smoke. Two independent frozen runtime builds produced the same SHA-256. The MSI downgrade guard was verified in its launch table. Elevated installation and upgrade testing remain part of release acceptance.

Mutable settings, the SQLite database, logs, embedding cache, source catalogs, and application state live beneath:

~~~text
%LOCALAPPDATA%\DILIGENT\data
~~~

Removing a package or MSI does not remove this user data. Versioned, hash-addressed runtimes can coexist during upgrades.

## Desktop dialogs

The bundled Tauri surface uses the native operating-system directory picker for path-only RAG folder selection. Its local-window capability grants the dialog plugin's directory picker and does not grant general filesystem or shell access to remote content.

Clinical-session attachments and patient profile images use normal HTML file inputs because those workflows require browser File objects. In non-Tauri source mode, the local backend provides directory navigation for RAG selection and returns the canonical path used by vectorization.

## Build

Build on Windows x64 with Rust/Cargo, the Windows C++ build tools, network access for dependencies and the WebView2 bootstrapper, and the repository launcher for pinned runtimes. Set the version to the synchronized source manifest version:

~~~powershell
.\setup_and_maintenance.ps1 -Action BuildDesktopRelease -Version 3.9.0 -DesktopTarget All
~~~

Use `-DesktopTarget Portable` or `-DesktopTarget Msi` to build one artifact. `-OfflineWebView2` applies only to MSI builds. Release builds require a clean worktree unless `-AllowDirtyTree` is supplied intentionally and recorded.

The portable EXE, MSI, and SHA-256 manifest are written under `release/`. Launcher option 7 builds artifacts; option 8 removes selected release artifacts. Intermediate build output and local validation captures are temporary and are removed after their durable conclusions are recorded here.

The desktop bundle includes the project license notice and the Angular dependency notices. The frozen backend uses the source commit timestamp and a fixed Python hash seed. Publication promotes the exact prepared artifacts by checksum. WiX generates installer identities when bundling, so each MSI build has its own checksum.

### Local packaged smoke

For a local portable startup check, verify the EXE against its SHA-256 manifest, open it, and confirm the DILIGENT interface appears. Reload a client-side route such as `/clinical-sessions`, confirm the bundled CSS/JavaScript load, and check `%LOCALAPPDATA%\DILIGENT\data\state\desktop-backend-ready.json` plus `/api/health` on its recorded port. Confirm the frontend can access a protected API after bootstrap, then close the window and verify the backend PID exits and its port closes. The backend log is `%LOCALAPPDATA%\DILIGENT\data\cache\logs\desktop-backend.log`. `app/desktop/build/smoke_release.ps1` automates launch, extraction, backend health, the unauthenticated 401 boundary, exact-origin CORS, and close/port release against an isolated `LOCALAPPDATA`, but it does not render the UI. For UI-level evidence, launch the executable with an isolated `LOCALAPPDATA` and `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=<port>`, attach Playwright over CDP, and check computed styles, an in-app draft save, a settings change that survives a full reload, and `Network` preflight statuses. Release builds require `rustc 1.95.0`; install it side by side with `rustup toolchain install 1.95.0 --profile minimal` and set `RUSTUP_TOOLCHAIN=1.95.0` for the build process. Each desktop build runs `uv sync --locked` without test extras, so run `uv sync --locked --all-extras` again before Playwright or pytest. This smoke does not replace the hosted MSI lifecycle, provider E2E, native operator acceptance, or publication readback.

## Prepare and publish

The release workflow is .github/workflows/release.yml. It is manually dispatched with mode=prepare or mode=publish; pushing a tag alone does not publish a release.

Preparation runs the required backend quality and migration checks, SQLite/PostgreSQL persistence, frontend tests/build, the Windows Full browser harness, the LiveProvider lane, dependency audits, artifact checks, portable/deep-path smoke, the MSI install/launch/uninstall/reinstall lifecycle, and a populated MSI upgrade from the pinned published package. The hosted v3.6.0 workflow used v3.5.0. The v3.7.0 workflow used v3.6.0, the v3.7.1 workflow used v3.7.0, the v3.8.0 workflow used v3.7.1, the v3.8.1 workflow used v3.8.0, and the v3.9.0 workflow uses v3.8.1. The upgrade fixture verifies sessions, versions, and settings at the current migration head. Preparation produces checksums and an immutable candidate receipt. Candidate workflow artifacts expire after 30 days; an expired candidate must be prepared and accepted again. Populated databases without a revision and databases with unknown or divergent revisions remain unsupported and are rejected without stamping.

Keep OPENCODE_GO_API_KEY in the GitHub secret store for LiveProvider E2E. Never put it in local evidence or logs.

Before publication, complete the protected desktop-release review with the exact candidate hashes and native operator evidence. Configure the environment to require a reviewer, restrict publishing to main, and disallow administrator bypass. Record unavailable checks as explicit waivers, not passes. Publication verifies the successful prepare run, exact source SHA, required gates, immutable receipt and hashes, signing state, synchronized main/develop refs, and absence of an existing tag or release. After approval it promotes the same candidate without rebuilding, creates the tag and draft release, uploads the unchanged assets, downloads them for hash and launch readback, then publishes and verifies the external release metadata. API errors do not prove that a tag or release is absent.

Signing state must be explicit for every release. The v3.4.0 release was intentionally unsigned and says so in the public notes. Do not infer the signing state of a later candidate from this release.

## Release evidence

The release record above retains release identity, hosted gates, native acceptance, waivers, and known release issues; up to v3.7.0 it also kept exact artifact hashes and run IDs. From v3.7.1 the record is committed before preparation so that publication leaves the tag, `main`, and `develop` on one commit, and the exact hashes, run IDs, download readback, and local acceptance of the candidate are written to the GitHub release notes after publication. Do not push a post-publication documentation commit; record anything learned during publication in the next release. Hosted workflow artifacts provide run-level logs and expire after 30 days. Local logs, screenshots, databases, and build output are temporary and are removed after any durable release conclusion is added here.

## Cleanup

~~~powershell
.\setup_and_maintenance.ps1 -Action RemoveDesktopRelease -Version 3.4.0
.\setup_and_maintenance.ps1 -Action RemoveDesktopRelease -AllDesktopReleases
~~~

These commands remove repository release artifacts and generated desktop build state only. They do not uninstall an MSI, stop a running application, or touch user data beneath %LOCALAPPDATA%\DILIGENT\data.
