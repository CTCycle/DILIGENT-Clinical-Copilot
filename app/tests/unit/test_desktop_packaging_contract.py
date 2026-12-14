# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import hashlib
import json
import runpy
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


###############################################################################
def test_desktop_runtime_archive_excludes_frontend_assets() -> None:
    payload = json.loads(
        (ROOT / "app/desktop/build/runtime_payload.json").read_text(encoding="utf-8")
    )
    sources = {entry["source"] for entry in payload["entries"]}
    assert not any(source.startswith("app/client/dist") for source in sources)


###############################################################################
def test_runtime_archive_validator_rejects_bundled_frontend(tmp_path: Path) -> None:
    script = ROOT / "app/desktop/build/validate_runtime_archive.py"
    validator = runpy.run_path(str(script))
    member = "app/client/dist/browser/index.html"
    payload = b"<html></html>"
    manifest = {
        "release_version": "1.0.0",
        "files": [
            {
                "path": member,
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    archive_path = tmp_path / "runtime.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(member, payload)
        archive.writestr("runtime-manifest.json", json.dumps(manifest))

    with pytest.raises(RuntimeError, match="frontend assets must be packaged"):
        validator["validate_archive"](str(archive_path), "1.0.0")


###############################################################################
def test_packaged_csp_keeps_runtime_component_styles_and_avoids_inline_handlers() -> None:
    # Tauri's nonce injection would make WebView2 ignore 'unsafe-inline' and block
    # Angular's runtime <style> tags; critical-CSS inlining adds an inline onload
    # handler that the packaged CSP also blocks, leaving the UI unstyled.
    configuration = json.loads(
        (ROOT / "app/desktop/src-tauri/tauri.conf.json").read_text(encoding="utf-8")
    )
    angular = json.loads(
        (ROOT / "app/client/angular.json").read_text(encoding="utf-8")
    )
    production = angular["projects"]["diligent-client"]["architect"]["build"][
        "configurations"
    ]["production"]

    assert configuration["app"]["security"]["dangerousDisableAssetCspModification"] == [
        "style-src"
    ]
    assert production["optimization"]["styles"]["inlineCritical"] is False
