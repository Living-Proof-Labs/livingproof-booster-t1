# SPDX-License-Identifier: Apache-2.0
"""A prepared T1 runtime can be read by the user the verifier runs as.

The image build runs prepare as root. verify-action's shim then runs the container
as the host uid, which does not own those files. Materialized assets are created
with ``tempfile.mkstemp`` (mode 0600); leaving them at that mode would make them
unreadable to the container user.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from lpl_t1 import runtime


def _let_others_traverse(path: Path) -> None:
    current = path
    while current != current.parent:
        mode = current.stat().st_mode
        if mode & 0o001 == 0:
            current.chmod(mode | 0o755)
        current = current.parent


def test_prepare_makes_pinned_files_readable_by_another_user(tmp_path, monkeypatch):
    body = b"<mujoco/>"
    digest = hashlib.sha256(body).hexdigest()
    pins_doc = {
        "groups": {
            "playground": {
                "dest": ".cache/playground",
                "files": {"robot.xml": {"sha256": digest, "bytes": len(body)}},
            }
        }
    }
    bundle = tmp_path / "installed" / "_runtime_data"
    bundle.mkdir(parents=True)
    (bundle / "pins.json").write_text(json.dumps(pins_doc), encoding="utf-8")
    assets = tmp_path / "installed" / "_assets"
    source = assets / "playground" / "robot.xml"
    source.parent.mkdir(parents=True)
    source.write_bytes(body)
    source.chmod(0o600)
    source.parent.chmod(0o700)
    monkeypatch.setattr(runtime, "_BUNDLED_ROOT", bundle)
    monkeypatch.setattr(runtime, "BUNDLED_ASSETS", assets)
    root = tmp_path / "runtime"
    hidden = root / ".cache" / "playground" / "robot.xml"
    _let_others_traverse(tmp_path)

    try:
        runtime.prepare(root)
    finally:
        source.parent.chmod(0o755)
        source.chmod(0o644)

    assert hidden.read_bytes() == body
    assert hidden.stat().st_mode & 0o044 == 0o044
    assert hidden.parent.stat().st_mode & 0o005 == 0o005
    if shutil.which("sudo") is None:
        return
    probe = subprocess.run(["sudo", "-n", "-u", "nobody", "true"], capture_output=True, check=False)
    if probe.returncode != 0:
        return
    read = subprocess.run(
        ["sudo", "-n", "-u", "nobody", "cat", str(hidden)],
        capture_output=True,
        check=False,
    )
    assert read.returncode == 0, read.stderr
    assert read.stdout == body
