# SPDX-License-Identifier: Apache-2.0
"""A prepared T1 runtime can be read by the user the verifier runs as.

The image build runs prepare as root. verify-action's shim then runs the container
as the host uid, which does not own those files. ``pins.fetch`` writes downloads
with ``tempfile.mkstemp`` (mode 0600). A file left at that mode is unreadable to
the container user.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from lpl_t1 import runtime


def _let_others_traverse(path: Path) -> None:
    current = path
    while current != current.parent:
        mode = current.stat().st_mode
        if mode & 0o001 == 0:
            current.chmod(mode | 0o755)
        current = current.parent


def test_prepare_makes_pinned_files_readable_by_another_user(tmp_path, monkeypatch):
    bundle = tmp_path / "installed" / "_runtime_data"
    bundle.mkdir(parents=True)
    (bundle / "pins.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "_BUNDLED_ROOT", bundle)
    root = tmp_path / "runtime"
    hidden = root / ".cache" / "playground" / "robot.xml"
    _let_others_traverse(tmp_path)

    def fetch(path):
        hidden.parent.mkdir(parents=True)
        descriptor, name = tempfile.mkstemp(prefix=".robot.xml.", suffix=".part", dir=hidden.parent)
        os.close(descriptor)
        temporary = Path(name)
        temporary.write_bytes(b"<mujoco/>")
        temporary.replace(hidden)
        hidden.parent.chmod(0o700)
        assert hidden.stat().st_mode & 0o077 == 0
        return [hidden]

    monkeypatch.setattr("lpl_t1.pins.fetch", fetch)
    runtime.prepare(root, fetch=True)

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
    assert read.stdout == b"<mujoco/>"
