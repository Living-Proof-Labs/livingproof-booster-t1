# SPDX-License-Identifier: Apache-2.0
"""Wheel runtime preparation copies the bundled release and materializes assets offline."""

import hashlib
import json

import pytest

from lpl_t1 import ROOT, _runtime_root, runtime


def _entry(body: bytes) -> dict[str, object]:
    return {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}


@pytest.fixture
def installed_data(tmp_path, monkeypatch):
    root = tmp_path / "installed" / "_runtime_data"
    assets = tmp_path / "installed" / "_assets"
    (root / "configurations").mkdir(parents=True)
    (root / "robot.json").write_text('{"id":"booster-t1"}\n', encoding="utf-8")
    (root / "configurations" / "playground.json").write_text(
        '{"name":"playground"}\n', encoding="utf-8"
    )
    payloads = {
        "playground": ("model.xml", b"<mujoco/>"),
        "menagerie": ("mesh.stl", b"mesh-bytes"),
        "booster_gym": ("T1.pt", b"pt-bytes"),
    }
    groups = {}
    for group_name, (filename, body) in payloads.items():
        groups[group_name] = {
            "dest": f".cache/{group_name}",
            "files": {filename: _entry(body)},
        }
        asset_path = assets / group_name / filename
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        asset_path.write_bytes(body)
    (root / "pins.json").write_text(json.dumps({"groups": groups}) + "\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "_BUNDLED_ROOT", root)
    monkeypatch.setattr(runtime, "BUNDLED_ASSETS", assets)
    yield root


def test_source_checkout_does_not_relocate(tmp_path):
    assert _runtime_root(tmp_path / "absent", ROOT, str(tmp_path)) == ROOT
    assert (ROOT / "pyproject.toml").is_file()


def test_prepare_copies_exact_first_party_data_to_a_new_runtime(installed_data, tmp_path):
    destination = tmp_path / "prepared"
    assert runtime.prepare(destination) == destination
    assert _runtime_root(installed_data, ROOT, None) == installed_data
    assert _runtime_root(installed_data, ROOT, str(destination)) == destination.resolve()
    for path in installed_data.rglob("*"):
        if path.is_file():
            assert (
                destination / path.relative_to(installed_data)
            ).read_bytes() == path.read_bytes()
    assert (destination / ".cache" / "playground" / "model.xml").read_bytes() == b"<mujoco/>"
    assert (destination / ".cache" / "menagerie" / "mesh.stl").read_bytes() == b"mesh-bytes"
    assert (destination / ".cache" / "booster_gym" / "T1.pt").read_bytes() == b"pt-bytes"
    assert destination.stat().st_mode & 0o200
    with pytest.raises(FileExistsError):
        runtime.prepare(destination)


def test_relocated_runtime_refuses_mismatched_release_data(installed_data, tmp_path):
    root = runtime.prepare(tmp_path / "prepared")
    (root / "robot.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="robot.json does not match the installed T1 release"):
        _runtime_root(installed_data, ROOT, str(root))


def test_prepare_accepts_deprecated_fetch_and_group_flags_offline(installed_data, tmp_path):
    without_flag = runtime.prepare(tmp_path / "without-fetch")
    with_flag = runtime.prepare(tmp_path / "with-fetch", fetch=True)
    with_groups = runtime.prepare(
        tmp_path / "with-groups", fetch=True, groups=["menagerie", "playground"]
    )
    for destination in (without_flag, with_flag, with_groups):
        assert (destination / ".cache" / "playground" / "model.xml").read_bytes() == b"<mujoco/>"
        assert (destination / ".cache" / "menagerie" / "mesh.stl").read_bytes() == b"mesh-bytes"
        assert (destination / ".cache" / "booster_gym" / "T1.pt").read_bytes() == b"pt-bytes"

    missing_dest = tmp_path / "missing"
    with pytest.raises(ValueError, match="Unknown pin group"):
        runtime.prepare(missing_dest, fetch=True, groups=["not-a-group"])
    assert not missing_dest.exists()

    with pytest.raises(SystemExit) as exc:
        runtime.main([str(tmp_path / "bad-cli"), "--group", "playground"])
    assert exc.value.code == 2


def test_prepare_refuses_an_installed_directory(installed_data, tmp_path):
    output = installed_data / "unexpected"
    with pytest.raises(ValueError, match="outside the installed package and site-packages"):
        runtime.prepare(output)
    assert not output.exists()
