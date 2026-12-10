# SPDX-License-Identifier: Apache-2.0
"""Wheel runtime preparation copies the bundled release and can fetch selected groups."""

from pathlib import Path

import pytest

from lpl_t1 import ROOT, _runtime_root, runtime


@pytest.fixture
def installed_data(tmp_path, monkeypatch):
    root = tmp_path / "installed" / "_runtime_data"
    (root / "configurations").mkdir(parents=True)
    (root / "robot.json").write_text('{"id":"booster-t1"}\n', encoding="utf-8")
    (root / "configurations" / "playground.json").write_text(
        '{"name":"playground"}\n', encoding="utf-8"
    )
    (root / "pins.json").write_text(
        '{"groups":{"playground":{"dest":".cache/playground","files":{"model.xml":{}}},'
        '"menagerie":{"dest":".cache/menagerie","files":{"mesh.stl":{}}},'
        '"booster_gym":{"dest":".cache/booster_gym","files":{"T1.pt":{}}}}}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(runtime, "_BUNDLED_ROOT", root)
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
    assert destination.stat().st_mode & 0o200
    with pytest.raises(FileExistsError):
        runtime.prepare(destination)


def test_relocated_runtime_refuses_mismatched_release_data(installed_data, tmp_path):
    root = runtime.prepare(tmp_path / "prepared")
    (root / "robot.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="robot.json does not match the installed T1 release"):
        _runtime_root(installed_data, ROOT, str(root))


def test_prepare_only_requests_pins_when_explicitly_enabled(installed_data, monkeypatch, tmp_path):
    from lpl_t1 import pins

    fetched: list[Path] = []
    monkeypatch.setattr(pins, "fetch", fetched.append)
    runtime.prepare(tmp_path / "without-fetch")
    destination = runtime.prepare(tmp_path / "with-fetch", fetch=True)
    assert fetched == [destination]


def test_fetch_can_limit_itself_to_named_groups(installed_data, monkeypatch, tmp_path):
    from lpl_t1 import pins

    seen: list[list[str]] = []

    def fetch(root):
        seen.append(sorted(pins.load_pins(root)["groups"]))
        return []

    monkeypatch.setattr(pins, "fetch", fetch)
    runtime.prepare(tmp_path / "some", fetch=True, groups=["menagerie", "playground"])
    assert seen == [["menagerie", "playground"]]
    with pytest.raises(ValueError, match="Unknown pin group"):
        runtime.prepare(tmp_path / "missing", fetch=True, groups=["not-a-group"])


def test_prepare_refuses_an_installed_directory(installed_data, tmp_path):
    output = installed_data / "unexpected"
    with pytest.raises(ValueError, match="outside the installed package and site-packages"):
        runtime.prepare(output)
    assert not output.exists()
