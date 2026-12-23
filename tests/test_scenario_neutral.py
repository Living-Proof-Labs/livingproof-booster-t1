# SPDX-License-Identifier: Apache-2.0
"""This robot package does not select a world or a scenario.

Names of scenarios and worlds may appear only in legacy evidence readers.
This repository stores no recorded evidence, so that allowlist is empty and
no reader is kept. The search pattern itself lives in this file.
"""

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# This file names the strings it forbids. Every other path is scanned.
GUARD = Path(__file__).resolve()
# Readers of evidence already recorded in this repo would be listed here.
LEGACY_EVIDENCE = ()
# The robot manifest declares supported scenario ids. It does not select a run.
# tests/test_supported_scenarios.py locks that list.
DECLARED_SUPPORT = (
    "manifest.json",
    "tests/test_supported_scenarios.py",
    # The verify job's trial document names the world. The provider does not.
    "tests/test_verify_job.py",
    # Packaged scenario verification configs and manual workflow test (#246).
    "tests/test_scenarios_workflow.py",
)
SKIP_DIRS = {
    ".git",
    ".cache",
    ".venv",
    "artifacts",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".zensical-cache",
    "downloads",
}
# Split so this file does not itself contain the forbidden names.
NAMES = re.compile("hall" + "way" + "|" + "cor" + "ner", re.IGNORECASE)
SELECTION_KEYS = {"world", "scenario"}


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _skipped(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)


def _text_files():
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or _skipped(path) or path.resolve() == GUARD:
            continue
        if path.suffix.lower() in {".mcap", ".stl", ".png", ".jpg", ".pyc", ".whl"}:
            continue
        yield path


def _keys(value, found: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                found.add(key)
            _keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _keys(item, found)


def test_scenario_and_world_names_stay_in_legacy_evidence():
    assert LEGACY_EVIDENCE == ()
    offenders = []
    for path in _text_files():
        rel = _rel(path)
        if rel in LEGACY_EVIDENCE or rel in DECLARED_SUPPORT:
            continue
        # verifier/ is the trial the verify job runs, checked by tests/test_verify_job.py.
        if rel.startswith("verifier/"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeError:
            continue
        if NAMES.search(path.name) or NAMES.search(text):
            offenders.append(rel)
    assert offenders == []


def test_pins_locks_and_runner_do_not_select_a_world_or_scenario():
    pins = json.loads((ROOT / "pins.json").read_text())
    keys = set()
    _keys(pins, keys)
    assert SELECTION_KEYS.isdisjoint(keys)
    assert "worlds" not in pins["groups"]
    for group in pins["groups"].values():
        for path in group.get("files", {}):
            assert not path.startswith("worlds/")
            assert "/scenarios/" not in path
    assert not (ROOT / "verification.lock.json").exists()
    runner = json.loads((ROOT / "runner.json").read_text())
    runner_keys = set()
    _keys(runner, runner_keys)
    assert SELECTION_KEYS.isdisjoint(runner_keys)
    for path in _text_files():
        if "lock" not in path.name or path.suffix != ".json":
            continue
        lock_keys = set()
        _keys(json.loads(path.read_text(encoding="utf-8")), lock_keys)
        assert SELECTION_KEYS.isdisjoint(lock_keys), _rel(path)


def test_workflows_have_no_world_or_scenario_inputs():
    workflow_dir = ROOT / ".github" / "workflows"
    workflows = sorted(workflow_dir.glob("*.yml"))
    assert workflows
    for path in workflows:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if path.name == "scenarios.yml":
            triggers = document.get("on", document.get(True))
            assert set(triggers) == {"workflow_dispatch"}
            assert set(triggers["workflow_dispatch"]["inputs"]) == {"scenario"}
            assert set(document["jobs"]["plan"]["outputs"]) == {
                "scenarios",
                "source_sha",
                "pr_number",
            }
            assert set(document["jobs"]["verify"]["strategy"]["matrix"]) == {"scenario"}
            keys = set()
            _keys(document, keys)
            assert "world" not in keys and "worlds" not in keys
            for job in (document.get("jobs") or {}).values():
                assert "with" not in job or SELECTION_KEYS.isdisjoint(job["with"])
                uses = job.get("uses", "")
                assert isinstance(uses, str)
                assert not NAMES.search(uses)
            continue
        keys = set()
        _keys(document, keys)
        assert SELECTION_KEYS.isdisjoint(keys), path.name
        for job in (document.get("jobs") or {}).values():
            assert "with" not in job or SELECTION_KEYS.isdisjoint(job["with"])
            uses = job.get("uses", "")
            assert isinstance(uses, str)
            assert not NAMES.search(uses)


def test_test_workflow_runs_on_pull_request():
    """CI runs the suite and ruff on pull requests, on both native runners."""
    path = ROOT / ".github" / "workflows" / "test.yml"
    docs = (ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    document = yaml.safe_load(text)
    trigger = document.get("on", document.get(True))
    assert "pull_request" in trigger
    assert trigger["push"]["branches"] == ["main"]
    assert document["permissions"] == {"contents": "read"}
    assert "secrets" not in text
    assert "deploy-pages" not in text
    # The verify job uploads one results folder. No other upload step.
    assert text.count("uses: actions/upload-artifact@") == 1
    job = document["jobs"]["test"]
    assert "permissions" not in job
    assert job["strategy"]["matrix"]["os"] == ["ubuntu-24.04", "ubuntu-24.04-arm"]
    checkout = "actions/checkout@11d5960a326750d5838078e36cf38b85af677262"
    assert checkout in docs and checkout in text
    assert "uv run --no-sync ruff check ." in text
    assert "uv run --no-sync ruff format --check ." in text
    assert "uv run --no-sync pytest tests" in text


def test_package_does_not_load_a_world_or_wrap_a_scenario():
    package = ROOT / "src" / "lpl_t1"
    names = sorted(p.name for p in package.glob("*.py"))
    assert "scenario.py" not in names
    assert "evidence.py" not in names
    assert "walk.py" not in names
    text = "\n".join((package / name).read_text(encoding="utf-8") for name in names)
    for call in ("load_world", "add_world"):
        assert call not in text
    taskfile = (ROOT / "Taskfile.yml").read_text(encoding="utf-8")
    assert "\n  repin:" not in taskfile
    assert "\n  repin:check:" not in taskfile
    assert not (ROOT / "tools" / "repin.py").exists()
