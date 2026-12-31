# SPDX-License-Identifier: Apache-2.0
"""The robot package registers ``t1`` and configurations.

The package does not carry a verification lock, a repin task, or a scenario
evidence entry point. The repository records its trial separately in CI.
The legacy MuJoCo adapter is not the entry point.
"""

import importlib.util
import json
import tomllib
from pathlib import Path

import pytest
import yaml

import lpl_t1
from lpl_t1 import ROOT
from lpl_t1.robot import T1Robot


def test_declared_provider_is_the_t1_entry_point():
    """The robot loads by name. There is no legacy adapter table."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["entry-points"]["livingproof.robots"] == {
        "t1": "lpl_t1.robot:make_robot"
    }
    assert "livingproof" not in pyproject.get("tool", {})
    assert importlib.util.find_spec("lpl_t1.adapter") is None


def test_configurations_match_the_published_profiles():
    robot = json.loads((ROOT / "robot.json").read_text())
    assert robot["id"] == "booster-t1"
    assert [c["name"] for c in robot["configurations"]] == ["stock", "playground"]
    assert robot["default_configuration"] == "stock"
    for entry in robot["configurations"]:
        profile = json.loads((ROOT / entry["path"]).read_text())
        assert profile["name"] == entry["name"]
        assert profile["robot"] == robot["id"]
        assert profile["version"] == "1.0.0"
        assert profile["format"] == "livingproof-configuration-profile/0.1"


def test_there_is_no_verification_lock_or_evidence_entry_point():
    assert not (ROOT / "verification.lock.json").exists()
    assert not (ROOT / "tools/repin.py").exists() and not (ROOT / "tools/pr_comment.py").exists()
    assert not (ROOT / "src/lpl_t1/scenario.py").exists()
    assert not (ROOT / "src/lpl_t1/evidence.py").exists()
    assert importlib.util.find_spec("lpl_t1.evidence") is None
    assert importlib.util.find_spec("lpl_t1.scenario") is None


def _assert_workflow_inputs_are_delivery_only(workflows):
    assert set(workflows) == {
        "docs.yml",
        "manual-previews.yml",
        "scenarios.yml",
        "test.yml",
        "release.yml",
        "dispatch-pypi.yml",
        "publish-pypi.yml",
    }
    for name, text in workflows.items():
        document = yaml.safe_load(text)
        triggers = document.get("on", document.get(True))
        if name == "scenarios.yml":
            assert set(triggers) == {"workflow_dispatch"}
            inputs = triggers["workflow_dispatch"]["inputs"]
            assert set(inputs) == {"scenario"}
            scenario = inputs["scenario"]
            assert scenario["type"] == "string" and scenario["default"] == ""
            assert set(scenario) <= {"description", "type", "default", "required"}
            assert scenario.get("required", False) is False
            continue
        assert "pull-requests:" not in text
        if name == "publish-pypi.yml":
            assert set(triggers) == {"workflow_dispatch"}
            inputs = triggers["workflow_dispatch"]["inputs"]
            assert set(inputs) == {"release_tag", "source_sha", "release_run_id"}
            assert all(item["required"] and item["type"] == "string" for item in inputs.values())
            continue
        if name != "docs.yml":
            assert "workflow_call" not in triggers
            assert "workflow_dispatch" not in triggers
            continue
        # Reuse is confined to exact release identity, never a scenario/world
        # selection or a downstream integration/verification input.
        assert triggers["workflow_call"] == {
            "inputs": {
                **{
                    field: {"required": True, "type": "string"}
                    for field in ("release_tag", "release_version", "release_commit")
                },
                "test_run_id": {"required": False, "type": "string", "default": ""},
                "test_run_attempt": {"required": False, "type": "string", "default": ""},
            }
        }
        dispatch = triggers["workflow_dispatch"]
        assert set(dispatch) == {"inputs"}
        assert set(dispatch["inputs"]) == {"release_tag"}
        replay = dispatch["inputs"]["release_tag"]
        assert replay["type"] == "string" and replay["default"] == ""
        assert set(replay) <= {"description", "type", "default", "required"}
        assert replay.get("required", False) is False


def test_workflows_do_not_select_a_scenario():
    workflows = {path.name: path.read_text() for path in (ROOT / ".github/workflows").iterdir()}
    _assert_workflow_inputs_are_delivery_only(workflows)
    assert not (ROOT / "verification.lock.json").exists()
    assert not (ROOT / "tools/repin.py").exists() and not (ROOT / "tools/pr_comment.py").exists()
    assert not (ROOT / "src/lpl_t1/fetch.py").exists()


def test_robot_repository_does_no_grading():
    package = Path(lpl_t1.__file__).parent
    for name in ("clearance.py", "stats.py", "adapter.py", "evidence.py", "scenario.py"):
        assert not (package / name).exists(), name
    for name in ("evaluate", "grade", "compare", "interval", "world", "drive"):
        assert not hasattr(T1Robot, name), name
    for path in package.glob("*.py"):
        text = path.read_text()
        assert "def grade" not in text, path.name
        if path.name == "health.py":
            # The livingproof.health_adapters contract names the adapter method evaluate()
            # (livingproof-health docs/health-adapters.md). It reports advisory health items
            # and never a verdict.
            assert "PASS" not in text and "FAIL" not in text
            continue
        assert "def evaluate" not in text, path.name
    taskfile = (ROOT / "Taskfile.yml").read_text()
    for removed in (
        "repin",
        "repin:check",
        "setup",
        "fetch",
        "check",
        "test",
        "evidence",
        "reference",
        "profile:measure",
        "profile:stand",
        "profile:stand:playground",
        "reference:playground",
    ):
        assert f"\n  {removed}:\n" not in taskfile, removed


@pytest.mark.parametrize(
    ("filename", "trigger", "field"),
    [
        ("docs.yml", "workflow_call", "scenario"),
        ("docs.yml", "workflow_call", "world"),
        ("docs.yml", "workflow_call", "verifier"),
        ("docs.yml", "workflow_dispatch", "scenario"),
        ("docs.yml", "workflow_dispatch", "world"),
        ("release.yml", "workflow_call", "scenario"),
        ("test.yml", "workflow_call", "scenario"),
        ("test.yml", "workflow_dispatch", "scenario"),
    ],
)
def test_workflow_boundary_rejects_integration_inputs(filename, trigger, field):
    workflows = {path.name: path.read_text() for path in (ROOT / ".github/workflows").iterdir()}
    document = yaml.safe_load(workflows[filename])
    triggers = document.get("on", document.get(True))
    inputs = triggers.setdefault(trigger, {}).setdefault("inputs", {})
    inputs[field] = {"required": True, "type": "string"}
    workflows[filename] = yaml.safe_dump(document)
    with pytest.raises(AssertionError):
        _assert_workflow_inputs_are_delivery_only(workflows)
