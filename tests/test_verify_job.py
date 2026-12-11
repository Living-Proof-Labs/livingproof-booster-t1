# SPDX-License-Identifier: Apache-2.0
"""The ``verify`` job records a T1 run in MuJoCo through verify-action.

The job runs verify-action with the registered ``t1`` robot and the ``mujoco``
simulator, pinned by full SHA, uploads the results folder and gates on a recorded
run, not on its verdict. The trial names a world document and a duration. The
robot package does not import a simulator.
"""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/test.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")
# BaseLoader keeps `on` a string key and every scalar a string, as written.
DOC = yaml.load(TEXT, Loader=yaml.BaseLoader)
JOB = DOC["jobs"]["verify"]
STEPS = JOB["steps"]
ALLOWED_PERMISSIONS = {"contents": "read", "actions": "read"}


def _step(name_part):
    (step,) = [step for step in STEPS if name_part in step.get("name", "")]
    return step


def _verify_step():
    (step,) = [
        step
        for step in STEPS
        if step.get("uses", "").startswith("Living-Proof-Labs/verify-action@")
    ]
    return step


def test_the_job_runs_on_pull_requests_merge_groups_and_main():
    assert set(DOC["on"]) == {"pull_request", "merge_group", "push"}
    assert DOC["on"]["merge_group"]["types"] == ["checks_requested"]
    assert DOC["on"]["push"]["branches"] == ["main"]
    assert "if" not in JOB


def test_verify_action_is_pinned_by_full_sha_with_a_version_comment():
    uses = _verify_step()["uses"]
    assert re.fullmatch(r"Living-Proof-Labs/verify-action@[0-9a-f]{40}", uses)
    assert re.search(rf"uses: {re.escape(uses)} # v\d+\.\d+\.\d+$", TEXT, re.M)


# The runtime image the issue pins by digest. The tag is the release that digest was published for.
RUNTIME_IMAGE = (
    "ghcr.io/living-proof-labs/livingproof:5.0.0"
    "@sha256:aae292f3121d368f85d94419c6483379dd2b9921564883017e820007b2da24e7"
)
# World documents need this verifier. A higher floor still satisfies the guard.
VERIFIER_FLOOR = (11, 8, 0)
# Installed from the image and held there. The verifier install must not move them.
HELD_PACKAGES = ("livingproof-robot", "livingproof-sim", "livingproof-sim-mujoco")


def test_the_job_runs_in_the_pinned_image_by_index_digest():
    base = _step("Add the T1 robot to the pinned")["env"]["BASE_IMAGE"]
    assert re.fullmatch(
        r"ghcr\.io/living-proof-labs/livingproof:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", base
    )
    assert base == RUNTIME_IMAGE
    assert "container" not in JOB
    assert "pip install --no-deps --no-index" in _step("Add the T1 robot to the pinned")["run"]


def test_the_image_build_prepares_the_t1_runtime_inside_the_image(tmp_path):
    """The host shell must not expand the image runtime root.

    ``set -u`` on the host step fails if ``$LIVINGPROOF_BOOSTER_T1_ROOT`` is expanded
    there. The image shell expands it while creating ``.cache/t1-model``. The runtime
    command runs before that variable is set, because importing the package refuses a
    root that does not exist yet.
    """
    run = _step("Add the T1 robot to the pinned")["run"]
    script = "\n".join(line for line in run.splitlines() if not line.strip().startswith("docker "))
    env = {
        **os.environ,
        "BASE_IMAGE": _step("Add the T1 robot to the pinned")["env"]["BASE_IMAGE"],
        "IMAGE": "livingproof-t1-verify:test",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "github-output"),
    }
    env.pop("LIVINGPROOF_BOOSTER_T1_ROOT", None)
    (tmp_path / "t1-wheel").mkdir()
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    dockerfile = (tmp_path / "t1-wheel" / "Dockerfile").read_text(encoding="utf-8")
    prepare = "python -m lpl_t1.runtime /opt/livingproof-booster-t1 --fetch"
    assert prepare in dockerfile
    assert "--group playground" in dockerfile and "--group menagerie" in dockerfile
    assert "ENV LIVINGPROOF_BOOSTER_T1_ROOT=/opt/livingproof-booster-t1" in dockerfile
    assert dockerfile.index(prepare) < dockerfile.index("ENV LIVINGPROOF_BOOSTER_T1_ROOT")
    assert 'mkdir -p "$LIVINGPROOF_BOOSTER_T1_ROOT/.cache/t1-model"' in dockerfile
    assert 'chmod 1777 "$LIVINGPROOF_BOOSTER_T1_ROOT/.cache/t1-model"' in dockerfile
    assert env["BASE_IMAGE"] in dockerfile


def test_the_job_installs_a_verifier_new_enough_for_a_world_document():
    """A floor, not an exact pin. Robot and simulator packages stay at the image versions."""
    run = _step("Add the T1 robot to the pinned")["run"]
    floors = [
        tuple(int(part) for part in match)
        for match in re.findall(r"livingproof-verifier>=(\d+)\.(\d+)\.(\d+)", run)
    ]
    assert floors and all(floor >= VERIFIER_FLOOR for floor in floors)
    assert "livingproof-verifier==" not in run
    assert "--upgrade-strategy only-if-needed" in run
    assert "-c /tmp/keep-robot-sim.txt" in run
    for name in HELD_PACKAGES:
        assert re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", run), name


def test_the_job_keeps_the_verifier_below_12_until_run_integrity_reads_the_named_trial():
    """Verifier 12 records one named trial instead of trial counts (verifier PR 62).

    The released Run Integrity still needs ``trials.count``, so the job caps the
    verifier below 12 until unitree-g1#220 lifts the cap with the manifest change.
    """
    run = _step("Add the T1 robot to the pinned")["run"]
    specs = re.findall(r"livingproof-verifier[^'\s]*", run)
    assert specs
    for spec in specs:
        assert re.fullmatch(r"livingproof-verifier>=\d+\.\d+\.\d+,<12", spec), spec


def test_the_image_command_comes_from_the_pinned_shim_before_verify_action_runs():
    shim = _step("Put the image command first on PATH")
    assert re.fullmatch(
        r"Living-Proof-Labs/livingproof/\.github/actions/system-test@[0-9a-f]{40}", shim["uses"]
    )
    assert re.search(rf"uses: {re.escape(shim['uses'])} # v\d+\.\d+\.\d+$", TEXT, re.M)
    assert shim["with"]["step"] == "setup-shim"
    assert shim["with"]["image"] == "${{ steps.image.outputs.image }}"
    assert STEPS.index(shim) < STEPS.index(_verify_step())


def test_the_robot_is_t1_and_the_simulator_is_mujoco():
    with_ = _verify_step()["with"]
    assert with_["robot"] == "t1"
    assert with_["sim"] == "mujoco"
    assert "mock" not in json.dumps(JOB).lower().replace("--no-deps", "")


def test_the_job_asks_for_no_more_than_contents_and_actions_read():
    granted = JOB.get("permissions", {})
    assert set(granted.items()) <= set(ALLOWED_PERMISSIONS.items())
    assert DOC["permissions"] == {"contents": "read"}
    assert "pull-requests" not in json.dumps(JOB)
    assert "secrets" not in json.dumps(JOB) and "token" not in json.dumps(JOB).lower()


def test_the_results_folder_is_uploaded_for_14_days():
    step = _step("Upload the results folder")
    assert re.fullmatch(r"actions/upload-artifact@[0-9a-f]{40}", step["uses"])
    assert step["with"]["retention-days"] == "14"
    assert step["with"]["if-no-files-found"] == "error"
    assert step["with"]["path"] == _verify_step()["with"]["output"]


def test_the_config_names_the_t1_trial_duration_and_world_document():
    config_path = ROOT / _verify_step()["with"]["config"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["format"] == "livingproof-verifier-config/1.0.0"
    assert config["trial"]["name"] == "booster-t1-playground-mujoco-hallway"
    duration = config["trial"]["duration_s"]
    assert type(duration) in (int, float) and duration == 0.2
    manifest = config_path.parent / config["trial"]["evidence_manifest"]
    assert json.loads(manifest.read_text(encoding="utf-8"))["format"] == (
        "livingproof-hallway-evidence/2.0.0"
    )
    (evaluator,) = config["evaluators"]
    descriptor = json.loads((config_path.parent / evaluator["descriptor"]).read_text("utf-8"))
    assert descriptor["format"].startswith("livingproof-evaluator-implementation/")
    world = config["trial"]["world"]
    document = world["document"]
    assert document and not Path(document).is_absolute() and ".." not in Path(document).parts
    path = config_path.parent / document
    assert path.is_file(), path
    spec = json.loads(path.read_text(encoding="utf-8"))
    assert spec["id"] == "hallway-open"
    assert isinstance(spec.get("content_version"), str) and spec["content_version"]
    assert isinstance(spec.get("geometry"), list) and spec["geometry"]
    assert world["id"] == spec["id"]
    assert world["version"] == spec["content_version"]
    # Byte-for-byte the G1 repository's hallway-open document (livingproof-unitree-g1 v3.2.0).
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "d60bb8aa6a72c8403fb6674cc9d803962c1484bc3e163527988e8c57ccec775c"
    )


_HALLWAY_EVIDENCE_PREFIX = "livingproof-hallway-evidence/"
_SKIP_TREE = {".git", ".venv", ".cache", "artifacts", "dist", "__pycache__", "node_modules"}


def _nested_hallway_evidence(node):
    found = []
    if isinstance(node, dict):
        fmt = node.get("format")
        if isinstance(fmt, str) and fmt.startswith(_HALLWAY_EVIDENCE_PREFIX):
            found.append(node)
        for value in node.values():
            found.extend(_nested_hallway_evidence(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_nested_hallway_evidence(item))
    return found


def _hallway_evidence_documents():
    """Hallway-evidence documents in the tree, including one nested in a report."""
    documents = {}
    for path in ROOT.rglob("*.json"):
        if any(part in _SKIP_TREE for part in path.relative_to(ROOT).parts):
            continue
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        found = _nested_hallway_evidence(parsed)
        if found:
            documents[path.resolve()] = found
    return documents


def _assert_no_repeat_count(document, where):
    plan = document.get("plan")
    if isinstance(plan, dict):
        plan_trials = plan.get("trials")
        if isinstance(plan_trials, dict):
            assert "count" not in plan_trials, f"{where} plan.trials.count"
    trials = document.get("trials")
    if isinstance(trials, dict):
        assert "count" not in trials, f"{where} trials.count"
        assert "results" not in trials, f"{where} trials.results"


def test_restoring_a_trial_count_fails_this_guard():
    """The configured hallway manifest names the trial and declares no repeats.

    ``plan.trials.count``, ``trials.count`` and a ``trials.results`` slot are the
    repeat count. Putting any of them back fails.
    """
    config_path = ROOT / _verify_step()["with"]["config"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = (config_path.parent / config["trial"]["evidence_manifest"]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["id"] == config["trial"]["name"]
    _assert_no_repeat_count(manifest, manifest_path.relative_to(ROOT))
    for path, found in _hallway_evidence_documents().items():
        for document in found:
            _assert_no_repeat_count(document, path.relative_to(ROOT))


def test_actions_in_the_job_are_pinned_by_full_sha():
    for step in STEPS:
        uses = step.get("uses")
        if not uses:
            continue
        assert re.fullmatch(r"[\w.-]+/[\w.-]+(?:/[\w./-]+)?@[0-9a-f]{40}", uses), uses


def _run_recorded_run_check(run_id, run_json, verdict):
    env = {**os.environ, "RUN_ID": run_id, "RUN_JSON": run_json, "VERDICT": verdict}
    env.pop("GITHUB_STEP_SUMMARY", None)
    return subprocess.run(
        ["bash", "-c", _step("Require a recorded run")["run"]], env=env, capture_output=True
    ).returncode


def test_a_recorded_run_passes_whatever_its_verdict(tmp_path):
    run_json = tmp_path / "run.json"
    run_json.write_text("{}", encoding="utf-8")
    for verdict in ("PASS", "FAIL", "INCONCLUSIVE"):
        assert _run_recorded_run_check("run-1", str(run_json), verdict) == 0


def test_a_missing_run_id_or_run_json_fails_the_job(tmp_path):
    run_json = tmp_path / "run.json"
    run_json.write_text("{}", encoding="utf-8")
    assert _run_recorded_run_check("", str(run_json), "PASS") != 0
    assert _run_recorded_run_check("run-1", "", "PASS") != 0
    assert _run_recorded_run_check("run-1", str(tmp_path / "none.json"), "PASS") != 0


def test_the_gate_lists_the_verify_job_and_requires_it():
    gate = DOC["jobs"]["verification-gate"]
    assert gate["needs"] == ["test", "verify"]
    assert gate["steps"][0]["env"]["VERIFY_RESULT"] == "${{ needs.verify.result }}"
    assert 'test "$VERIFY_RESULT" = success' in gate["steps"][0]["run"]


def test_the_old_report_jobs_are_not_in_the_test_workflow():
    assert "report" not in DOC["jobs"]
    assert "reports-site" not in DOC["jobs"]
    assert set(DOC["jobs"]) == {"test", "verify", "verification-gate"}
