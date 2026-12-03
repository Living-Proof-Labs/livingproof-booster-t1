# SPDX-License-Identifier: Apache-2.0
import importlib.util
import io
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pypi_handoff", ROOT / "tools/pypi_handoff.py")
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)

SHA = "e" * 40
REPO_ID = "73"
TAG = "v2.3.47"
RELAY_PATH = "actions/runs/300/attempts/1"
RELEASE_PATH = "actions/runs/200/attempts/3"
TEST_PATH = "actions/runs/100/attempts/2"
ASSETS = f"releases/tags/{TAG}"
JOBS = "/jobs?per_page=100"


def sample():
    def run(run_id, attempt, path, event, title=""):
        return {
            "id": run_id,
            "run_attempt": attempt,
            "path": path,
            "event": event,
            "head_branch": "main",
            "head_sha": SHA,
            "head_repository": {"full_name": handoff.REPO, "id": int(REPO_ID)},
            "status": "completed",
            "conclusion": "success",
            "display_title": title,
        }

    def jobs(name, run_id, attempt):
        return {
            "total_count": 1,
            "jobs": [
                {
                    "name": name,
                    "run_id": run_id,
                    "run_attempt": attempt,
                    "head_sha": SHA,
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": "2026-12-02T00:00:00Z",
                    "completed_at": "2026-12-02T00:10:00Z",
                }
            ],
        }

    names = handoff.package_names(TAG)
    files = {name: name.encode() for name in names}
    files["SHA256SUMS"] = "".join(
        f"{handoff.digest(files[name])}  {name}\n" for name in sorted(names)
    ).encode()
    paths = {
        RELAY_PATH: run(
            300, 1, handoff.RELAY, "workflow_run", f"T1 PyPI handoff {SHA} (Release 200:3)"
        ),
        RELEASE_PATH: run(
            200, 3, handoff.RELEASE, "workflow_run", f"T1 release {SHA} (Test 100:2)"
        ),
        TEST_PATH: run(100, 2, handoff.TEST, "push"),
        RELEASE_PATH + JOBS: jobs("assemble", 200, 3),
        TEST_PATH + JOBS: jobs("Robot verification gate", 100, 2),
        ASSETS: {
            "tag_name": TAG,
            "immutable": True,
            "draft": False,
            "prerelease": False,
            "published_at": "2026-12-02T00:05:00Z",
            "assets": [
                {"name": n, "size": len(body), "digest": "sha256:" + handoff.digest(body)}
                for n, body in files.items()
            ],
        },
    }
    return paths, files


def git(*args):
    return {"ls-tree": f"{handoff.RELAY}\n{handoff.RECEIVER}", "rev-parse": SHA, "tag": TAG}.get(
        args[0], ""
    )


def test_split_sender_and_receiver_check_exact_attempts_and_original_bytes(tmp_path):
    paths, files = sample()
    paths[RELEASE_PATH]["conclusion"] = "failure"  # optional Pages failed; assembly succeeded
    assert handoff.discover(paths.__getitem__, git, REPO_ID, "200", "3", SHA) == TAG
    assets = handoff.receive(paths.__getitem__, git, REPO_ID, "300", TAG, SHA, SHA)
    output = tmp_path / "packages"

    def read(url, timeout):
        assert url.startswith(f"https://github.com/{handoff.REPO}/releases/download/{TAG}/")
        return io.BytesIO(files[url.rsplit("/", 1)[1]])

    handoff.stage(assets, TAG, output, read)
    assert {f.name: f.read_bytes() for f in output.iterdir()} == {
        name: data for name, data in files.items() if name != "SHA256SUMS"
    }
    name = handoff.package_names(TAG)[0]
    files[name] = b"wrong release bytes"
    with pytest.raises(ValueError, match="did not match"):
        handoff.stage(assets, TAG, tmp_path / "bad", read)


@pytest.mark.parametrize(
    ("path", "key", "value"),
    [
        (RELEASE_PATH, "run_attempt", 4),
        (RELEASE_PATH, "path", handoff.TEST),
        (TEST_PATH, "head_sha", "f" * 40),
        (TEST_PATH, "event", "pull_request"),
        (TEST_PATH, "conclusion", "failure"),
        (TEST_PATH + JOBS, "total_count", 2),
        (RELEASE_PATH + JOBS, "jobs", []),
        (RELAY_PATH, "display_title", f"T1 PyPI handoff {SHA} (Release 200:4)"),
        (ASSETS, "published_at", "2026-12-02T00:15:00Z"),
        (ASSETS, "immutable", False),
    ],
)
def test_refuses_crossed_release_or_native_evidence(path, key, value):
    paths, _ = sample()
    paths[path][key] = value
    with pytest.raises((ValueError, KeyError)):
        handoff.receive(paths.__getitem__, git, REPO_ID, "300", TAG, SHA, SHA)


def test_old_or_no_new_release_does_not_dispatch():
    paths, _ = sample()
    assert handoff.discover(None, lambda *_: "", REPO_ID, "200", "3", SHA) == ""
    paths[RELEASE_PATH + JOBS]["jobs"][0]["conclusion"] = "skipped"
    assert handoff.discover(paths.__getitem__, git, REPO_ID, "200", "3", SHA) == ""


def test_published_solely_from_output_sealed_by_read_only_prepare():
    workflow = yaml.safe_load((ROOT / handoff.RECEIVER).read_text())
    jobs = workflow["jobs"]
    assert jobs["prepare"]["permissions"] == {"actions": "read", "contents": "read"}
    assert jobs["publish"]["permissions"] == {"id-token": "write"}
    assert jobs["publish"]["environment"] == "pypi"
    assert (
        "github-actions[bot]" in jobs["prepare"]["if"]
        and "github.ref_protected" in jobs["publish"]["if"]
    )
    steps = jobs["publish"]["steps"]
    assert "artifact-ids" in steps[0]["with"]
    assert "/verify-pypi@" in steps[1]["uses"] and "checksums" in steps[1]["with"]
    assert steps[2]["uses"].startswith("pypa/gh-action-pypi-publish@")
