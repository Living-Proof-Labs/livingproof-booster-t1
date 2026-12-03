# SPDX-License-Identifier: Apache-2.0
"""Read exact GitHub workflow attempts and unchanged Booster T1 release assets."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.request import urlopen

REPO = "Living-Proof-Labs/livingproof-booster-t1"
DIST = "livingproof-booster-t1"
TEST = ".github/workflows/test.yml"
RELEASE = ".github/workflows/release.yml"
RELAY = ".github/workflows/dispatch-pypi.yml"
RECEIVER = ".github/workflows/publish-pypi.yml"
ID = r"[1-9][0-9]{0,19}"
SHA = r"[0-9a-f]{40}"
HASH = r"[0-9a-f]{64}"
TAG = r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
TIME = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
LIMIT = 16 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}"], timeout=30))


def git(*args, root=None):
    return subprocess.check_output(["git", *args], cwd=root, text=True, timeout=30).strip()


def exact(value, pattern):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def run_record(request, repo_id, run_id, attempt, workflow, event, sha=None):
    require(exact(run_id, ID) and exact(attempt, ID), "Expected exact workflow run and attempt")
    path = f"actions/runs/{run_id}/attempts/{attempt}"
    run = request(path)
    repo = run.get("head_repository") or {}
    require(
        str(run.get("id")) == run_id
        and str(run.get("run_attempt")) == attempt
        and run.get("path") == workflow
        and run.get("event") == event
        and run.get("head_branch") == "main"
        and repo.get("full_name") == REPO
        and str(repo.get("id")) == repo_id
        and (sha is None or run.get("head_sha") == sha),
        "GitHub did not confirm the exact same-repository main workflow attempt",
    )
    return path, run


def job_records(request, path):
    result = request(f"{path}/jobs?per_page=100")
    rows = result["jobs"]
    require(isinstance(rows, list) and result["total_count"] == len(rows), "Incomplete job listing")
    return rows


def job(rows, name, run_id, attempt, sha):
    matches = [row for row in rows if row.get("name") == name]
    require(len(matches) == 1, f"Expected one {name} job")
    row = matches[0]
    require(
        str(row.get("run_id")) == run_id
        and str(row.get("run_attempt")) == attempt
        and row.get("head_sha") == sha
        and row.get("status") == "completed",
        f"{name} does not bind to the exact completed attempt",
    )
    return row


def release_assembly(request, repo_id, release_id, attempt, sha):
    path, release = run_record(request, repo_id, release_id, attempt, RELEASE, "workflow_run", sha)
    require(
        release.get("status") == "completed"
        and release.get("conclusion") in {"success", "failure"},
        "Expected the terminal Release attempt",
    )
    source = re.fullmatch(
        rf"T1 release {sha} \(Test ({ID}):({ID})\)", release.get("display_title") or ""
    )
    require(source, "Release run title must bind the original Test attempt and SHA")
    test_id, test_attempt = source.groups()
    upstream, test = run_record(request, repo_id, test_id, test_attempt, TEST, "push", sha)
    require(
        test.get("status") == "completed" and test.get("conclusion") == "success",
        "Original Test attempt did not succeed",
    )
    gate = job(
        job_records(request, upstream), "Robot verification gate", test_id, test_attempt, sha
    )
    require(gate.get("conclusion") == "success", "Original native matrix gate did not succeed")
    assemble = job(job_records(request, path), "assemble", release_id, attempt, sha)
    if assemble.get("conclusion") == "skipped":
        return None
    start, end = assemble.get("started_at"), assemble.get("completed_at")
    require(
        assemble.get("conclusion") == "success"
        and exact(start, TIME)
        and exact(end, TIME)
        and start <= end,
        "Assembly did not publish verified immutable assets",
    )
    return start, end


def package_names(tag):
    require(exact(tag, TAG) and len(tag) <= 64 and tag != "v0.0.0", "Expected a stable release tag")
    base = "livingproof_booster_t1-" + tag[1:]
    return f"{base}-py3-none-any.whl", f"{base}.tar.gz"


def immutable_release(request, command, tag, sha, window):
    names = package_names(tag)
    require(command("rev-parse", f"refs/tags/{tag}^{{commit}}") == sha, "Tag does not name source")
    release = request(f"releases/tags/{tag}")
    published = release.get("published_at")
    require(
        release.get("tag_name") == tag
        and release.get("immutable") is True
        and release.get("draft") is False
        and release.get("prerelease") is False
        and window
        and exact(published, TIME)
        and window[0] <= published <= window[1],
        "Immutable release was not published by the bound successful assembly",
    )
    assets = release.get("assets") or []
    required = {*names, "SHA256SUMS"}
    require(
        len(assets) == 3 and {a.get("name") for a in assets} == required, "Wrong release assets"
    )
    for asset in assets:
        require(
            exact(asset.get("digest"), "sha256:" + HASH)
            and type(asset.get("size")) is int
            and 0 < asset["size"] <= LIMIT,
            "Release asset has no bounded, verified digest",
        )
    return assets


def require_registry(path):
    lock = tomllib.loads(path.read_text())
    by_name = {p["name"]: p for p in lock["package"]}
    simulator = by_name["livingproof-sim-mujoco"]
    require(
        simulator["source"] == {"registry": "https://pypi.org/simple"}
        and all(
            p["source"].get("registry")
            in {"https://pypi.org/simple", "https://download.pytorch.org/whl/cpu"}
            for p in lock["package"]
            if p["name"] != DIST
        ),
        "Automatic publication requires the reviewed registry-only simulator lock",
    )


def discover(request, command, repo_id, release_id, attempt, sha):
    require(exact(sha, SHA), "Expected exact Release source SHA")
    command("merge-base", "--is-ancestor", sha, "HEAD")
    # Existing releases are not retroactively enrolled.
    enrolled = {
        row for row in command("ls-tree", "-r", "--name-only", sha, RELAY, RECEIVER).splitlines()
    }
    if enrolled != {RELAY, RECEIVER}:
        return ""
    window = release_assembly(request, repo_id, release_id, attempt, sha)
    if window is None:
        return ""  # semantic-release found no new version in this attempt
    tags = [tag for tag in command("tag", "--points-at", sha).splitlines() if exact(tag, TAG)]
    require(len(tags) == 1, "Expected one stable release tag at the authenticated commit")
    immutable_release(request, command, tags[0], sha, window)
    return tags[0]


def receive(request, command, repo_id, relay_id, tag, sha, head):
    require(exact(sha, SHA) and exact(head, SHA), "Expected exact source and main SHA")
    command("merge-base", "--is-ancestor", sha, head)
    require(
        set(command("ls-tree", "-r", "--name-only", sha, RELAY, RECEIVER).splitlines())
        == {RELAY, RECEIVER},
        "Automatic publication was not enrolled at the release source",
    )
    # All relay retries inherit the same event. Read the original attempt, never latest.
    _, relay = run_record(request, repo_id, relay_id, "1", RELAY, "workflow_run")
    source = re.fullmatch(
        rf"T1 PyPI handoff {sha} \(Release ({ID}):({ID})\)", relay.get("display_title") or ""
    )
    require(source, "Relay did not seal the exact Release attempt and SHA")
    return immutable_release(
        request, command, tag, sha, release_assembly(request, repo_id, *source.groups(), sha)
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stage(assets, tag, output, download=urlopen):
    output.mkdir()
    names = package_names(tag)
    loaded = {}
    for asset in assets:
        name = asset["name"]
        url = f"https://github.com/{REPO}/releases/download/{tag}/{name}"
        with download(url, timeout=30) as response:
            body = response.read(asset["size"] + 1)
        require(
            len(body) == asset["size"] and asset["digest"] == "sha256:" + digest(body),
            f"Anonymous release bytes did not match {name}",
        )
        loaded[name] = body
    expected = "".join(f"{digest(loaded[name])}  {name}\n" for name in sorted(names)).encode()
    require(loaded["SHA256SUMS"] == expected, "Original SHA256SUMS does not bind this pair")
    for name in names:
        (output / name).write_bytes(loaded[name])


def main():
    env = os.environ
    action = sys.argv[1]
    if action == "registry":
        require_registry(Path(sys.argv[2]))
        return
    require(env["GITHUB_REPOSITORY"] == REPO, "Expected the canonical Booster T1 repository")
    repo_id, sha = env["GITHUB_REPOSITORY_ID"], env["SOURCE_SHA"]
    if action == "discover":
        value = discover(api, git, repo_id, env["RELEASE_ID"], env["RELEASE_ATTEMPT"], sha)
        if value:
            with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
                out.write(f"tag={value}\n")
    elif action == "stage":
        tag = env["RELEASE_TAG"]
        assets = receive(api, git, repo_id, env["RELAY_ID"], tag, sha, env["GITHUB_SHA"])
        stage(assets, tag, Path(sys.argv[2]))
    else:
        raise ValueError("Unknown Booster T1 publication action")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
