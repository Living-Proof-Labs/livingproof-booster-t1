# SPDX-License-Identifier: Apache-2.0
"""Booster T1 wires the released shared proof to its protected package pipeline."""

import hashlib
import os
from pathlib import Path
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYPI_ACTION = "Living-Proof-Labs/pypi-action/.github/actions/"
SHARED = "Living-Proof-Labs/collaboration-guidelines/.github/actions/"


def workflow(name):
    return yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())


def shared_step(job, action):
    base = SHARED if action == "publish-draft-release" else PYPI_ACTION
    prefix = f"{base}{action}@"
    (step,) = [s for s in job["steps"] if str(s.get("uses", "")).startswith(prefix)]
    return step


def test_release_build_attaches_only_tested_tagged_assets():
    release = workflow("release")
    assert release["run-name"] == (
        "PyPI release ${{ github.event.workflow_run.head_sha }} "
        "(Test ${{ github.event.workflow_run.id }}:${{ github.event.workflow_run.run_attempt }})"
    )
    package, assemble = (release["jobs"][n] for n in ("package", "assemble"))
    assert package["needs"] == "release" and "permissions" not in package
    assert "refs/tags/$TAG^{commit}" in package["steps"][2]["run"]
    assert "uv build" in package["steps"][2]["run"]
    assert "--no-create-gitignore" in package["steps"][2]["run"].split()
    assert package["steps"][3]["id"] == "seal"
    assert "check_python_distributions.sh" in package["steps"][4]["run"]
    assert package["steps"][-2]["env"]["CHECKSUMS"] == "${{ steps.seal.outputs.checksums }}"
    assert 'test "$(sha256sum -- *.whl *.tar.gz)" = "$CHECKSUMS"' in package["steps"][-2]["run"]
    assert package["outputs"]["checksums"] == "${{ steps.seal.outputs.checksums }}"
    assert shared_step(package, "check-pypi-metadata")["with"] == {"packages-dir": "dist/"}
    assert assemble["needs"] == ["release", "package"]
    assert assemble["permissions"] == {"contents": "write"}
    assert (
        assemble["steps"][0]["with"]["artifact-ids"] == "${{ needs.package.outputs.artifact-id }}"
    )
    assert shared_step(assemble, "publish-draft-release")["with"]["asset-policy"] == "strict"


def test_relay_dispatches_only_discovered_outputs_and_cannot_upload():
    relay = workflow("dispatch-pypi")
    assert relay["run-name"] == (
        "PyPI relay ${{ github.event.workflow_run.head_sha }} "
        "(Release ${{ github.event.workflow_run.id }}:${{ github.event.workflow_run.run_attempt }})"
    )
    trigger = relay.get("on", relay.get(True))
    assert trigger == {
        "workflow_run": {"workflows": ["Release"], "types": ["completed"], "branches": ["main"]}
    }
    identify, queue = (relay["jobs"][n] for n in ("identify", "queue"))
    assert identify["permissions"] == {"actions": "read", "contents": "read"}
    assert shared_step(identify, "split-pypi-proof")["with"] == {
        "mode": "discover",
        "distribution": "livingproof-booster-t1",
    }
    assert queue["permissions"] == {"actions": "write", "contents": "read"}
    assert queue["needs"] == "identify"
    assert queue["if"] == "needs.identify.outputs.tag != ''"
    assert shared_step(queue, "dispatch-pypi")["with"] == {
        "source-event": "split-release",
        "source-sha": "${{ needs.identify.outputs.source-sha }}",
        "tag": "${{ needs.identify.outputs.tag }}",
    }


def test_publication_is_only_from_receiver_proof_and_tested_artifact():
    jobs = workflow("publish-pypi")["jobs"]
    prepare, publish = jobs["prepare"], jobs["publish"]
    assert prepare["permissions"] == {"actions": "read", "contents": "read"}
    assert publish["permissions"] == {"id-token": "write"}
    assert publish["environment"] == "pypi"
    assert publish["needs"] == "prepare"
    assert "github-actions[bot]" in prepare["if"] and "github.ref_protected" in publish["if"]
    assert shared_step(prepare, "split-pypi-proof")["with"] == {
        "mode": "stage",
        "distribution": "livingproof-booster-t1",
        "tag": "${{ inputs.release_tag }}",
        "source-sha": "${{ inputs.source_sha }}",
        "relay-run-id": "${{ inputs.release_run_id }}",
    }
    proof = shared_step(prepare, "split-pypi-proof")
    assert prepare["steps"][prepare["steps"].index(proof) + 1]["id"] == "seal"
    assert prepare["outputs"]["checksums"] == "${{ steps.seal.outputs.checksums }}"
    smoke = next(
        i
        for i, s in enumerate(prepare["steps"])
        if "check_python_distributions.sh" in s.get("run", "")
    )
    assert prepare["steps"][smoke + 1]["env"]["CHECKSUMS"] == "${{ steps.seal.outputs.checksums }}"
    assert (
        'test "$(sha256sum -- *.whl *.tar.gz)" = "$CHECKSUMS"' in prepare["steps"][smoke + 1]["run"]
    )
    assert shared_step(prepare, "check-pypi-metadata")["with"] == {"packages-dir": "pypi-dist/"}
    steps = publish["steps"]
    assert steps[0]["with"]["artifact-ids"] == "${{ needs.prepare.outputs.artifact-id }}"
    assert shared_step(publish, "verify-pypi") is steps[1]
    assert steps[1]["with"]["checksums"] == "${{ needs.prepare.outputs.checksums }}"
    assert steps[2]["uses"].startswith("pypa/gh-action-pypi-publish@")


def test_build_and_receiver_rechecks_refuse_changed_or_extra_archives(tmp_path):
    release_package = workflow("release")["jobs"]["package"]
    receiver = workflow("publish-pypi")["jobs"]["prepare"]
    rechecks = [job["steps"][-2]["run"] for job in (release_package, receiver)]
    wheel = tmp_path / "example.whl"
    source = tmp_path / "example.tar.gz"
    source.write_bytes(b"original source")
    extra = tmp_path / "unexpected.whl"
    for script in rechecks:
        wheel.write_bytes(b"original wheel")
        seal = "\n".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
            for path in (wheel, source)
        )

        def check():
            return subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", script],
                cwd=tmp_path,
                env={**os.environ, "CHECKSUMS": seal},
                capture_output=True,
                check=False,
            ).returncode

        assert check() == 0
        extra.write_bytes(b"an unexpected output")
        assert check() != 0
        extra.unlink()
        wheel.write_bytes(b"changed after the seal")
        assert check() != 0
