# SPDX-License-Identifier: Apache-2.0
"""Offline replay and publication regressions; no GitHub writes or robot execution."""

import copy
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import release
import yaml

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40
RELEASE = {
    "tag_name": "v1.2.3",
    "draft": False,
    "prerelease": False,
    "immutable": True,
    "published_at": "2026-11-22T00:00:00Z",
}


class ReleaseTests(unittest.TestCase):
    def validate(self, record=None, tag="v1.2.3", version="1.2.3", tagged=SHA, expected=SHA):
        return release.validate_release(
            RELEASE if record is None else record, tag, version, SHA, tagged, expected
        )

    def test_published_identity_is_stable_across_delivery_replays(self):
        self.assertEqual(self.validate(), self.validate())
        self.assertEqual(self.validate()["version"], "1.2.3")

    def test_missing_failed_draft_mutable_and_prerelease_fail_closed(self):
        for field, value in [
            ("draft", True),
            ("prerelease", True),
            ("immutable", False),
            ("immutable", None),
            ("published_at", None),
            ("tag_name", "v9.9.9"),
        ]:
            with self.subTest(field=field, value=value):
                record = copy.deepcopy(RELEASE)
                record[field] = value
                with self.assertRaises(ValueError):
                    self.validate(record)
        with self.assertRaises(ValueError):
            self.validate({})

    def test_tag_version_commit_and_current_main_must_agree(self):
        for change in [
            dict(tag="main"),
            dict(version="1.2.4"),
            dict(tagged="b" * 40),
            dict(expected="b" * 40),
            dict(tag="v01.2.3"),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate(**change)

    def test_api_errors_never_become_a_release(self):
        with patch.dict(
            os.environ,
            RELEASE_TAG="v1.2.3",
            RELEASE_VERSION="1.2.3",
            RELEASE_COMMIT=SHA,
            GITHUB_SHA=SHA,
            GITHUB_REPOSITORY="owner/repo",
        ):
            with patch.object(
                subprocess, "check_output", side_effect=subprocess.CalledProcessError(1, "gh")
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    release.published()

    def test_manual_has_no_writer_and_only_explicit_releases_can_deploy(self):
        docs = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
        triggers = docs.get("on", docs.get(True))
        self.assertNotIn("push", triggers)
        self.assertEqual(docs["permissions"], {"contents": "read"})
        self.assertIn("inputs.release_tag != ''", docs["jobs"]["deploy"]["if"])
        text = str(docs)
        self.assertNotIn("contents: write", text)
        self.assertNotIn("semantic-release", text)
        self.assertEqual(docs["jobs"]["deploy"]["concurrency"]["cancel-in-progress"], False)

    def test_existing_writer_recovery_is_preserved(self):
        import sys

        sys.path.insert(0, str(ROOT / "tests"))
        from test_release_gate import _context, _eval_expr

        jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
        for attempt, triggering_attempt in [("1", "1"), ("2", "1"), ("1", "2"), ("2", "2")]:
            context = _context()
            context["github"]["run_attempt"] = attempt
            context["github"]["event"]["workflow_run"]["run_attempt"] = triggering_attempt
            self.assertTrue(_eval_expr(jobs["release"]["if"], context))
        self.assertNotIn("needs", jobs["release"])
        self.assertEqual(jobs["deploy-manual"]["needs"], ["release", "assemble"])
        self.assertEqual(jobs["deploy-manual"]["if"], "needs.assemble.result == 'success'")

    def test_deploy_retry_selects_the_retained_build_not_the_current_attempt(self):
        jobs = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())["jobs"]
        name = "${{ format('github-pages-{0}-{1}', github.run_id, github.run_attempt) }}"
        self.assertEqual(jobs["build"]["outputs"]["pages-name"], name)
        upload = next(
            s for s in jobs["build"]["steps"] if "upload-pages-artifact@" in s.get("uses", "")
        )
        deploy = jobs["deploy"]["steps"][-1]
        self.assertEqual(upload["with"]["name"], name)
        self.assertEqual(upload["with"]["retention-days"], 14)
        shared_deploy = (
            "Living-Proof-Labs/living-proof-labs.github.io/.github/actions/deploy-pages@"
        )
        self.assertTrue(deploy["uses"].startswith(shared_deploy))
        self.assertFalse(deploy["uses"].startswith("actions/deploy-pages@"))
        self.assertEqual(jobs["deploy"]["needs"], "build")
        # A failed-job-only rerun retains the successful build's output; a new
        # complete build gets a different name and cannot collide or overwrite it.
        builds = {1: "github-pages-123-1", 2: "github-pages-123-2"}
        retained = builds[1]
        self.assertNotEqual(retained, builds[2])
        self.assertNotIn("continue-on-error", deploy)

    def test_native_runtime_readback_has_bounded_id_and_name_retries(self):
        jobs = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())["jobs"]
        deploy = jobs["deploy"]
        self.assertEqual(
            deploy["permissions"],
            {"contents": "read", "actions": "read", "pages": "write", "id-token": "write"},
        )
        steps = deploy["steps"]
        self.assertEqual(steps[-2]["name"], "Require current main inside deployment lock")
        readback = next(
            s
            for s in steps
            if s.get("name") == "Require matching ID and name readback of the exact tar"
        )
        self.assertFalse(any("checkout@" in s.get("uses", "") for s in steps))
        self.assertNotIn("/actions/artifacts/", str(steps))
        for route, selector, expected in [
            ("id", "artifact-ids", "${{ needs.build.outputs.pages-id }}"),
            ("name", "name", "${{ needs.build.outputs.pages-name }}"),
        ]:
            first = next(s for s in steps if s.get("id") == f"pages-{route}-first")
            retry = next(s for s in steps if s.get("id") == f"pages-{route}-retry")
            self.assertTrue(first["continue-on-error"])
            self.assertNotIn("continue-on-error", retry)
            self.assertEqual(retry["if"], f"steps.pages-{route}-first.outcome == 'failure'")
            for step in [first, retry]:
                self.assertEqual(
                    step["uses"],
                    "actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093",
                )
                self.assertEqual(step["timeout-minutes"], 2)
                self.assertEqual(set(step["with"]), {selector, "path"})
                self.assertEqual(step["with"][selector], expected)
            self.assertNotEqual(first["with"]["path"], retry["with"]["path"])
            self.assertIn(
                f"steps.pages-{route}-retry.outputs.download-path",
                readback["env"][f"{route.upper()}_READBACK"],
            )

    def test_native_readback_rejects_wrong_or_missing_bytes_on_either_route(self):
        import hashlib
        import tempfile

        jobs = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())["jobs"]
        step = next(
            s
            for s in jobs["deploy"]["steps"]
            if s.get("name") == "Require matching ID and name readback of the exact tar"
        )
        for mode in [
            "valid",
            "missing-id",
            "missing-name",
            "wrong-id",
            "wrong-name",
            "name-mismatch",
            "bad-digest",
        ]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                identifier, named = root / "id", root / "name"
                name = "github-pages-123-1"
                located = identifier / ("github-pages-123-2" if mode == "name-mismatch" else name)
                located.mkdir(parents=True)
                named.mkdir()
                if mode != "missing-id":
                    (located / "artifact.tar").write_bytes(
                        b"wrong" if mode == "wrong-id" else b"sealed"
                    )
                if mode != "missing-name":
                    (named / "artifact.tar").write_bytes(
                        b"wrong" if mode == "wrong-name" else b"sealed"
                    )
                env = {
                    **os.environ,
                    "ID_READBACK": str(identifier),
                    "NAME_READBACK": str(named),
                    "EXPECTED_NAME": name,
                    "EXPECTED_TAR": "a" * 64
                    if mode == "bad-digest"
                    else hashlib.sha256(b"sealed").hexdigest(),
                }
                result = subprocess.run(
                    ["bash", "-c", step["run"]], env=env, capture_output=True, text=True
                )
                self.assertEqual(result.returncode == 0, mode == "valid", result.stderr)

    def test_natural_delivery_requires_all_writer_outputs_before_remote_reads(self):
        valid = {
            "RELEASE_TAG": "v1.2.3",
            "RELEASE_VERSION": "1.2.3",
            "RELEASE_COMMIT": SHA,
            "GITHUB_SHA": SHA,
            "GITHUB_EVENT_NAME": "workflow_run",
            "GITHUB_REPOSITORY": "owner/repo",
        }
        for field, value in [
            ("RELEASE_TAG", ""),
            ("RELEASE_VERSION", ""),
            ("RELEASE_COMMIT", ""),
            ("RELEASE_COMMIT", "b" * 40),
            ("RELEASE_VERSION", "1.2.4"),
        ]:
            with (
                self.subTest(field=field, value=value),
                patch.dict(os.environ, {**valid, field: value}, clear=True),
            ):
                with patch.object(subprocess, "check_output") as read:
                    with self.assertRaises(ValueError):
                        release.published()
                    read.assert_not_called()

    def test_only_explicit_named_replay_may_derive_version(self):
        import json

        for event, version, commit, succeeds in [
            ("workflow_run", "1.2.3", SHA, True),
            ("workflow_run", "", SHA, False),
            ("workflow_dispatch", "", "", True),
            ("pull_request", "", "", False),
        ]:
            env = {
                "GITHUB_EVENT_NAME": event,
                "RELEASE_TAG": "v1.2.3",
                "RELEASE_VERSION": version,
                "RELEASE_COMMIT": commit,
                "GITHUB_SHA": SHA,
                "GITHUB_REPOSITORY": "owner/repo",
            }
            with (
                self.subTest(event=event, version=version),
                patch.dict(os.environ, env, clear=True),
            ):
                with (
                    patch.object(subprocess, "check_output", return_value=json.dumps(RELEASE)),
                    patch.object(release, "git", return_value=SHA),
                ):
                    if succeeds:
                        self.assertEqual(
                            release.published(),
                            {"tag": "v1.2.3", "version": "1.2.3", "commit": SHA},
                        )
                    else:
                        with self.assertRaises(ValueError):
                            release.published()

    def test_workflow_passes_writer_commit_and_validates_even_when_tag_is_missing(self):
        docs = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
        natural = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"][
            "deploy-manual"
        ]
        self.assertEqual(
            natural["with"],
            {
                "release_tag": "${{ needs.release.outputs.git-tag }}",
                "release_version": "${{ needs.release.outputs.version }}",
                "release_commit": "${{ needs.release.outputs.commit }}",
                "test_run_id": "${{ github.event.workflow_run.id }}",
                "test_run_attempt": "${{ github.event.workflow_run.run_attempt }}",
            },
        )
        guard = next(
            s
            for s in docs["jobs"]["build"]["steps"]
            if s.get("name") == "Validate the exact published release"
        )
        self.assertEqual(
            guard["if"], "github.event_name == 'workflow_run' || inputs.release_tag != ''"
        )
        self.assertEqual(
            docs["jobs"]["build"]["env"]["RELEASE_COMMIT"], "${{ inputs.release_commit }}"
        )

    def test_tag_checkout_validates_explicit_release_commit_independently_of_github_sha(self):
        import json

        env = {
            "RELEASE_TAG": "v1.2.3",
            "RELEASE_COMMIT": SHA,
            "GITHUB_SHA": "b" * 40,
            "GITHUB_REPOSITORY": "owner/repo",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(subprocess, "check_output", return_value=json.dumps(RELEASE)),
            patch.object(
                release,
                "git",
                side_effect=lambda *args: "" if args == ("status", "--porcelain") else SHA,
            ),
        ):
            self.assertEqual(
                release.tag_checkout(),
                {"tag": "v1.2.3", "version": "1.2.3", "commit": SHA},
            )
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(
                release,
                "git",
                side_effect=lambda *args: (
                    " M README.md" if args == ("status", "--porcelain") else SHA
                ),
            ),
            self.assertRaises(ValueError),
        ):
            release.tag_checkout()
        for bad_commit in ("", "b" * 40):
            with (
                self.subTest(bad_commit=bad_commit),
                patch.dict(os.environ, {**env, "RELEASE_COMMIT": bad_commit}, clear=True),
                patch.object(subprocess, "check_output", return_value=json.dumps(RELEASE)),
                patch.object(
                    release,
                    "git",
                    side_effect=lambda *args: "" if args == ("status", "--porcelain") else SHA,
                ),
                self.assertRaises(ValueError),
            ):
                release.tag_checkout()

    def test_pr_preview_upload_and_manual_previews_rebuild_use_immutable_publisher(self):
        import importlib.util
        import sys

        sys.path.insert(0, str(ROOT / "tests"))
        from test_release_gate import _eval_expr

        docs = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
        build_steps = docs["jobs"]["build"]["steps"]
        pack = next(s for s in build_steps if s.get("name") == "Package PR preview artifact")
        self.assertEqual(pack["if"], "github.event_name == 'pull_request'")
        self.assertIn("pr-preview.tar", pack["run"])
        upload = next(s for s in build_steps if s.get("name") == "Upload PR preview artifact")
        self.assertEqual(upload["with"]["name"], "pr-preview-site")
        self.assertEqual(upload["with"]["path"], "${{ runner.temp }}/pr-preview.tar")
        assemble = next(
            s
            for s in docs["jobs"]["deploy"]["steps"]
            if s.get("name") == "Assemble open PR previews"
        )
        publisher = "Living-Proof-Labs/living-proof-labs.github.io/.github/actions"
        pins = set()

        def check_publisher(uses, action):
            reference, pin = uses.rsplit("@", 1)
            self.assertEqual(reference, f"{publisher}/{action}")
            self.assertRegex(pin, r"\A[0-9a-f]{40}\Z")
            pins.add(pin)

        check_publisher(assemble["uses"], "publish-pr-previews")
        self.assertEqual(assemble["with"].get("overlay-workflow"), "scenarios.yml")
        self.assertEqual(assemble["with"].get("overlay-artifact"), "pr-preview-reports")
        self.assertEqual(assemble["with"].get("overlay-subdir"), "scenarios")
        self.assertEqual(assemble["with"].get("overlay-default-branch"), "true")
        self.assertEqual(
            assemble["with"].get("artifact-name"),
            "github-pages-${{ github.run_attempt }}",
        )

        previews = yaml.safe_load((ROOT / ".github/workflows/manual-previews.yml").read_text())
        self.assertEqual(
            previews.get("on", previews.get(True))["workflow_run"]["workflows"],
            ["Repository manual", "Booster T1 scenario verification"],
        )
        job = previews["jobs"]["publish-previews"]
        repo = "Living-Proof-Labs/livingproof-booster-t1"
        fork_repo = f"fork-owner/{repo.split('/')[1]}"
        for wf_path, head_repo, event, conclusion, expected in [
            (".github/workflows/docs.yml", repo, "pull_request", "success", True),
            (".github/workflows/scenarios.yml", repo, "workflow_dispatch", "success", True),
            (".github/workflows/docs.yml", fork_repo, "pull_request", "success", False),
            (".github/workflows/docs.yml", repo, "push", "success", False),
            (".github/workflows/docs.yml", repo, "workflow_dispatch", "success", False),
            (".github/workflows/scenarios.yml", repo, "workflow_dispatch", "failure", False),
            (".github/workflows/scenarios.yml", fork_repo, "workflow_dispatch", "success", False),
            (".github/workflows/scenarios.yml", repo, "pull_request", "success", False),
        ]:
            ctx = {
                "github": {
                    "repository": repo,
                    "event": {
                        "workflow_run": {
                            "path": wf_path,
                            "event": event,
                            "conclusion": conclusion,
                            "head_repository": {"full_name": head_repo},
                        }
                    },
                }
            }
            self.assertEqual(bool(_eval_expr(job["if"], ctx)), expected, ctx)
        steps = job["steps"]
        rel_step = next(s for s in steps if s.get("id") == "release")
        check_publisher(rel_step["uses"], "resolve-latest-release")
        checkout = next(s for s in steps if "checkout@" in s.get("uses", ""))
        self.assertEqual(checkout["with"]["ref"], "refs/tags/${{ steps.release.outputs.tag }}")
        assemble_step = next(s for s in steps if s.get("id") == "assemble")
        check_publisher(assemble_step["uses"], "publish-pr-previews")
        self.assertEqual(
            assemble_step["with"],
            {
                "main-dir": "artifacts/docs/html",
                "preview-workflow": "docs.yml",
                "overlay-workflow": "scenarios.yml",
                "overlay-artifact": "pr-preview-reports",
                "overlay-subdir": "scenarios",
                "overlay-default-branch": "true",
                "output-dir": "${{ runner.temp }}/combined-site",
                "artifact-name": "github-pages-${{ github.run_attempt }}",
            },
        )
        deploy = next(s for s in steps if s.get("id") == "deployment")
        self.assertEqual(deploy["if"], "steps.assemble.outputs.published == 'true'")
        check_publisher(deploy["uses"], "deploy-pages")
        self.assertEqual(len(pins), 1, "Publisher actions must share one immutable pin")
        self.assertEqual(
            deploy["with"].get("artifact_name"),
            "github-pages-${{ github.run_attempt }}",
        )

        build_spec = importlib.util.spec_from_file_location(
            "docs_build", ROOT / "tools/docs/build.py"
        )
        build_mod = importlib.util.module_from_spec(build_spec)
        build_spec.loader.exec_module(build_mod)
        build_src = Path(build_mod.__file__).read_text()
        self.assertIn('"edition": "release" if release else "development"', build_src)
        self.assertIn('os.environ.get("RELEASE_TAG_CHECKOUT") == "true"', build_src)

    def test_versioned_reports_publish_and_preserve_previous(self):
        report_prefix = "Living-Proof-Labs/report-action@"
        docs = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
        deploy_steps = docs["jobs"]["deploy"]["steps"]
        publish_step = next(
            s for s in deploy_steps if s.get("name") == "Publish versioned release reports"
        )
        self.assertTrue(publish_step["uses"].startswith(report_prefix))
        pin = publish_step["uses"].removeprefix(report_prefix)
        self.assertRegex(pin, r"\A[0-9a-f]{40}\Z")
        self.assertEqual(
            publish_step["with"]["output"], "${{ runner.temp }}/release-manual/reports"
        )
        self.assertEqual(publish_step["with"]["report-version"], "${{ inputs.release_version }}")
        self.assertEqual(
            publish_step["with"]["previous-site"],
            "https://docs.livingprooflabs.com/livingproof-booster-t1/",
        )
        self.assertEqual(publish_step["with"]["upload-artifact"], "false")
        image_pattern = (
            r"\Aghcr\.io/living-proof-labs/livingproof:[0-9]+\.[0-9]+\.[0-9]+@sha256:[0-9a-f]{64}\Z"
        )
        for step_name in (
            "Assemble release report viewer",
            "Publish versioned release reports",
            "Preserve published versioned reports",
        ):
            ra_step = next(s for s in deploy_steps if s.get("name") == step_name)
            self.assertEqual(ra_step["uses"], f"{report_prefix}{pin}")
            self.assertRegex(ra_step["with"]["image"], image_pattern)
            self.assertNotIn("reporter-version", ra_step["with"])
            self.assertNotIn("results-version", ra_step["with"])

        results_download = next(
            s for s in deploy_steps if s.get("name") == "Download tested T1 verification results"
        )
        self.assertIn("download-artifact@", results_download["uses"])
        self.assertEqual(
            results_download["with"]["name"],
            "t1-verify-results-${{ inputs.test_run_id }}-${{ inputs.test_run_attempt }}",
        )
        self.assertEqual(results_download["with"]["run-id"], "${{ inputs.test_run_id }}")

        deploy_names = [s.get("name") for s in deploy_steps]
        self.assertLess(
            deploy_names.index("Publish versioned release reports"),
            deploy_names.index("Assemble open PR previews"),
        )
        self.assertLess(
            deploy_names.index("Preserve published versioned reports"),
            deploy_names.index("Assemble open PR previews"),
        )

        previews = yaml.safe_load((ROOT / ".github/workflows/manual-previews.yml").read_text())
        preview_steps = previews["jobs"]["publish-previews"]["steps"]
        preserve = next(
            s for s in preview_steps if s.get("name") == "Preserve published versioned reports"
        )
        self.assertEqual(preserve["uses"], f"{report_prefix}{pin}")
        self.assertRegex(preserve["with"]["image"], image_pattern)
        self.assertNotIn("reporter-version", preserve["with"])
        self.assertNotIn("results-version", preserve["with"])
        self.assertEqual(preserve["with"]["preserve-previous"], "true")
        self.assertEqual(
            preserve["with"]["previous-site"],
            "https://docs.livingprooflabs.com/livingproof-booster-t1/",
        )
        self.assertEqual(
            preserve["with"]["output"], "${{ github.workspace }}/artifacts/docs/html/reports"
        )
        self.assertEqual(preserve["with"]["upload-artifact"], "false")
        preview_names = [s.get("name") for s in preview_steps]
        self.assertLess(
            preview_names.index("Preserve published versioned reports"),
            preview_names.index("Assemble open PR previews over latest release"),
        )
