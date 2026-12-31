# Verification and publication

The docs workflow checks generated HTML links and fragments, revision metadata,
and shared brand inclusion, and retains a review artifact for 14 days. It does
not execute robot trials, grade capabilities, or measure software coverage.

The [Test workflow](https://github.com/Living-Proof-Labs/livingproof-booster-t1/actions/workflows/test.yml) records the MuJoCo trial described below.
This repository publishes the `t1` provider and the stock and Playground configuration records.
The installed provider does not select a world or scenario or store run evidence.
A successful documentation build is not a passing robot grade. This manual does
not embed scenario results or measured coverage. Native CLI/API generation is
not part of this initial manual; the existing source and guide remain available.
These are explicit remaining recipe-adoption gaps, not claims of full compliance.

## Recorded trial

The `Verify the T1 robot` job records one MuJoCo run of the `t1` robot on pull requests and main. The recorded trial is set in `verifier/verifier.json`. It names a scenario and its world (copies under `verifier/catalog`), and uses this repository's own `robot.json` and configuration profile, at 0.5 m/s for the scenario's 27 s limit. The scenario evaluator grades the run alongside Run Integrity, so the run has a scenario and a PASS or FAIL verdict. Only CI reads that config; the package itself still does not select a world or a scenario.

## Deployment prerequisites and acceptance

The `Repository manual` workflow builds PR previews and publishes only from
`main`, after a successful build. An authorized maintainer must have configured
GitHub Pages to use GitHub Actions and allowed the `github-pages` deployment
environment. The workflow does not change those settings. Merge authorization
is separate from deployment authorization.

The intended URL is https://docs.livingprooflabs.com/livingproof-booster-t1/.
It is not a verified live destination until deployment succeeds. After deployment,
match `build.json` to the deployed commit, follow README to manual, check desktop,
mobile, keyboard navigation, deep-link reload and search for `playground`, and
open a result. Check Documentation home, Source, Help and License destinations.
Only then replace the README's pending source link with the verified live URL
and coordinate the organization directory entry.

## Versioned reports

Each release publishes the tested T1 verification run at
[Reports by version](https://docs.livingprooflabs.com/livingproof-booster-t1/reports/),
with stable per-version links (while retained) at
`/livingproof-booster-t1/reports/<version>/index.html#run=<uuid>` alongside the
rolling scenario overlay at `/livingproof-booster-t1/scenarios/`. Earlier
versions are carried forward from the live site using the default retention
limit of 10 versions and the 950 MB site size guard. Pull request preview
deployments, default-branch scenario overlay refreshes, and manual replays
without a `Test` run ID/attempt preserve the published versioned reports
directory without altering release report links.

First versioned release report:
[v4.7.0 (`01a2cc5f-76a7-717a-b337-0c635f5667bb`, `PASS`)](https://docs.livingprooflabs.com/livingproof-booster-t1/reports/4.7.0/index.html#run=01a2cc5f-76a7-717a-b337-0c635f5667bb)
(published by [Release run 52976671281](https://github.com/Living-Proof-Labs/livingproof-booster-t1/actions/runs/52976671281)
from [Test run 52976458282](https://github.com/Living-Proof-Labs/livingproof-booster-t1/actions/runs/52976458282)).
