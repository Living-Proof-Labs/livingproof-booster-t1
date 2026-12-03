# SPDX-License-Identifier: Apache-2.0
"""The exact runner and parameter sources that evidence tests put in caller locks.

livingproof-sim-mujoco v3.4.1 refuses a lock with no ``sources.parameters``: pins.json
and the vendored parameter file are no longer a fallback (livingproof-verification#119).
A real run has the verifier place the declared file inside this repository. Here the
byte copy the simulator vendors is placed under ``.cache`` (git-ignored, like the pinned
files) and named by path and sha256, exactly as a verification lock records it.
"""

import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path
import re
import shutil

from lpl_t1 import ROOT

DECLARED = ROOT / ".cache" / "declared-parameters"


def parameters_source(source: Path) -> dict:
    """Copy the parameter file at ``source`` into the repository and return its lock entry."""
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    dest = DECLARED / digest / "parameters.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    return {"path": dest.relative_to(ROOT).as_posix(), "sha256": digest}


def runner_release() -> dict[str, str]:
    """Read the installed registry artifact's build identity, not VCS install metadata."""
    name = "livingproof-sim-mujoco"
    dist = distribution(name)
    (record,) = (
        path
        for path in dist.files or ()
        if path.as_posix() == "livingproof_sim_mujoco/_build_provenance.json"
    )
    build = json.loads(dist.locate_file(record).read_text(encoding="utf-8"))
    assert build["format_version"] == 1 and build["distribution"] == name
    assert build["package_version"] == dist.version
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", dist.version)

    identity = build["identity"]
    assert identity["base_version"] == dist.version
    assert identity["state"] == "clean" and identity["history"] == "tagged"
    assert identity["distance"] == 0
    commit = identity["commit"]
    assert re.fullmatch(r"[0-9a-f]{40}", commit) and commit != "0" * 40
    return {"tag": f"v{dist.version}", "commit": commit}
