#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Smoke both original archives with the pinned CPU environment and tagged robot inputs.
set -euo pipefail
source="$(realpath "$1")"
dist="$(realpath "$2")"
version="$3"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(\.dev[0-9]+)?$ ]]
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT

python3 - "$source/uv.lock" <<'PYTHON'
from pathlib import Path
import sys
import tomllib

lock = tomllib.loads(Path(sys.argv[1]).read_text())
public = "https://pypi.org/simple"
cpu = "https://download.pytorch.org/whl/cpu"
for package in lock["package"]:
    if package["name"] == "livingproof-booster-t1":
        continue
    expected = {cpu} if package["name"] == "torch" else {public}
    if package["source"].get("registry") not in expected:
        raise SystemExit(f"Unexpected registry source for {package['name']} in the tagged lock")
PYTHON
for name in "livingproof_booster_t1-$version-py3-none-any.whl" "livingproof_booster_t1-$version.tar.gz"; do
  envdir="$(mktemp -d "$temp/venv.XXXXXX")"
  UV_PROJECT_ENVIRONMENT="$envdir" uv sync --project "$source" --locked --no-dev --no-install-project
  uv pip install --python "$envdir/bin/python" --no-deps "$dist/$name"
  uv pip check --python "$envdir/bin/python"
  (cd "$temp" && "$envdir/bin/python" -I - "$source" "$version" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

from livingproof_sim_mujoco import pins
from lpl_t1.adapter import T1
import torch

import lpl_t1

root = Path(sys.argv[1])
assert version("livingproof-booster-t1") == sys.argv[2]
# Both packages come from this fresh environment: not the checkout and not a copy bundled in the
# image that runs the check.
environment = Path(sys.prefix).resolve()
for module in (lpl_t1, pins):
    assert Path(module.__file__).resolve().is_relative_to(environment), module.__file__
assert torch.version.cuda is None
pins.fetch(root)
robot = T1()
robot.root = root
assert robot.id == "booster-t1"
for profile in ("stock", "playground"):
    assert robot.scene(profile).model.nbody > 1
PY
  )
done
