#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Smoke both original archives in a fresh environment, without rebuilding release assets.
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
for package in lock["package"]:
    if package["name"] == "livingproof-booster-t1":
        continue
    if package["source"].get("registry") != public:
        raise SystemExit(f"Unexpected registry source for {package['name']} in the tagged lock")
PYTHON
for name in "livingproof_booster_t1-$version-py3-none-any.whl" "livingproof_booster_t1-$version.tar.gz"; do
  envdir="$(mktemp -d "$temp/venv.XXXXXX")"
  UV_PROJECT_ENVIRONMENT="$envdir" uv sync --project "$source" --locked --no-dev --no-install-project
  uv pip install --python "$envdir/bin/python" --no-deps "$dist/$name"
  uv pip check --python "$envdir/bin/python"
  runtime="$temp/runtime-$name"
  (
    cd "$temp"
    env -u LIVINGPROOF_BOOSTER_T1_ROOT "$envdir/bin/python" -I - "$source" "$version" <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

import lpl_t1
from lpl_t1 import ROOT

source, expected = Path(sys.argv[1]), sys.argv[2]
assert metadata.version("livingproof-booster-t1") == expected
installed = metadata.distribution("livingproof-booster-t1")
assert not any("@" in requirement.partition(";")[0] for requirement in installed.requires or ())
for name in ("mujoco", "livingproof-sim", "livingproof-sim-mujoco"):
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        continue
    raise SystemExit(f"{name} is installed")
environment = Path(sys.prefix).resolve()
assert Path(lpl_t1.__file__).resolve().is_relative_to(environment), lpl_t1.__file__
assert ROOT != source
for name in (
    "configurations/playground.json",
    "configurations/stock.json",
    "manifest.json",
    "pins.json",
    "robot.json",
    "runner.json",
):
    assert (ROOT / name).read_bytes() == (source / name).read_bytes(), name
expected_scenarios = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((source / "verifier" / "scenarios").glob("*.json"))
}
assert expected_scenarios, "no scenario configs found in verifier/scenarios"
matches = list(metadata.entry_points(group="livingproof.robot_scenarios", name="t1"))
assert len(matches) == 1, matches
scenario_dir = matches[0].load()()
scenario_configs = {
    entry.name[:-5]: json.loads(entry.read_text(encoding="utf-8"))
    for entry in sorted(scenario_dir.iterdir(), key=lambda item: item.name)
    if entry.name.endswith(".json")
}
assert scenario_configs == expected_scenarios
import livingproof_robot
if hasattr(livingproof_robot, "validate_scenario_configs"):
    assert livingproof_robot.validate_scenario_configs("t1") == expected_scenarios
print(f"Validated {len(scenario_configs)} packaged Booster T1 scenario configs.")
PY
    env -u LIVINGPROOF_BOOSTER_T1_ROOT "$envdir/bin/python" -m lpl_t1.runtime "$runtime" --fetch --group playground --group menagerie
    LIVINGPROOF_BOOSTER_T1_ROOT="$runtime" "$envdir/bin/python" -I - <<'PY'
import math

from lpl_t1.robot import make_robot

robot = make_robot()
model = robot.model()
sensors = {
    "sensors": {
        "local_linvel": [0.0, 0.0, 0.0],
        "gyro": [0.0, 0.0, 0.0],
        "orientation": [1.0, 0.0, 0.0, 0.0],
    },
    "joints": {name: {"position": 0.0, "velocity": 0.0} for name in model.actuators},
}
targets = robot.control(sensors, {"velocity_command": [0.2, 0.0, 0.0]})
if list(targets) != list(model.actuators) or len(targets) != 23:
    raise SystemExit(f"expected 23 actuator targets, got {list(targets)}")
if not all(type(value) is float and math.isfinite(value) for value in targets.values()):
    raise SystemExit("actuator targets must be finite floats")
PY
  )
done
