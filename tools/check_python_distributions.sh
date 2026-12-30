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
# Directly verify both archives carry every exact pinned asset before installing, so an
# sdist install cannot silently fall back to fetching from GitHub.
python3 - "$source" "$dist/livingproof_booster_t1-$version-py3-none-any.whl" \
  "$dist/livingproof_booster_t1-$version.tar.gz" <<'PY'
import hashlib
import json
from pathlib import Path
import stat
import sys
import tarfile
import zipfile

repo, wheel, sdist = map(Path, sys.argv[1:4])
pins_doc = json.loads((repo / "pins.json").read_text(encoding="utf-8"))
expected = {
    f"{group_name}/{rel_path}": (entry["bytes"], entry["sha256"])
    for group_name, group in pins_doc["groups"].items()
    for rel_path, entry in group["files"].items()
}

with zipfile.ZipFile(wheel) as zf:
    infos = {info.filename: info for info in zf.infolist()}
    expected_wheel = {f"lpl_t1/_assets/{key}" for key in expected}
    actual_wheel_files = {
        name for name, info in infos.items() if name.startswith("lpl_t1/_assets/") and not info.is_dir()
    }
    extra_wheel = sorted(actual_wheel_files - expected_wheel)
    assert not extra_wheel, f"wheel has unexpected extra bundled assets: {extra_wheel}"
    for key, (size, digest) in expected.items():
        member = f"lpl_t1/_assets/{key}"
        info = infos.get(member)
        assert info is not None and not info.is_dir(), f"wheel missing bundled asset {member}"
        mode = (info.external_attr >> 16) & 0o170000
        assert mode != stat.S_IFLNK, f"wheel bundled asset is a symlink: {member}"
        payload = zf.read(member)
        assert len(payload) == size, f"wheel {member}: expected {size} bytes, got {len(payload)}"
        assert hashlib.sha256(payload).hexdigest() == digest, f"wheel {member}: sha256 mismatch"

with tarfile.open(sdist, "r:gz") as tf:
    members = {m.name: m for m in tf.getmembers()}
    prefix = sdist.name.removesuffix(".tar.gz")
    asset_prefix = f"{prefix}/src/lpl_t1/_assets/"
    expected_sdist = {f"{asset_prefix}{key}" for key in expected}
    actual_sdist_files = {
        name for name, member in members.items() if name.startswith(asset_prefix) and not member.isdir()
    }
    extra_sdist = sorted(actual_sdist_files - expected_sdist)
    assert not extra_sdist, f"sdist has unexpected extra bundled assets: {extra_sdist}"
    for key, (size, digest) in expected.items():
        member_name = f"{asset_prefix}{key}"
        member = members.get(member_name)
        assert member is not None and member.isfile(), f"sdist missing bundled asset {member_name}"
        extracted = tf.extractfile(member)
        assert extracted is not None
        payload = extracted.read()
        assert len(payload) == size, f"sdist {member_name}: expected {size} bytes, got {len(payload)}"
        assert hashlib.sha256(payload).hexdigest() == digest, f"sdist {member_name}: sha256 mismatch"
print(f"Verified all {len(expected)} pinned assets inside wheel and sdist archives.")
PY

for name in "livingproof_booster_t1-$version-py3-none-any.whl" "livingproof_booster_t1-$version.tar.gz"; do
  envdir="$(mktemp -d "$temp/venv.XXXXXX")"
  UV_PROJECT_ENVIRONMENT="$envdir" uv sync --project "$source" --locked --no-dev --no-install-project
  env -u LPL_T1_ASSET_CACHE uv pip install --python "$envdir/bin/python" --no-deps "$dist/$name"
  uv pip check --python "$envdir/bin/python"
  runtime="$temp/runtime-$name"
  compat_runtime="$temp/runtime-compat-$name"
  (
    cd "$temp"
    env -u LIVINGPROOF_BOOSTER_T1_ROOT "$envdir/bin/python" -I - "$source" "$version" <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

import lpl_t1
from lpl_t1 import BUNDLED_ASSETS, ROOT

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
assert BUNDLED_ASSETS.is_dir(), BUNDLED_ASSETS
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
    env -u LIVINGPROOF_BOOSTER_T1_ROOT "$envdir/bin/python" -I - "$runtime" "$compat_runtime" <<'PY'
import socket
import subprocess
import sys


def _block_network(*args, **kwargs):
    raise RuntimeError(f"Unexpected network or subprocess call attempted: {args!r}")


socket.create_connection = _block_network
socket.getaddrinfo = _block_network
socket.socket.connect = _block_network
socket.socket.connect_ex = _block_network
socket.socket.sendto = _block_network
socket.socket.sendmsg = _block_network
subprocess.Popen = _block_network

from lpl_t1.runtime import main as runtime_main

assert runtime_main([sys.argv[1]]) == 0
assert runtime_main([sys.argv[2], "--fetch", "--group", "playground", "--group", "menagerie"]) == 0
PY
    LIVINGPROOF_BOOSTER_T1_ROOT="$runtime" "$envdir/bin/python" -I - "$runtime" <<'PY'
import json
import math
from pathlib import Path
import socket
import subprocess
import sys


def _block_network(*args, **kwargs):
    raise RuntimeError(f"Unexpected network or subprocess call attempted: {args!r}")


socket.create_connection = _block_network
socket.getaddrinfo = _block_network
socket.socket.connect = _block_network
socket.socket.connect_ex = _block_network
socket.socket.sendto = _block_network
socket.socket.sendmsg = _block_network
subprocess.Popen = _block_network

from lpl_t1 import pins
from lpl_t1.robot import make_robot

runtime = Path(sys.argv[1])
groups = json.loads((runtime / "pins.json").read_text(encoding="utf-8"))["groups"].values()
verified = pins.verify(runtime)
assert len(verified) == sum(len(group["files"]) for group in groups)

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
print(f"Verified offline prepare, {len(verified)} pinned assets, and 23 finite actuator targets.")
PY
  )
done
