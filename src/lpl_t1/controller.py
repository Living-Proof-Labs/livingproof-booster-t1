# SPDX-License-Identifier: Apache-2.0
"""The Playground T1 controller from plain numbers: no simulator, no ``mujoco``, no ``torch``.

The pinned ``t1_policy.onnx`` (``pins.json``) runs through :class:`lpl_t1.policy.PolicyRunner`,
configured from ``configurations/playground.json``. The observation has 85 values: local
linear velocity, gyro, gravity, command, joint position minus the home pose and joint
velocity with the two head joints zeroed, last action, then ``[cos, sin]`` of the two foot
phases. Gravity comes from the ``orientation`` sensor, a ``framequat`` of the ``imu`` site.
Joint and actuator names are read from the pinned MJCF in actuator order. The robot acts
on every control call (the simulator owns the physics step). The profile's ``first_tick``
9 and the decimation of 10 describe Playground's own loop, not this one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import quoteattr

from lpl_t1 import ROOT, RUNTIME_ROOT_ENV
from lpl_t1.pins import load_pins, local, sha256
from lpl_t1.policy import ObsTerm, PolicyRunner, PolicySpec
from lpl_t1.steering import (
    RANGE_SENSOR_BODY,
    RANGE_SENSOR_SITES,
    RANGE_SENSORS,
    RANGE_SITE_POS,
)

CONFIGURATION = "playground"
POLICY = "mujoco_playground/experimental/sim2sim/onnx/t1_policy.onnx"
MODEL = "mujoco_playground/_src/locomotion/t1/xmls/t1_mjx_feetonly.xml"
SCENE = "mujoco_playground/_src/locomotion/t1/xmls/scene_mjx_feetonly_flat_terrain.xml"
# Written under the runtime root. The pinned robot file stays unchanged.
MODEL_DESCRIPTION_DIR = Path(".cache") / "t1-model"
PIN_GROUP = "playground"
BASE_BODY = "Trunk"
KEYFRAME = "home"
ACTUATOR_COUNT = 23
OBSERVATION_SIZE = 85

# Model sensors the controller reads (names in t1_mjx_feetonly.xml).
LINVEL_SENSOR = "local_linvel"
GYRO_SENSOR = "gyro"
ORIENTATION_SENSOR = "orientation"
IMU_SENSORS = (LINVEL_SENSOR, GYRO_SENSOR, ORIENTATION_SENSOR)
SENSORS = (*IMU_SENSORS, *RANGE_SENSORS)


def configuration(root: Path = ROOT) -> dict:
    """The Playground configuration profile, read as data."""
    return json.loads((Path(root) / "configurations" / f"{CONFIGURATION}.json").read_text())


def pinned(path: str, root: Path = ROOT) -> tuple[Path, str]:
    """The local path of a pinned Playground file and the sha256 ``pins.json`` records."""
    group = load_pins(root)["groups"][PIN_GROUP]
    return local(PIN_GROUP, path, root), group["files"][path]["sha256"]


def _missing(kind: str, path: Path) -> FileNotFoundError:
    return FileNotFoundError(
        f"Pinned {kind} {path} is missing. Prepare the T1 runtime with "
        f"`python -m lpl_t1.runtime <new directory> --fetch` and set {RUNTIME_ROOT_ENV} to it."
    )


def _actuator_pairs(root: Path = ROOT) -> tuple[tuple[str, str], ...]:
    """``(actuator name, joint name)`` in the pinned MJCF's actuator order."""
    robot_xml, digest = pinned(MODEL, root)
    if not robot_xml.is_file():
        raise _missing("model", robot_xml)
    if sha256(robot_xml) != digest:
        raise RuntimeError(f"{robot_xml} does not match its pins.json sha256")
    actuator = ET.parse(robot_xml).getroot().find("actuator")
    if actuator is None:
        raise ValueError(f"{robot_xml} has no actuator block")
    pairs = []
    for element in actuator:
        name, joint = element.get("name"), element.get("joint")
        if not name or not joint:
            raise ValueError(f"{robot_xml} has an actuator without a name and a joint")
        pairs.append((name, joint))
    if len(pairs) != ACTUATOR_COUNT:
        raise ValueError(f"{robot_xml} has {len(pairs)} actuators, expected {ACTUATOR_COUNT}")
    return tuple(pairs)


def joints(root: Path = ROOT) -> tuple[str, ...]:
    """Joint names in actuator order."""
    return tuple(joint for _name, joint in _actuator_pairs(root))


def actuators(root: Path = ROOT) -> tuple[str, ...]:
    """Actuator names in the pinned MJCF's actuator order."""
    return tuple(name for name, _joint in _actuator_pairs(root))


def scene_keyframe(root: Path = ROOT) -> tuple[list[float], list[float]]:
    """``qpos`` and ``ctrl`` of the pinned scene's ``home`` keyframe.

    The robot MJCF has no keyframe. Playground defines ``home`` on the flat-terrain
    scene that includes that file. The numbers come from the pinned scene file.
    """
    scene_xml, digest = pinned(SCENE, root)
    if not scene_xml.is_file():
        raise _missing("scene", scene_xml)
    if sha256(scene_xml) != digest:
        raise RuntimeError(f"{scene_xml} does not match its pins.json sha256")
    chosen = None
    for item in ET.parse(scene_xml).getroot().findall("./keyframe/key"):
        if item.get("name") == KEYFRAME:
            chosen = item
            break
    if chosen is None:
        raise ValueError(f"{scene_xml} has no {KEYFRAME!r} keyframe")
    qpos = [float(part) for part in (chosen.get("qpos") or "").split()]
    ctrl = [float(part) for part in (chosen.get("ctrl") or "").split()]
    if len(qpos) != 7 + ACTUATOR_COUNT or len(ctrl) != ACTUATOR_COUNT:
        raise ValueError(
            f"{scene_xml} {KEYFRAME} keyframe has qpos {len(qpos)} and ctrl {len(ctrl)}"
        )
    return qpos, ctrl


def spec(root: Path = ROOT) -> PolicySpec:
    conf = configuration(root)
    settings = conf["settings"]
    observation = settings["observation"]
    if (observation["linvel_sensor"], observation["gyro_sensor"]) != (LINVEL_SENSOR, GYRO_SENSOR):
        raise ValueError("the Playground observation sensors are not the T1 IMU sensors")
    if observation["size"] != OBSERVATION_SIZE:
        raise ValueError(f"observation size {observation['size']} is not {OBSERVATION_SIZE}")
    joint_names = list(joints(root))
    actuator_names = list(actuators(root))
    qpos, _ctrl = scene_keyframe(root)
    default_pose = qpos[7:]
    if len(default_pose) != len(joint_names):
        raise ValueError("the home pose does not match the MJCF actuators")
    zeroed = set(observation["zeroed_joints"])
    missing = zeroed - set(joint_names)
    if missing:
        raise ValueError(f"zeroed joints are not in the MJCF: {sorted(missing)}")
    mask = [0.0 if name in zeroed else 1.0 for name in joint_names]
    return PolicySpec(
        joints=joint_names,
        actuators=actuator_names,
        default_pose=default_pose,
        action_scale=settings["action_scale"],
        decimation=1,
        first_tick=0,
        obs=[
            ObsTerm("sensor", LINVEL_SENSOR),
            ObsTerm("sensor", GYRO_SENSOR),
            ObsTerm("gravity", ORIENTATION_SENSOR),
            ObsTerm("command"),
            ObsTerm("joint_pos", scale=mask),
            ObsTerm("joint_vel", scale=mask),
            ObsTerm("last_action"),
            ObsTerm("phase"),
        ],
        gait_hz=settings["gait_hz"],
        gait_offsets=list(settings["gait_offsets_rad"]),
        phase_order="cos_sin",
        actuation="position",
    )


def control_dt_s(root: Path = ROOT) -> float:
    return float(configuration(root)["settings"]["ctrl_dt_s"])


def _numbers(values) -> str:
    return " ".join(format(float(value), ".12g") for value in values)


def _described_xml_from_pinned(robot_xml: Path, qpos: str, ctrl: str) -> str:
    """Build the self-contained MJCF adding rangefinder sites/sensors and the keyframe."""
    tree = ET.parse(robot_xml)
    xml_root = tree.getroot()
    xml_dir = robot_xml.parent.resolve()
    for element in xml_root.iter():
        file_attr = element.attrib.get("file")
        if file_attr and not Path(file_attr).is_absolute():
            element.attrib["file"] = (xml_dir / file_attr).resolve().as_posix()

    sensor_body = xml_root.find(f".//body[@name={RANGE_SENSOR_BODY!r}]")
    if sensor_body is None:
        raise ValueError(f"pinned model {robot_xml} has no body named {RANGE_SENSOR_BODY!r}")
    for name, zaxis in RANGE_SENSOR_SITES:
        ET.SubElement(
            sensor_body,
            "site",
            name=name,
            pos=RANGE_SITE_POS,
            zaxis=zaxis,
            size="0.01",
        )

    sensor_block = xml_root.find("sensor")
    if sensor_block is None:
        sensor_block = ET.SubElement(xml_root, "sensor")
    for name, _ in RANGE_SENSOR_SITES:
        ET.SubElement(sensor_block, "rangefinder", name=name, site=name)

    keyframe_block = ET.SubElement(xml_root, "keyframe")
    ET.SubElement(keyframe_block, "key", name=KEYFRAME, qpos=qpos, ctrl=ctrl)

    serialized = ET.tostring(xml_root, encoding="unicode")
    return f"<!-- source: {robot_xml.resolve().as_posix()} -->\n{serialized}\n"


def described_model(root: Path = ROOT) -> tuple[Path, str]:
    """The MJCF a simulator loads: the pinned robot file plus the ``home`` keyframe.

    The pinned ``t1_mjx_feetonly.xml`` has no keyframes. Playground defines ``home``
    on the scene that includes that file, and that scene also adds a floor. This
    description includes the pinned robot file and adds the keyframe. It does not
    include the scene. A simulator that loads the returned path finds the keyframe
    the model names. The description is written under the runtime root. The pinned
    robot file is not copied.
    """
    robot_xml, _digest = pinned(MODEL, root)
    qpos, ctrl = scene_keyframe(root)
    qpos_str = _numbers(qpos)
    ctrl_str = _numbers(ctrl)
    if robot_xml.is_file():
        body = _described_xml_from_pinned(robot_xml, qpos_str, ctrl_str)
    else:
        body = (
            '<mujoco model="t1">\n'
            f"  <include file={quoteattr(robot_xml.resolve().as_posix())}/>\n"
            "  <keyframe>\n"
            f"    <key name={quoteattr(KEYFRAME)} qpos={quoteattr(qpos_str)} "
            f"ctrl={quoteattr(ctrl_str)}/>\n"
            "  </keyframe>\n"
            "</mujoco>\n"
        )
    raw = body.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    directory = Path(root) / MODEL_DESCRIPTION_DIR
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{digest}.xml"
    if not dest.is_file() or sha256(dest) != digest:
        temporary = dest.with_suffix(".xml.tmp")
        temporary.write_bytes(raw)
        temporary.replace(dest)
    return dest, digest


def runner(root: Path = ROOT) -> PolicyRunner:
    """A fresh runner for the pinned policy; refuses a missing or altered policy file."""
    path, digest = pinned(POLICY, root)
    if not path.is_file():
        raise _missing("policy", path)
    if sha256(path) != digest:
        raise RuntimeError(f"{path} does not match its pins.json sha256")
    return PolicyRunner(path, spec(root), control_dt_s(root))
