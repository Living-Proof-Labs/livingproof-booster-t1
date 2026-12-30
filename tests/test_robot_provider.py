# SPDX-License-Identifier: Apache-2.0
"""The ``t1`` provider: model(), control(), and no simulator import.

``tests/data/playground-reference-100.npz`` is a 100-tick trace from the deleted
``lpl_t1.playground_reference.OnnxController`` (the ``play_t1_joystick.py`` loop,
mujoco_playground 12ad7f3, ``data.qvel[6:].copy()``). The generator left with the
legacy adapter. This test replays that committed trace: a zero-command stretch,
then a non-zero command.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import textwrap
import tomllib

import mujoco
import numpy as np
import pytest
from livingproof_robot import (
    ControllableRobot,
    Robot,
    RobotModel,
    available_robots,
    load_robot,
)

from lpl_t1 import ROOT, controller
from lpl_t1.pins import sha256
from lpl_t1.robot import T1Robot, make_robot
from livingproof_robot import (
    RobotSchemaError,
    validate_command,
    validate_model,
    validate_observation_values,
    validate_targets,
)

# Radians. The policy runs in float32 and gravity is rebuilt from a quaternion.
ATOL = 1e-5
FORBIDDEN = ("mujoco", "torch", "livingproof_sim", "livingproof_sim_mujoco")
TRACE = ROOT / "tests" / "data" / "playground-reference-100.npz"


def _sensors(position=None):
    names = controller.actuators()
    pose = position if position is not None else controller.spec().default_pose
    return {
        "sensors": {
            "local_linvel": [0.0, 0.0, 0.0],
            "gyro": [0.0, 0.0, 0.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
        },
        "joints": {
            name: {"position": float(value), "velocity": 0.0} for name, value in zip(names, pose)
        },
    }


def _targets(targets):
    names = controller.actuators()
    assert list(targets) == list(names)
    return np.array([targets[name] for name in names])


def test_load_robot_t1_is_a_robot_and_a_controllable_robot():
    assert "t1" in available_robots()
    robot = load_robot("t1")
    assert isinstance(robot, Robot) and isinstance(robot, ControllableRobot)
    assert isinstance(robot, T1Robot)


def test_the_entry_point_is_declared_in_the_package_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["entry-points"]["livingproof.robots"] == {"t1": "lpl_t1.robot:make_robot"}
    assert project["requires-python"] == ">=3.12"


def test_runtime_materializes_offline_through_the_local_pins():
    """Asset preparation stays offline in this package and does not import the simulator."""
    source = (ROOT / "src/lpl_t1/runtime.py").read_text(encoding="utf-8")
    assert "livingproof_sim_mujoco" not in source
    assert "pins.fetch" not in source
    assert "validate_bundled_assets" in source
    assert "materialize" in source


def test_make_robot_takes_no_arguments_and_returns_a_fresh_robot():
    first, second = make_robot(), make_robot()
    assert first is not second
    with pytest.raises(TypeError):
        make_robot("t1")


def test_model_sha256_is_the_digest_of_the_file_and_it_includes_the_pinned_mjcf():
    model = T1Robot().model()
    assert isinstance(model, RobotModel)
    path = Path(model.path)
    assert path.is_file()
    assert path.is_relative_to(ROOT)
    assert controller.MODEL_DESCRIPTION_DIR in path.relative_to(ROOT).parents
    assert sha256(path) == model.sha256
    robot_xml, pinned = controller.pinned(controller.MODEL)
    assert robot_xml.name == "t1_mjx_feetonly.xml"
    assert sha256(robot_xml) == pinned
    text = path.read_text(encoding="utf-8")
    assert robot_xml.resolve().as_posix() in text
    assert controller.KEYFRAME in text


def test_the_described_model_stays_inside_a_prepared_runtime_root(tmp_path):
    (tmp_path / "pins.json").write_bytes((ROOT / "pins.json").read_bytes())
    (tmp_path / "configurations").mkdir()
    (tmp_path / "configurations/playground.json").write_bytes(
        (ROOT / "configurations/playground.json").read_bytes()
    )
    cache = ROOT / ".cache" / "playground"
    assert cache.is_dir()
    destination = tmp_path / ".cache" / "playground"
    destination.parent.mkdir()
    destination.symlink_to(cache, target_is_directory=True)
    model = T1Robot(tmp_path).model()
    path = Path(model.path)
    assert path.is_file() and path.is_relative_to(tmp_path)
    assert path.resolve() != controller.pinned(controller.MODEL, tmp_path)[0].resolve()


def test_model_fields_name_the_playground_t1():
    model = T1Robot().model()
    assert (model.format, model.base_body, model.keyframe) == ("mjcf", "Trunk", "home")
    assert model.control_dt_s == 0.02
    assert model.sensors == (
        "local_linvel",
        "gyro",
        "orientation",
        "range_front",
        "range_front_left",
        "range_front_right",
        "range_left",
        "range_right",
    )
    assert len(model.actuators) == 23 == len(set(model.actuators))


def test_actuator_names_follow_the_pinned_mjcf_and_exist_in_the_loaded_model():
    robot_xml, _digest = controller.pinned(controller.MODEL)
    described = T1Robot().model()
    compiled = mujoco.MjModel.from_xml_path(described.path)
    actuators = tuple(compiled.actuator(i).name for i in range(compiled.nu))
    assert described.actuators == actuators == controller.actuators()
    assert len(actuators) == 23
    for name in described.sensors:
        assert compiled.sensor(name).id >= 0
    orientation = compiled.sensor("orientation")
    assert int(orientation.type[0]) == int(mujoco.mjtSensor.mjSENS_FRAMEQUAT)
    assert compiled.site(int(orientation.objid[0])).name == "imu"
    assert compiled.body(controller.BASE_BODY).id >= 0
    assert robot_xml.resolve().as_posix() in Path(described.path).read_text(encoding="utf-8")


def test_home_keyframe_matches_the_pinned_scene_and_compiles_in_a_world():
    """A simulator loads ``model().path`` attached to a world and finds ``home``.

    The pinned robot file has no keyframes. The description adds the scene's
    ``home`` qpos and ctrl. An empty prefix keeps the robot's own names.
    """
    described = T1Robot().model()
    assert described.keyframe == "home"
    child = mujoco.MjSpec.from_file(described.path)
    world = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><geom name="floor" type="plane" size="0 0 1"/></worldbody></mujoco>'
    )
    frame = world.worldbody.add_frame(pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    world.attach(child, frame=frame, prefix="")
    compiled = world.compile()
    key_id = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_KEY, described.keyframe)
    assert key_id >= 0
    assert mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_BODY, described.base_body) >= 0
    for name in (*described.actuators, *described.sensors):
        kind = (
            mujoco.mjtObj.mjOBJ_ACTUATOR
            if name in described.actuators
            else mujoco.mjtObj.mjOBJ_SENSOR
        )
        assert mujoco.mj_name2id(compiled, kind, name) >= 0
    scene_path, _digest = controller.pinned(controller.SCENE)
    scene = mujoco.MjModel.from_xml_path(str(scene_path))
    scene_key = scene.key(described.keyframe).id
    assert np.allclose(compiled.key_qpos[key_id], scene.key_qpos[scene_key])
    assert np.allclose(compiled.key_ctrl[key_id], scene.key_ctrl[scene_key])
    qpos, ctrl = controller.scene_keyframe()
    assert np.allclose(scene.key_qpos[scene_key], qpos)
    assert np.allclose(scene.key_ctrl[scene_key], ctrl)


def test_the_spec_acts_every_call_and_zeroes_the_head_joints():
    spec = controller.spec()
    assert (spec.decimation, spec.first_tick, spec.action_scale) == (1, 0, 1.0)
    assert spec.actuation == "position"
    assert tuple(spec.joints) == tuple(spec.actuators) == controller.actuators()
    zeroed = set(controller.configuration()["settings"]["observation"]["zeroed_joints"])
    assert zeroed == {"AAHead_yaw", "Head_pitch"}
    for term in spec.obs:
        if term.kind in {"joint_pos", "joint_vel"}:
            held = [name for name, scale in zip(spec.joints, term.scale) if scale == 0.0]
            assert held == [name for name in spec.joints if name in zeroed]


def test_a_near_zero_command_holds_the_phase_at_pi(sensors):
    """play_t1_joystick.py holds the phase at pi when the command norm is below 0.01."""
    held = controller.runner().frame(sensors, [0.0, 0.0, 0.0])
    assert held.shape == (85,)
    assert np.allclose(held[-4:], [-1.0, -1.0, 0.0, 0.0], atol=ATOL)
    moving = controller.runner().frame(sensors, [0.5, 0.0, 0.0])
    assert not np.allclose(moving[-4:], held[-4:], atol=ATOL)


def test_runner_matches_the_playground_reference_trace():
    """100 ticks from ``lpl_t1.playground_reference.OnnxController`` (qvel copied).

    The first stretch is a zero command, so the phase hold is part of the oracle.
    The rest is a non-zero command on the same runner, so the gait continues.
    """
    assert TRACE.is_file(), TRACE
    trace = np.load(TRACE)
    commands = np.asarray(trace["command"], dtype=np.float64)
    assert commands.shape[0] == 100
    norms = np.linalg.norm(commands, axis=1)
    assert np.any(norms < 0.01) and np.any(norms >= 0.01)
    names = [str(name) for name in trace["joint_names"]]
    assert names == list(controller.actuators())
    runner = controller.runner()
    worst = 0.0
    for index, command in enumerate(commands):
        sensors = {
            "sensors": {
                "local_linvel": trace["linvel"][index].tolist(),
                "gyro": trace["gyro"][index].tolist(),
                "orientation": trace["orientation"][index].tolist(),
            },
            "joints": {
                name: {
                    "position": float(trace["joint_pos"][index, joint]),
                    "velocity": float(trace["joint_vel"][index, joint]),
                }
                for joint, name in enumerate(names)
            },
        }
        got = _targets(runner.act(sensors, command.tolist()))
        worst = max(worst, float(np.abs(got - trace["target"][index]).max()))
    assert worst <= ATOL


def test_t1_robot_control_closes_loop_with_real_policy_runner():
    """Verify T1Robot.control runs the real PolicyRunner with closed-loop command trimming."""
    trace = np.load(TRACE)
    commands = np.asarray(trace["command"], dtype=np.float64)
    names = [str(name) for name in trace["joint_names"]]
    norms = np.linalg.norm(commands, axis=1)
    first_active = int(np.flatnonzero(norms >= 0.01)[0])

    robot = T1Robot()
    first_active_diff = None
    later_diff = 0.0
    for index, command in enumerate(commands):
        sensors = {
            "sensors": {
                "local_linvel": trace["linvel"][index].tolist(),
                "gyro": trace["gyro"][index].tolist(),
                "orientation": trace["orientation"][index].tolist(),
            },
            "joints": {
                name: {
                    "position": float(trace["joint_pos"][index, joint]),
                    "velocity": float(trace["joint_vel"][index, joint]),
                }
                for joint, name in enumerate(names)
            },
        }
        got = _targets(robot.control(sensors, {"velocity_command": command.tolist()}))
        assert np.all(np.isfinite(got))
        diff = float(np.abs(got - trace["target"][index]).max())
        if index < first_active:
            assert diff <= ATOL
        elif index == first_active:
            first_active_diff = diff
        else:
            later_diff = max(later_diff, diff)

    assert first_active_diff is not None and first_active_diff <= ATOL
    assert later_diff > ATOL


@pytest.fixture(scope="module")
def sensors():
    return _sensors()


def test_zero_and_forward_commands_give_different_targets_on_the_same_sensors(sensors):
    still = _targets(T1Robot().control(sensors, {"velocity_command": [0.0, 0.0, 0.0]}))
    forward = _targets(T1Robot().control(sensors, {"velocity_command": [0.5, 0.0, 0.0]}))
    assert np.abs(still - forward).max() > 1e-3


def test_a_missing_command_means_zero(sensors):
    explicit = T1Robot().control(sensors, {"velocity_command": [0.0, 0.0, 0.0]})
    assert T1Robot().control(sensors, {}) == explicit
    assert T1Robot().control(sensors, None) == explicit


@pytest.mark.parametrize(
    "bad", [[0.5], [0.5, 0.0, 0.0, 0.0], "fast", [0.5, float("nan"), 0.0], 3.0]
)
def test_a_malformed_velocity_command_is_refused(sensors, bad):
    with pytest.raises(Exception, match="velocity_command"):
        T1Robot().control(sensors, {"velocity_command": bad})


def test_mujoco_is_installed_and_the_simulator_package_is_not():
    """The fresh-interpreter check is meaningful for mujoco, which the tests compile with.

    ``livingproof_sim_mujoco`` is not installed. A provider import of it fails the
    fresh-interpreter check, and this check fails if the suite starts depending on it.
    """
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import importlib.util; "
            "assert importlib.util.find_spec('mujoco') is not None; "
            "assert importlib.util.find_spec('livingproof_sim_mujoco') is None",
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


def test_importing_the_robot_in_a_fresh_interpreter_loads_no_simulator_or_torch(sensors):
    code = textwrap.dedent(
        f"""
        import json, sys
        import lpl_t1.robot
        robot = lpl_t1.robot.make_robot()
        robot.model()
        robot.control(json.loads(sys.argv[1]), {{"velocity_command": [0.5, 0.0, 0.0]}})
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in {FORBIDDEN!r})
        print(json.dumps(loaded))
        """
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, json.dumps(sensors)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == []


def test_capabilities_apply_and_observe():
    robot = T1Robot()
    assert [(item.name, item.version) for item in robot.capabilities()] == [("locomotion", "1.0")]
    assert robot.apply({"velocity_command": [0.0, 0.0, 0.0]}) is None
    first = robot.observe()
    assert first.time_s == 0.0 and first.values == {"actuator_targets": {}, "tick": 0}


def test_observe_returns_the_last_targets_and_the_tick(sensors):
    robot = T1Robot()
    targets = robot.control(sensors, {})
    robot.control(sensors, {})
    seen = robot.observe()
    assert seen.values["tick"] == 2 and seen.time_s == pytest.approx(0.04)
    assert set(seen.values["actuator_targets"]) == set(targets)
    assert seen.values["actuator_targets"] != targets


def test_a_missing_sensor_is_named(sensors):
    broken = {
        **sensors,
        "sensors": {key: value for key, value in sensors["sensors"].items() if key != "gyro"},
    }
    with pytest.raises(Exception, match="gyro"):
        T1Robot().control(broken, {})


def _prepared_runtime(tmp_path, *, policy: bytes | None):
    """A runtime root whose pinned files are copies, never the checkout cache."""
    (tmp_path / "pins.json").write_bytes((ROOT / "pins.json").read_bytes())
    (tmp_path / "configurations").mkdir()
    (tmp_path / "configurations/playground.json").write_bytes(
        (ROOT / "configurations/playground.json").read_bytes()
    )
    for relative in (controller.MODEL, controller.SCENE):
        source, _digest = controller.pinned(relative)
        destination = tmp_path / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    if policy is not None:
        source, _digest = controller.pinned(controller.POLICY)
        destination = tmp_path / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(policy)


def test_a_missing_policy_file_says_how_to_prepare_the_runtime(tmp_path):
    _prepared_runtime(tmp_path, policy=None)
    robot = T1Robot(tmp_path)
    assert robot.model().sha256
    with pytest.raises(FileNotFoundError, match="lpl_t1.runtime"):
        robot.control({}, {})


def test_an_altered_policy_file_is_refused(tmp_path):
    _prepared_runtime(tmp_path, policy=b"not the pinned policy")
    with pytest.raises(RuntimeError, match="sha256"):
        T1Robot(tmp_path).control({}, {})


def test_recovered_modules_name_their_source_commit():
    for module in ("pins", "policy"):
        source = (ROOT / "src" / "lpl_t1" / f"{module}.py").read_text(encoding="utf-8")
        assert "livingproof-sim-mujoco@124a0306e3acf1a30be2ac17a624f43eb6c931b3" in source


def test_dependency_floors_are_not_exact_pins():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for prefix in ("livingproof-robot", "onnxruntime", "numpy"):
        (requirement,) = [item for item in project["dependencies"] if item.startswith(prefix)]
        assert ">=" in requirement and "==" not in requirement


# --- the livingproof-robot schemas (livingproof-robot#25) ---------------------------------


def test_an_unknown_command_key_is_refused_before_the_policy_runs(tmp_path):
    robot = T1Robot(root=tmp_path)  # no runtime here: loading the policy would fail
    with pytest.raises(RobotSchemaError, match="'gait' was unexpected"):
        robot.control({}, {"gait": "walk"})


def test_an_unknown_apply_key_is_refused():
    with pytest.raises(RobotSchemaError, match="'anything' was unexpected"):
        T1Robot().apply({"anything": 1})


def test_real_control_io_passes_the_schemas(sensors):
    robot = T1Robot()
    command = {"velocity_command": [0.5, 0.0, 0.0]}
    validate_command(command)
    targets = robot.control(sensors, command)
    validate_targets(targets, robot.model())
    validate_observation_values(robot.observe())
    validate_model(robot.model())


def test_a_target_for_an_unknown_actuator_is_refused(sensors, monkeypatch):
    robot = T1Robot()
    robot.control(sensors, {})  # loads the policy runner
    monkeypatch.setattr(robot._runner, "act", lambda sensors, velocity: {"not_an_actuator": 0.0})
    with pytest.raises(RobotSchemaError, match="'not_an_actuator' not among the model's actuators"):
        robot.control(sensors, {})


def test_a_model_the_schema_rejects_is_refused(monkeypatch):
    monkeypatch.setattr(controller, "BASE_BODY", "")
    with pytest.raises(RobotSchemaError, match=r"robot_model\['base_body'\]"):
        T1Robot().model()


def test_an_observation_the_schema_rejects_is_refused():
    robot = T1Robot()
    robot._targets = {"x": float("nan")}
    with pytest.raises(RobotSchemaError, match=r"observation_values\['actuator_targets'\]\['x'\]"):
        robot.observe()
