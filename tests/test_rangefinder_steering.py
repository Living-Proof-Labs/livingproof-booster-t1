# SPDX-License-Identifier: Apache-2.0
"""Functional tests for head-mounted rangefinder sensors and reactive steering."""

from __future__ import annotations

import mujoco
import pytest

from lpl_t1 import controller
from lpl_t1.robot import T1Robot
from lpl_t1.steering import RANGE_SENSORS, RangefinderSteerer


def _obs_with_ranges(ranges: dict[str, float] | None = None) -> dict:
    names = controller.actuators()
    pose = controller.spec().default_pose
    sensor_values: dict[str, list[float]] = {
        "local_linvel": [0.0, 0.0, 0.0],
        "gyro": [0.0, 0.0, 0.0],
        "orientation": [1.0, 0.0, 0.0, 0.0],
    }
    if ranges is not None:
        for key, value in ranges.items():
            sensor_values[key] = [float(value)]
    return {
        "sensors": sensor_values,
        "joints": {
            name: {"position": float(value), "velocity": 0.0} for name, value in zip(names, pose)
        },
    }


def test_described_model_rangefinders_measure_surrounding_walls_without_self_occlusion():
    """Attached into a box enclosure, all five rangefinders report unobstructed wall distances."""
    described = T1Robot().model()
    child = mujoco.MjSpec.from_file(described.path)
    world = mujoco.MjSpec.from_string(
        """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 0.1"/>
            <geom name="wall_front" type="box" pos="2.0 0 1.25" size="0.05 3.0 1.25"/>
            <geom name="wall_left"  type="box" pos="0 1.0 1.25" size="3.0 0.05 1.25"/>
            <geom name="wall_right" type="box" pos="0 -1.5 1.25" size="3.0 0.05 1.25"/>
          </worldbody>
        </mujoco>
        """
    )
    frame = world.worldbody.add_frame(pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    world.attach(child, frame=frame, prefix="")
    compiled = world.compile()
    data = mujoco.MjData(compiled)
    key_id = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_KEY, described.keyframe)
    mujoco.mj_resetDataKeyframe(compiled, data, key_id)
    mujoco.mj_forward(compiled, data)

    readings = {}
    for name in RANGE_SENSORS:
        sensor = compiled.sensor(name)
        assert int(sensor.type[0]) == int(mujoco.mjtSensor.mjSENS_RANGEFINDER)
        readings[name] = float(data.sensordata[int(sensor.adr[0])])

    # Sites sit on Trunk at x=+0.06, y=0.0, z=+0.55 above base.
    assert readings["range_front"] == pytest.approx(1.89, abs=0.1)
    assert readings["range_left"] == pytest.approx(0.95, abs=0.1)
    assert readings["range_right"] == pytest.approx(1.45, abs=0.1)
    assert readings["range_front_left"] > readings["range_left"]
    assert readings["range_front_right"] > readings["range_right"]


def test_steerer_passes_through_without_ranges_or_in_open_space():
    steerer = RangefinderSteerer()
    cmd = [0.5, 0.0, 0.0]
    assert steerer.steer({"sensors": {}}, cmd) == cmd
    open_space = {"sensors": {name: [-1.0] for name in RANGE_SENSORS}}
    assert steerer.steer(open_space, cmd) == cmd
    assert steerer.steer(open_space, [0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    assert steerer.steer(open_space, [-0.5, 0.0, 0.0]) == [-0.5, 0.0, 0.0]
    explicit_turn = {"sensors": {name: [0.8] for name in RANGE_SENSORS}}
    assert steerer.steer(explicit_turn, [0.5, 0.0, 0.3]) == [0.5, 0.0, 0.3]


def test_steerer_turns_left_when_blocked_ahead_and_open_left():
    steerer = RangefinderSteerer()
    sensors = {
        "sensors": {
            "range_front": [1.0],
            "range_front_left": [3.5],
            "range_front_right": [1.1],
            "range_left": [3.5],
            "range_right": [0.75],
        }
    }
    vx, vy, yaw = steerer.steer(sensors, [0.5, 0.0, 0.0])
    assert vx == 0.0
    assert vy == 0.0
    assert yaw > 0.5


def test_steerer_turns_right_symmetrically_when_blocked_ahead_and_open_right():
    steerer = RangefinderSteerer()
    sensors = {
        "sensors": {
            "range_front": [1.0],
            "range_front_left": [1.1],
            "range_front_right": [3.5],
            "range_left": [0.75],
            "range_right": [3.5],
        }
    }
    vx, vy, yaw = steerer.steer(sensors, [0.5, 0.0, 0.0])
    assert vx == 0.0
    assert vy == 0.0
    assert yaw < -0.5


def test_steerer_centers_gently_between_unequal_side_walls_when_clear_ahead():
    steerer = RangefinderSteerer()
    closer_to_right = {
        "sensors": {
            "range_front": [-1.0],
            "range_front_left": [1.4],
            "range_front_right": [0.8],
            "range_left": [1.0],
            "range_right": [0.5],
        }
    }
    vx, vy, yaw = steerer.steer(closer_to_right, [0.5, 0.0, 0.0])
    assert vx == pytest.approx(0.5)
    assert vy == 0.0
    assert 0.0 < yaw <= 0.45


def test_t1_control_produces_distinct_targets_for_left_vs_right_opening():
    open_left = _obs_with_ranges(
        {
            "range_front": 1.0,
            "range_front_left": 3.5,
            "range_front_right": 1.1,
            "range_left": 3.5,
            "range_right": 0.75,
        }
    )
    open_right = _obs_with_ranges(
        {
            "range_front": 1.0,
            "range_front_left": 1.1,
            "range_front_right": 3.5,
            "range_left": 0.75,
            "range_right": 3.5,
        }
    )
    left_targets = T1Robot().control(open_left, {"velocity_command": [0.5, 0.0, 0.0]})
    right_targets = T1Robot().control(open_right, {"velocity_command": [0.5, 0.0, 0.0]})
    diffs = [abs(left_targets[k] - right_targets[k]) for k in left_targets]
    assert max(diffs) > 1e-3
