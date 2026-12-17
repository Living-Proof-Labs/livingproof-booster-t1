# SPDX-License-Identifier: Apache-2.0
"""Unit tests for closed-loop inertial measurement unit (IMU) velocity and heading tracking."""

from __future__ import annotations

import math

import pytest

from lpl_t1.policy import PolicyError
from lpl_t1.tracking import MAX_VX, MAX_VY, MAX_WZ, ZERO_COMMAND_NORM, VelocityTracker


def _quat_from_yaw(yaw_rad: float) -> list[float]:
    half = 0.5 * yaw_rad
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _sensors(
    *,
    local_linvel: list[float] | tuple[float, float, float] = (0.5, 0.0, 0.0),
    gyro: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    orientation: list[float] | tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> dict[str, dict[str, list[float]]]:
    return {
        "sensors": {
            "local_linvel": list(local_linvel),
            "gyro": list(gyro),
            "orientation": list(orientation),
        }
    }


@pytest.mark.parametrize("bad_dt", [0.0, -0.02, math.inf, math.nan])
def test_tracker_requires_positive_control_dt(bad_dt: float) -> None:
    with pytest.raises(ValueError, match="control_dt_s"):
        VelocityTracker(bad_dt)


def test_first_active_tick_anchors_yaw_and_passes_command_through() -> None:
    tracker = VelocityTracker(0.02)
    initial = _sensors(local_linvel=(0.1, -0.2, 0.0), orientation=_quat_from_yaw(1.2))
    assert tracker.track(initial, [0.5, 0.1, -0.2]) == [0.5, 0.1, -0.2]


def test_zero_command_passes_through_and_resets_accumulated_state() -> None:
    tracker = VelocityTracker(0.02)
    cmd = [0.5, 0.0, 0.0]
    assert tracker.track(_sensors(), cmd) == cmd

    drifted = _sensors(
        local_linvel=(0.3, 0.25, 0.0), gyro=(0.0, 0.0, 0.4), orientation=_quat_from_yaw(0.2)
    )
    for _ in range(10):
        trimmed = tracker.track(drifted, cmd)
    assert trimmed[1] < 0.0
    assert trimmed[2] < 0.0

    small = [0.005, 0.0, 0.0]
    assert tracker.track(drifted, small) == small
    assert tracker.track(_sensors(), [0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]

    # Next non-zero tick must anchor fresh with zero leftover integral bias.
    assert tracker.track(drifted, cmd) == cmd


def test_left_and_right_drift_suppression_is_symmetric() -> None:
    cmd = [0.5, 0.0, 0.0]

    left_tracker = VelocityTracker(0.02)
    left_tracker.track(_sensors(), cmd)
    left_step = _sensors(
        local_linvel=(0.5, 0.15, 0.0), gyro=(0.0, 0.0, 0.2), orientation=_quat_from_yaw(0.05)
    )
    for _ in range(30):
        left_out = left_tracker.track(left_step, cmd)

    right_tracker = VelocityTracker(0.02)
    right_tracker.track(_sensors(), cmd)
    right_step = _sensors(
        local_linvel=(0.5, -0.15, 0.0), gyro=(0.0, 0.0, -0.2), orientation=_quat_from_yaw(-0.05)
    )
    for _ in range(30):
        right_out = right_tracker.track(right_step, cmd)

    assert left_out[1] < -0.05
    assert left_out[2] < -0.05
    assert right_out[1] == pytest.approx(-left_out[1])
    assert right_out[2] == pytest.approx(-left_out[2])


def test_forward_lag_and_lead_trim_vx_appropriately() -> None:
    cmd = [0.5, 0.0, 0.0]

    slow = VelocityTracker(0.02)
    slow.track(_sensors(local_linvel=(0.3, 0.0, 0.0)), cmd)
    for _ in range(25):
        slow_out = slow.track(_sensors(local_linvel=(0.3, 0.0, 0.0)), cmd)

    fast = VelocityTracker(0.02)
    fast.track(_sensors(local_linvel=(0.7, 0.0, 0.0)), cmd)
    for _ in range(25):
        fast_out = fast.track(_sensors(local_linvel=(0.7, 0.0, 0.0)), cmd)

    assert slow_out[0] > 0.5
    assert fast_out[0] < 0.5


@pytest.mark.parametrize("initial_yaw", [0.0, 0.5 * math.pi, -0.75 * math.pi, 0.98 * math.pi])
def test_tracking_is_invariant_to_initial_heading_and_pi_wrap(initial_yaw: float) -> None:
    cmd = [0.5, 0.0, 0.0]
    tracker = VelocityTracker(0.02)
    tracker.track(
        _sensors(local_linvel=(0.5, 0.0, 0.0), orientation=_quat_from_yaw(initial_yaw)), cmd
    )

    for _ in range(20):
        clean_out = tracker.track(
            _sensors(local_linvel=(0.5, 0.0, 0.0), orientation=_quat_from_yaw(initial_yaw)),
            cmd,
        )
    assert clean_out == pytest.approx(cmd, abs=1e-9)

    drift_tracker = VelocityTracker(0.02)
    drift_tracker.track(
        _sensors(local_linvel=(0.5, 0.0, 0.0), orientation=_quat_from_yaw(initial_yaw)), cmd
    )
    for _ in range(15):
        drifted_out = drift_tracker.track(
            _sensors(
                local_linvel=(0.5, 0.12, 0.0),
                gyro=(0.0, 0.0, 0.15),
                orientation=_quat_from_yaw(initial_yaw + 0.06),
            ),
            cmd,
        )
    assert drifted_out[1] < -0.02
    assert drifted_out[2] < -0.05


def test_curved_trajectory_following_produces_minimal_trim() -> None:
    dt = 0.02
    tracker = VelocityTracker(dt)
    cmd = [0.5, 0.0, 0.3]
    yaw = 0.4
    tracker.track(
        _sensors(
            local_linvel=(0.5, 0.0, 0.0), gyro=(0.0, 0.0, 0.3), orientation=_quat_from_yaw(yaw)
        ),
        cmd,
    )
    for _ in range(50):
        yaw += 0.3 * dt
        out = tracker.track(
            _sensors(
                local_linvel=(0.5, 0.0, 0.0), gyro=(0.0, 0.0, 0.3), orientation=_quat_from_yaw(yaw)
            ),
            cmd,
        )
    assert out == pytest.approx(cmd, abs=1e-3)


def test_output_saturation_and_active_command_norm_floor() -> None:
    tracker = VelocityTracker(0.02)
    max_cmd = [MAX_VX, MAX_VY, MAX_WZ]
    tracker.track(_sensors(local_linvel=(0.0, -1.0, 0.0), gyro=(0.0, 0.0, -2.0)), max_cmd)
    for _ in range(100):
        sat_high = tracker.track(
            _sensors(local_linvel=(-1.0, -1.0, 0.0), gyro=(0.0, 0.0, -2.0)), max_cmd
        )
    assert sat_high == [MAX_VX, MAX_VY, MAX_WZ]

    min_cmd = [-MAX_VX, -MAX_VY, -MAX_WZ]
    tracker.reset()
    tracker.track(_sensors(local_linvel=(0.0, 1.0, 0.0), gyro=(0.0, 0.0, 2.0)), min_cmd)
    for _ in range(100):
        sat_low = tracker.track(
            _sensors(local_linvel=(1.0, 1.0, 0.0), gyro=(0.0, 0.0, 2.0)), min_cmd
        )
    assert sat_low == [-MAX_VX, -MAX_VY, -MAX_WZ]

    # An active command whose trim dips under ZERO_COMMAND_NORM falls back to raw command.
    tiny_cmd = [0.02, 0.0, 0.0]
    tiny_tracker = VelocityTracker(0.02)
    tiny_tracker.track(_sensors(local_linvel=(0.5, 0.0, 0.0)), tiny_cmd)
    for _ in range(3):
        out = tiny_tracker.track(_sensors(local_linvel=(0.5, 0.0, 0.0)), tiny_cmd)
    assert math.hypot(*out) >= ZERO_COMMAND_NORM
    assert out == tiny_cmd


def test_pitch_and_roll_project_velocity_and_gyro_with_unnormalized_quaternion() -> None:
    pitch = 0.25
    scaled_quat = [
        3.5 * math.cos(0.5 * pitch),
        0.0,
        3.5 * math.sin(0.5 * pitch),
        0.0,
    ]
    pitched_sensors = _sensors(
        local_linvel=(0.5 * math.cos(pitch), 0.0, 0.5 * math.sin(pitch)),
        gyro=(0.0, 0.0, 0.0),
        orientation=scaled_quat,
    )
    tracker = VelocityTracker(0.02)
    cmd = [0.5, 0.0, 0.0]
    assert tracker.track(pitched_sensors, cmd) == cmd
    for _ in range(20):
        out = tracker.track(pitched_sensors, cmd)
    assert out == pytest.approx(cmd, abs=1e-9)


def test_large_yaw_error_with_lateral_steer_keeps_continuous_sign_near_pi() -> None:
    tracker = VelocityTracker(0.02)
    cmd = [0.5, 0.0, 0.0]
    tracker.track(_sensors(local_linvel=(0.5, 0.0, 0.0), orientation=_quat_from_yaw(0.0)), cmd)
    # Twist robot yaw to -3.0 rad (err_yaw = +3.0 rad) while drifting right (err_y > 0).
    for _ in range(15):
        out = tracker.track(
            _sensors(
                local_linvel=(0.5, -0.2, 0.0),
                gyro=(0.0, 0.0, 0.0),
                orientation=_quat_from_yaw(-3.0),
            ),
            cmd,
        )
    assert out[2] > 0.4


def test_backward_command_reverses_cross_track_yaw_steering() -> None:
    forward = VelocityTracker(0.02)
    backward = VelocityTracker(0.02)
    fwd_cmd = [0.5, 0.0, 0.0]
    bwd_cmd = [-0.5, 0.0, 0.0]

    forward.track(_sensors(local_linvel=(0.5, 0.0, 0.0)), fwd_cmd)
    backward.track(_sensors(local_linvel=(-0.5, 0.0, 0.0)), bwd_cmd)
    for _ in range(20):
        fwd_out = forward.track(_sensors(local_linvel=(0.5, 0.2, 0.0)), fwd_cmd)
        bwd_out = backward.track(_sensors(local_linvel=(-0.5, 0.2, 0.0)), bwd_cmd)

    assert fwd_out[1] < 0.0
    assert bwd_out[1] < 0.0
    assert fwd_out[2] < 0.0
    assert bwd_out[2] > 0.0


@pytest.mark.parametrize("bad_command", [[0.5, 0.0], [0.5, 0.0, 0.0, 0.0], [0.5, math.nan, 0.0]])
def test_invalid_command_raises_value_error(bad_command: list[float]) -> None:
    tracker = VelocityTracker(0.02)
    with pytest.raises(ValueError, match="command must be three finite numbers"):
        tracker.track(_sensors(), bad_command)


@pytest.mark.parametrize(
    ("bad_sensors", "message"),
    [
        ({}, "local_linvel"),
        ({"sensors": {"gyro": [0, 0, 0], "orientation": [1, 0, 0, 0]}}, "local_linvel"),
        (
            {"sensors": {"local_linvel": [0, 0], "gyro": [0, 0, 0], "orientation": [1, 0, 0, 0]}},
            "local_linvel",
        ),
        (
            {
                "sensors": {
                    "local_linvel": [0, 0, 0],
                    "gyro": [math.nan, 0, 0],
                    "orientation": [1, 0, 0, 0],
                }
            },
            "gyro",
        ),
        (
            {
                "sensors": {
                    "local_linvel": [0, 0, 0],
                    "gyro": [0, 0, 0],
                    "orientation": [0, 0, 0, 0],
                }
            },
            "orientation",
        ),
    ],
)
def test_invalid_or_missing_sensors_raise_policy_error(bad_sensors: dict, message: str) -> None:
    tracker = VelocityTracker(0.02)
    with pytest.raises(PolicyError, match=message):
        tracker.track(bad_sensors, [0.5, 0.0, 0.0])


def test_t1_robot_control_wires_velocity_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    from lpl_t1 import controller
    from lpl_t1.robot import T1Robot

    recorded_commands: list[list[float]] = []
    actuators = ("j1", "j2")

    class _FakeRunner:
        def act(self, sensors: dict, velocity: list[float]) -> dict[str, float]:
            del sensors
            recorded_commands.append(list(velocity))
            return {"j1": 0.1, "j2": -0.1}

    monkeypatch.setattr(controller, "runner", lambda root: _FakeRunner())
    monkeypatch.setattr(controller, "actuators", lambda root: actuators)
    monkeypatch.setattr(controller, "control_dt_s", lambda root: 0.02)

    robot = T1Robot()
    joint_obs = {name: {"position": 0.0, "velocity": 0.0} for name in actuators}

    step0 = _sensors(local_linvel=(0.5, 0.0, 0.0)) | {"joints": joint_obs}
    step1 = _sensors(
        local_linvel=(0.5, 0.2, 0.0), gyro=(0.0, 0.0, 0.3), orientation=_quat_from_yaw(0.05)
    ) | {"joints": joint_obs}
    zero = _sensors(local_linvel=(0.0, 0.0, 0.0)) | {"joints": joint_obs}

    assert robot.control(step0, {"velocity_command": [0.5, 0.0, 0.0]}) == {"j1": 0.1, "j2": -0.1}
    assert robot.control(step1, {"velocity_command": [0.5, 0.0, 0.0]}) == {"j1": 0.1, "j2": -0.1}
    assert robot.control(zero, {"velocity_command": [0.0, 0.0, 0.0]}) == {"j1": 0.1, "j2": -0.1}
    assert robot.control(step1, {"velocity_command": [0.5, 0.0, 0.0]}) == {"j1": 0.1, "j2": -0.1}
    assert recorded_commands[0] == [0.5, 0.0, 0.0]
    assert recorded_commands[1][1] < 0.0
    assert recorded_commands[1][2] < 0.0
    assert recorded_commands[2] == [0.0, 0.0, 0.0]
    assert recorded_commands[3] == [0.5, 0.0, 0.0]
