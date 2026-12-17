# SPDX-License-Identifier: Apache-2.0
"""Closed-loop inertial measurement unit (IMU) odometry and heading tracking.

Wraps the Playground velocity policy with closed-loop velocity and yaw tracking.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from lpl_t1.policy import PolicyError

# Playground joystick command envelope (mujoco_playground t1/joystick.py default_config).
MAX_VX = 1.0
MAX_VY = 0.8
MAX_WZ = 1.0
ZERO_COMMAND_NORM = 0.01


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _vector(sensors: Mapping, name: str, expected_len: int) -> tuple[float, ...]:
    try:
        raw = sensors["sensors"][name]
        values = tuple(float(v) for v in raw)
    except (KeyError, TypeError, ValueError) as error:
        raise PolicyError(f"the step observation has no sensor {name!r}") from error
    if len(values) != expected_len or not all(math.isfinite(v) for v in values):
        raise PolicyError(f"sensor {name!r} must provide {expected_len} finite numbers")
    return values


def _imu_kinematics(sensors: Mapping) -> tuple[float, float, float, float]:
    """Return ``(yaw, inertial_vx, inertial_vy, inertial_wz)`` from the IMU sensors."""
    vx_loc, vy_loc, vz_loc = _vector(sensors, "local_linvel", 3)
    gx, gy, gz = _vector(sensors, "gyro", 3)
    qw, qx, qy, qz = _vector(sensors, "orientation", 4)
    norm = math.hypot(qw, qx, qy, qz)
    if not norm > 0.0:
        raise PolicyError("an orientation sensor must give a finite, non-zero w x y z quaternion")
    w, x, y, z = qw / norm, qx / norm, qy / norm, qz / norm

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    yaw = math.atan2(r10, r00)
    vx_in = r00 * vx_loc + r01 * vy_loc + r02 * vz_loc
    vy_in = r10 * vx_loc + r11 * vy_loc + r12 * vz_loc
    wz_in = r20 * gx + r21 * gy + r22 * gz
    return yaw, vx_in, vy_in, wz_in


class VelocityTracker:
    """Wrap an open-loop joystick command with IMU heading and velocity feedback.

    Published locomotion policies drift laterally and in yaw under constant open-loop
    commands. This tracker integrates ``local_linvel`` rotated by ``orientation``
    to maintain an inertial odometry estimate, integrates the requested velocity command
    into a matching reference trajectory, and trims the inner policy command to suppress
    yaw and lateral drift.
    """

    def __init__(self, control_dt_s: float) -> None:
        if not (math.isfinite(control_dt_s) and control_dt_s > 0.0):
            raise ValueError("control_dt_s must be positive and finite")
        self._dt = float(control_dt_s)
        self.reset()

    def reset(self) -> None:
        self._active = False
        self._ref_x = 0.0
        self._ref_y = 0.0
        self._ref_yaw = 0.0
        self._odom_x = 0.0
        self._odom_y = 0.0
        self._prev_vx_in = 0.0
        self._prev_vy_in = 0.0
        self._int_x = 0.0
        self._int_y = 0.0
        self._int_yaw = 0.0
        self._last_cmd = (0.0, 0.0, 0.0)

    def track(self, sensors: Mapping, command: Sequence[float]) -> list[float]:
        """Return the trimmed ``[vx, vy, yaw_rate]`` command for the inner policy."""
        try:
            values = [float(v) for v in command]
        except (TypeError, ValueError) as error:
            raise ValueError("command must be three finite numbers [vx, vy, yaw_rate]") from error
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError("command must be three finite numbers [vx, vy, yaw_rate]")
        vx_cmd, vy_cmd, wz_cmd = values
        cmd_norm = math.hypot(vx_cmd, vy_cmd, wz_cmd)
        if cmd_norm < ZERO_COMMAND_NORM:
            self.reset()
            return [vx_cmd, vy_cmd, wz_cmd]

        yaw, vx_in, vy_in, wz_in = _imu_kinematics(sensors)
        if not self._active:
            self._active = True
            self._ref_x = 0.0
            self._ref_y = 0.0
            self._ref_yaw = yaw
            self._odom_x = 0.0
            self._odom_y = 0.0
            self._prev_vx_in = vx_in
            self._prev_vy_in = vy_in
            self._int_x = 0.0
            self._int_y = 0.0
            self._int_yaw = 0.0
            self._last_cmd = (vx_cmd, vy_cmd, wz_cmd)
            return [vx_cmd, vy_cmd, wz_cmd]

        dt = self._dt
        self._odom_x += 0.5 * (self._prev_vx_in + vx_in) * dt
        self._odom_y += 0.5 * (self._prev_vy_in + vy_in) * dt
        self._prev_vx_in = vx_in
        self._prev_vy_in = vy_in

        prev_vx, prev_vy, prev_wz = self._last_cmd
        mid_yaw = self._ref_yaw + 0.5 * prev_wz * dt
        cos_m, sin_m = math.cos(mid_yaw), math.sin(mid_yaw)
        self._ref_x += (cos_m * prev_vx - sin_m * prev_vy) * dt
        self._ref_y += (sin_m * prev_vx + cos_m * prev_vy) * dt
        self._ref_yaw = _wrap_angle(self._ref_yaw + prev_wz * dt)
        self._last_cmd = (vx_cmd, vy_cmd, wz_cmd)

        dx = self._ref_x - self._odom_x
        dy = self._ref_y - self._odom_y
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        err_x = cos_y * dx + sin_y * dy
        err_y = -sin_y * dx + cos_y * dy
        err_yaw = _wrap_angle(self._ref_yaw - yaw)

        self._int_x = _clip(self._int_x + err_x * dt, -0.5, 0.5)
        self._int_y = _clip(self._int_y + err_y * dt, -0.5, 0.5)
        self._int_yaw = _clip(self._int_yaw + err_yaw * dt, -0.5, 0.5)

        vx_adj = _clip(0.5 * err_x + 0.1 * self._int_x, -0.15, 0.25)
        vy_adj = _clip(0.6 * err_y + 0.2 * self._int_y, -0.25, 0.25)
        yaw_steer = _clip(2.0 * vx_cmd * err_y, -0.30, 0.30)
        total_yaw_err = err_yaw + yaw_steer
        wz_adj = _clip(
            2.0 * total_yaw_err + 0.4 * self._int_yaw + 0.15 * (wz_cmd - wz_in),
            -0.50,
            0.50,
        )

        out_vx = _clip(vx_cmd + vx_adj, -MAX_VX, MAX_VX)
        out_vy = _clip(vy_cmd + vy_adj, -MAX_VY, MAX_VY)
        out_wz = _clip(wz_cmd + wz_adj, -MAX_WZ, MAX_WZ)
        if math.hypot(out_vx, out_vy, out_wz) < ZERO_COMMAND_NORM:
            return [vx_cmd, vy_cmd, wz_cmd]
        return [out_vx, out_vy, out_wz]
