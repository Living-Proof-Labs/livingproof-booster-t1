# SPDX-License-Identifier: Apache-2.0
"""Reactive local rangefinder steering for the Booster T1 adapter.

Uses five horizontal head-mounted rangefinders (front, front-left, front-right,
left, right) to center between lateral surfaces and steer smoothly around
forward obstacles when commanded to move forward without an explicit yaw rate.
When rangefinder readings are absent, in open space (no hits), when not
commanded forward, or when an explicit yaw rate is commanded, the velocity
command passes through unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

# Body and local coordinates for the five horizontal rangefinder sites.
# Mounted on Trunk above the head (H2 top at z ~ 0.495 m) and clear of arms/legs.
RANGE_SENSOR_BODY = "Trunk"
RANGE_SITE_POS = "0.06 0.0 0.55"

RANGE_FRONT = "range_front"
RANGE_FRONT_LEFT = "range_front_left"
RANGE_FRONT_RIGHT = "range_front_right"
RANGE_LEFT = "range_left"
RANGE_RIGHT = "range_right"

RANGE_SENSOR_SITES: tuple[tuple[str, str], ...] = (
    (RANGE_FRONT, "1 0 0"),
    (RANGE_FRONT_LEFT, "0.70710678 0.70710678 0"),
    (RANGE_FRONT_RIGHT, "0.70710678 -0.70710678 0"),
    (RANGE_LEFT, "0 1 0"),
    (RANGE_RIGHT, "0 -1 0"),
)
RANGE_SENSORS: tuple[str, ...] = tuple(name for name, _ in RANGE_SENSOR_SITES)

# Reactive steering parameters (symmetric left/right, scenario- and world-neutral).
NO_HIT_RANGE_M = 10.0
FRONT_TURN_M = 1.65
FRONT_STOP_M = 1.15
SIDE_CLIP_M = 2.0
DIAG_CLIP_M = 3.0
TURN_COMMIT_THRESHOLD_M = 0.25
TURN_YAW_RATE = 0.80
SIDE_CENTER_GAIN = 0.35
DIAG_CENTER_GAIN = 0.15
MAX_CENTER_YAW_RATE = 0.35


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _read_range(sensor_values: Mapping[str, object], name: str) -> float | None:
    raw = sensor_values.get(name)
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
    else:
        try:
            seq = list(raw)  # type: ignore[arg-type]
        except TypeError:
            return None
        if not seq:
            return None
        val = float(seq[0])
    if not math.isfinite(val):
        return None
    return NO_HIT_RANGE_M if val < 0.0 else val


class RangefinderSteerer:
    """Stateful symmetric reactive steering from five horizontal rangefinders."""

    def __init__(self) -> None:
        self._turn_direction: float = 0.0

    def reset(self) -> None:
        self._turn_direction = 0.0

    def steer(self, sensors: Mapping[str, object], velocity: Sequence[float]) -> list[float]:
        """Return an adjusted ``[vx, vy, yaw_rate]`` command using rangefinder readings."""
        vx, vy, yaw_rate = float(velocity[0]), float(velocity[1]), float(velocity[2])
        if vx <= 0.0 or abs(yaw_rate) > 1e-6:
            return [vx, vy, yaw_rate]

        sensor_values = sensors.get("sensors")
        if not isinstance(sensor_values, Mapping):
            return [vx, vy, yaw_rate]

        readings = [_read_range(sensor_values, name) for name in RANGE_SENSORS]
        if any(value is None for value in readings):
            return [vx, vy, yaw_rate]

        front, front_left, front_right, left, right = (float(v) for v in readings)
        clipped_left = min(left, SIDE_CLIP_M)
        clipped_right = min(right, SIDE_CLIP_M)
        clipped_front_left = min(front_left, DIAG_CLIP_M)
        clipped_front_right = min(front_right, DIAG_CLIP_M)
        openness_diff = (clipped_left - clipped_right) + 0.7 * (
            clipped_front_left - clipped_front_right
        )

        if front < FRONT_TURN_M:
            if self._turn_direction == 0.0 and abs(openness_diff) > TURN_COMMIT_THRESHOLD_M:
                self._turn_direction = 1.0 if openness_diff > 0.0 else -1.0
            direction = (
                self._turn_direction
                if self._turn_direction != 0.0
                else (1.0 if openness_diff >= 0.0 else -1.0)
            )
            steered_yaw = direction * TURN_YAW_RATE
            if front <= FRONT_STOP_M:
                steered_vx = 0.0
            else:
                scale = (front - FRONT_STOP_M) / (FRONT_TURN_M - FRONT_STOP_M)
                steered_vx = vx * scale
            return [steered_vx, vy, steered_yaw]

        self._turn_direction = 0.0
        center_yaw = _clamp(
            SIDE_CENTER_GAIN * (clipped_left - clipped_right)
            + DIAG_CENTER_GAIN * (clipped_front_left - clipped_front_right),
            -MAX_CENTER_YAW_RATE,
            MAX_CENTER_YAW_RATE,
        )
        return [vx, vy, center_yaw]
