# SPDX-License-Identifier: Apache-2.0
"""Booster T1 health adapter (#259): entry point, declared items, and T1 recordings.

Real recordings in tests/data/health (copied unchanged; see PROVENANCE.json there):

- `mujoco-t1-*.mcap` / `gazebo-t1-*.mcap`: the livingproof-health 1.8.0 test fixtures
  (tests/fixtures/observations), three samples each of real Booster T1 MuJoCo and Gazebo runs.

No full-trial Booster T1 PASS/FAIL MCAP archive is vendored in this repository, so the fallen,
on-side, non-foot contact, stale, malformed, and real-robot-only cases are synthetic
modifications of those recorded samples and are labelled synthetic below. Full-trial
Booster T1 MuJoCo execution runs in the repository's `Verify the T1 robot` CI job.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
from livingproof_health import (
    HealthObservation,
    evaluate_health,
    load_health_adapter,
    replay_health,
)
from livingproof_health.recording import (
    ROBOT_OBSERVATION_TOPIC,
    SIM_OBSERVATION_TOPIC,
    read_mcap,
)
from livingproof_health.snapshots import Replay

from lpl_t1 import ROOT
from lpl_t1 import health as health_mod
from lpl_t1.health import CONFIGURATIONS, T1HealthAdapter, tilt_degrees

DATA = Path(__file__).parent / "data" / "health"
S = 1_000_000_000

REAL_ONLY = (
    "real.battery",
    "real.motor_temperature",
    "real.drive_status",
    "real.motor_torque",
    "real.liveness",
)
IMU_SIGNAL_IDS = ("imu.local_linvel", "imu.gyro", "imu.orientation")
SIM_ITEMS = ("upright", "joint_tracking", "contacts", *IMU_SIGNAL_IDS)


def _sim(path: Path):
    return list(read_mcap(path, topic=SIM_OBSERVATION_TOPIC))


def _robot(path: Path):
    return list(read_mcap(path, topic=ROBOT_OBSERVATION_TOPIC))


def _items(snapshot):
    return snapshot["items"]["health/lpl_t1"]


def _evaluate(snapshot, **kwargs):
    obs = HealthObservation(time_ns=snapshot["time_ns"], snapshot=snapshot, **kwargs)
    return _items(evaluate_health(obs, ["lpl_t1"], include_host_vitals=False))


def _fallen(snapshot, height=0.30, on_side=False):
    out = deepcopy(snapshot)
    pose = out["items"]["base_pose"]
    pose["position"]["z"] = height
    if on_side:
        half = math.sqrt(0.5)
        pose["orientation"] = {"w": half, "x": half, "y": 0.0, "z": 0.0}
    return out


def _pair_dir(tmp_path: Path, simulator: str) -> Path:
    directory = tmp_path / simulator
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sim-observations.mcap").write_bytes(
        (DATA / f"{simulator}-t1-sim.mcap").read_bytes()
    )
    (directory / "observations.mcap").write_bytes(
        (DATA / f"{simulator}-t1-robot.mcap").read_bytes()
    )
    return directory


# --- registration and declarations ------------------------------------------------------


def test_entry_point_registers_the_t1_adapter():
    lookup = load_health_adapter("lpl_t1")
    assert lookup.found, lookup.reason
    assert isinstance(lookup.adapter, T1HealthAdapter)
    assert lookup.distribution in ("livingproof-booster-t1", None)


def test_declared_items_cover_the_required_health_items():
    declared = {item.id: item for item in T1HealthAdapter().declared_items()}
    assert set(declared) == set(SIM_ITEMS) | set(REAL_ONLY)
    for item_id in REAL_ONLY:
        assert declared[item_id].real_robot_only is True
        assert "Booster T1" in declared[item_id].description
        assert "Unitree" not in declared[item_id].description
    for item_id in SIM_ITEMS:
        assert declared[item_id].real_robot_only is False
        assert declared[item_id].stale_after_ns == 100_000_000
    for item_id in ("joint_tracking", "contacts", *IMU_SIGNAL_IDS):
        assert declared[item_id].unit


def test_upright_thresholds_carry_both_configuration_heights_with_sources():
    (upright,) = [i for i in T1HealthAdapter().declared_items() if i.id == "upright"]
    bounds = {t.name: t for t in upright.thresholds}
    assert set(bounds) == {
        "nominal_base_height.playground",
        "nominal_base_height.stock",
        "fall_base_height.playground",
        "fall_base_height.stock",
    }
    for configuration in CONFIGURATIONS:
        profile = json.loads((ROOT / "configurations" / f"{configuration}.json").read_text())
        for key in ("nominal_base_height", "fall_base_height"):
            bound = bounds[f"{key}.{configuration}"]
            assert bound.value == profile["locomotion"][key]["value"]
            assert bound.source and configuration in bound.source and key in bound.source
            assert bound.unit == "m" and bound.comparison == ">="
    assert bounds["nominal_base_height.playground"].value == 0.67
    assert bounds["fall_base_height.playground"].value == 0.44


def test_adapter_reads_bundled_configuration_when_runtime_root_is_unprepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bundled = tmp_path / "bundled"
    cfg = bundled / "configurations"
    cfg.mkdir(parents=True)
    for configuration in CONFIGURATIONS:
        (cfg / f"{configuration}.json").write_bytes(
            (ROOT / "configurations" / f"{configuration}.json").read_bytes()
        )
    monkeypatch.setattr(health_mod, "_BUNDLED_ROOT", bundled)
    monkeypatch.setattr(health_mod, "ROOT", tmp_path / "unprepared-root")
    declared = T1HealthAdapter().declared_items()
    assert any(item.id == "upright" for item in declared)
    sample = _sim(DATA / "mujoco-t1-sim.mcap")[0]
    assert _evaluate(sample)["upright"]["status"] == "nominal"


# --- upright / posture ------------------------------------------------------------------


@pytest.mark.parametrize("recording", ["mujoco-t1-sim.mcap", "gazebo-t1-sim.mcap"])
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_upright_on_real_standing_t1_samples(recording, configuration):
    for sample in _sim(DATA / recording):
        upright = _evaluate(sample, behavior={"configuration": configuration})["upright"]
        assert upright["status"] == "nominal"
        assert upright["value"]["base_height_m"] == pytest.approx(0.67, abs=0.015)
        assert upright["value"]["configuration"] == configuration
        assert upright["value"]["nominal_base_height_m"] == 0.67
        assert upright["value"]["fall_base_height_m"] == 0.44
        assert upright["value"]["fallen"] is False
        assert upright["value"]["tilt_deg"] < 5
        assert upright["unit"] == "m"
        assert upright["observed_at_ns"] == str(sample["time_ns"])


@pytest.mark.parametrize("recording", ["mujoco-t1-sim.mcap", "gazebo-t1-sim.mcap"])
def test_fallen_synthetic_from_real_samples_is_attention(recording):
    sample = _sim(DATA / recording)[-1]
    items = _evaluate(_fallen(sample))
    assert items["upright"]["status"] == "attention"
    assert items["upright"]["value"]["fallen"] is True
    assert "fallen" in items["upright"]["reason"]
    assert items["contacts"]["status"] == "attention"


def test_on_side_synthetic_reports_tilt_near_90_degrees():
    sample = _sim(DATA / "mujoco-t1-sim.mcap")[0]
    half = math.sqrt(0.5)
    assert tilt_degrees({"w": half, "x": half, "y": 0.0, "z": 0.0}) == pytest.approx(90)
    assert tilt_degrees({"w": 1e200, "x": 1e200, "y": 0.0, "z": 0.0}) == pytest.approx(90)
    upright = _evaluate(_fallen(sample, on_side=True))["upright"]
    assert upright["status"] == "attention"
    assert upright["value"]["tilt_deg"] == pytest.approx(90)


def test_below_nominal_but_above_fall_height_is_reported():
    sample = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    sample["items"]["base_pose"]["position"]["z"] = 0.55
    upright = _evaluate(sample)["upright"]
    assert upright["status"] == "nominal"
    assert upright["value"]["below_nominal_base_height"] is True
    assert upright["value"]["fallen"] is False


def test_unknown_configuration_in_behavior_is_unknown_not_defaulted():
    sample = _sim(DATA / "mujoco-t1-sim.mcap")[0]
    items = _evaluate(sample, behavior={"configuration": "unknown-config"})
    assert items["upright"]["status"] == "unknown"
    assert items["contacts"]["status"] == "unknown"


def test_missing_orientation_is_partial_not_nominal():
    sample = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    sample["items"]["base_pose"]["orientation"] = None
    assert _evaluate(sample)["upright"]["status"] == "partial"


def test_missing_base_pose_is_unknown_not_healthy():
    sample = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    sample["items"]["base_pose"] = None
    upright = _evaluate(sample)["upright"]
    assert upright["status"] == "unknown" and upright["value"] is None


def test_no_observation_reports_nothing_as_healthy():
    items = _items(
        evaluate_health(HealthObservation(time_ns=0), ["lpl_t1"], include_host_vitals=False)
    )
    assert items
    assert all(item["status"] in ("not_checked", "unknown") for item in items.values())
    for item_id in REAL_ONLY:
        assert items[item_id]["status"] == "unknown"


# --- joint tracking and sibling recording pairing ---------------------------------------


@pytest.mark.parametrize("simulator", ["mujoco", "gazebo"])
def test_health_fixture_recordings_pair_actuator_targets_to_joints(simulator, tmp_path):
    directory = _pair_dir(tmp_path, simulator)
    sim = _sim(directory / "sim-observations.mcap")
    robot = _robot(directory / "observations.mcap")
    assert len(sim) == 3 and len(robot) == 3
    behavior = {"simulator": simulator, "configuration": "playground"}
    out = list(
        replay_health(
            sim,
            ["lpl_t1"],
            observation_dir=directory,
            behavior=behavior,
            include_host_vitals=False,
        )
    )
    assert len(out) == 3
    for snapshot in out:
        items = _items(snapshot)
        assert set(items) == set(SIM_ITEMS) | set(REAL_ONLY)
        for item in items.values():
            assert item["behavior"] == behavior
        for item_id in REAL_ONLY:
            assert items[item_id]["status"] == "unknown"
            assert items[item_id]["real_robot_only"] is True
        assert items["upright"]["status"] == "nominal"
        assert items["contacts"]["status"] == "nominal"
        for item_id in IMU_SIGNAL_IDS:
            assert items[item_id]["status"] == "nominal"
            assert items[item_id]["age_ns"] == "0"
    # Sample 0 (0 ns) pairs tick 1's 23 targets (tick 0 is empty and does not mask it);
    # sample 1 (20 ms) pairs tick 2's 23 targets; sample 2 (40 ms) has no robot sample.
    tracked = [_items(s)["joint_tracking"] for s in out]
    assert tracked[0]["status"] == "nominal"
    assert tracked[1]["status"] == "nominal"
    assert tracked[2]["status"] == "unknown"
    for item in tracked[:2]:
        assert item["unit"] == "rad"
        assert item["value"]["joints_compared"] == 23
        assert item["value"]["joints_missing"] == []
        assert item["value"]["worst_joint"] in sim[0]["items"]["joints"]
        assert item["value"]["max_abs_error_rad"] >= 0
        assert item["value"]["rms_error_rad"] >= 0
        assert item["value"]["rms_error_rad"] <= item["value"]["max_abs_error_rad"] + 1e-12
    assert tracked[0]["observed_at_ns"] == "0"
    assert tracked[1]["observed_at_ns"] == "20000000"
    # Without a sibling robot recording, targets are missing: not healthy.
    assert _evaluate(sim[0])["joint_tracking"]["status"] == "unknown"
    # Round trip through the existing livingproof-health/1 reader.
    replay = Replay(out)
    assert Replay.from_json(replay.to_json()).to_json() == replay.to_json()


def test_robot_observation_snapshot_pairs_joints_from_sim_recording(tmp_path):
    directory = _pair_dir(tmp_path, "mujoco")
    robot = _robot(directory / "observations.mcap")
    with_targets = next(r for r in robot if r["items"].get("actuator_targets"))
    tracking = _evaluate(with_targets, observation_dir=directory)["joint_tracking"]
    assert tracking["status"] == "nominal"
    assert tracking["value"]["joints_compared"] == 23
    assert "sim-observations.mcap" in tracking["reason"] or "/sim/observation" in tracking["reason"]


def test_joint_tracking_reports_partial_for_missing_or_invalid_entries():
    sample = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    sample["items"]["actuator_targets"] = {
        "Left_Hip_Pitch": 0.1,
        "Right_Knee_Pitch": -0.1,
        "missing_actuator": 0.0,
    }
    tracking = _evaluate(sample)["joint_tracking"]
    assert tracking["status"] == "partial"
    assert tracking["value"]["joints_compared"] == 2
    assert tracking["value"]["joints_missing"] == ["missing_actuator"]

    # Direct adapter call with a non-string key (JSON snapshots reject non-string keys upstream).
    direct = deepcopy(sample)
    direct["items"]["actuator_targets"] = {"Left_Hip_Pitch": 0.1, 123: 0.0}
    results = {
        r.id: r
        for r in T1HealthAdapter().evaluate(
            HealthObservation(time_ns=direct["time_ns"], snapshot=direct)
        )
    }
    assert results["joint_tracking"].status == "partial"
    assert results["joint_tracking"].value["joints_missing"] == ["123"]


def test_joint_tracking_with_no_matching_joints_is_unknown():
    sample = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    sample["items"]["actuator_targets"] = {"unknown_actuator": 0.5}
    assert _evaluate(sample)["joint_tracking"]["status"] == "unknown"


def test_unreadable_sibling_recording_is_unknown_not_error(tmp_path):
    (tmp_path / "observations.mcap").write_bytes(b"not an mcap file")
    sample = _sim(DATA / "mujoco-t1-sim.mcap")[0]
    assert _evaluate(sample, observation_dir=tmp_path)["joint_tracking"]["status"] == "unknown"


def test_mismatched_clock_skips_sibling_pairing(tmp_path):
    directory = _pair_dir(tmp_path, "mujoco")
    sample = _sim(directory / "sim-observations.mcap")[0]
    tracking = _evaluate(sample, observation_dir=directory, clock="wall-clock")["joint_tracking"]
    assert tracking["status"] == "unknown"
    assert "clock" in tracking["reason"] and "wall-clock" in tracking["reason"]


# --- contacts ---------------------------------------------------------------------------


@pytest.mark.parametrize("recording", ["mujoco-t1-sim.mcap", "gazebo-t1-sim.mcap"])
def test_contacts_distinguish_t1_feet_from_non_foot_bodies(recording):
    sample = deepcopy(_sim(DATA / recording)[0])
    assert _evaluate(sample)["contacts"]["status"] == "nominal"
    sample["items"]["contacts"].append({"geom_a": "", "geom_b": "floor", "depth": 0.001})
    unnamed = _evaluate(sample)["contacts"]
    assert unnamed["status"] == "nominal"
    assert unnamed["value"]["non_foot_floor_contacts"] == []
    sample["items"]["contacts"].append({"geom_a": "floor", "geom_b": "floor", "depth": 0.0})
    floor_pair = _evaluate(sample)["contacts"]
    assert floor_pair["status"] == "nominal"
    assert floor_pair["value"]["non_foot_floor_contacts"] == []
    sample["items"]["contacts"].append({"geom_a": "Trunk", "geom_b": "floor", "depth": 0.01})
    trunk = _evaluate(sample)["contacts"]
    assert trunk["status"] == "attention"
    assert trunk["value"]["non_foot_floor_contacts"] == ["Trunk"]


def test_missing_or_partial_contacts_are_not_nominal():
    sample = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    sample["items"]["contacts"] = None
    assert _evaluate(sample)["contacts"]["status"] == "unknown"
    missing_empty = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    missing_empty["items"]["contacts"] = []
    missing_empty["availability"]["contacts"] = "missing"
    assert _evaluate(missing_empty)["contacts"]["status"] == "unknown"
    partial = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    partial["availability"]["contacts"] = "partial"
    assert _evaluate(partial)["contacts"]["status"] == "partial"
    bad_entry = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    bad_entry["items"]["contacts"].append("not-a-mapping")
    assert _evaluate(bad_entry)["contacts"]["status"] == "partial"
    bad_geom = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    bad_geom["items"]["contacts"].append({"geom_a": None, "geom_b": "floor", "depth": 0.0})
    assert _evaluate(bad_geom)["contacts"]["status"] == "partial"


# --- IMU freshness ----------------------------------------------------------------------


def test_imu_missing_unavailable_and_malformed_are_not_nominal():
    base = _sim(DATA / "mujoco-t1-sim.mcap")[0]
    no_sensors = deepcopy(base)
    no_sensors["items"]["sensors"] = None
    items = _evaluate(no_sensors)
    for item_id in IMU_SIGNAL_IDS:
        assert items[item_id]["status"] == "unknown"

    mutated = deepcopy(base)
    del mutated["items"]["sensors"]["local_linvel"]
    mutated["items"]["sensors"]["gyro"] = None
    mutated["items"]["sensors"]["orientation"] = [1.0, 0.0]  # wrong length
    items = _evaluate(mutated)
    assert items["imu.local_linvel"]["status"] == "unknown"
    assert items["imu.gyro"]["status"] == "unknown"
    assert items["imu.orientation"]["status"] == "unknown"


# --- real-robot-only items --------------------------------------------------------------


def test_real_robot_only_items_report_valid_readings_and_reject_malformed():
    sample = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    sample["items"]["battery"] = 84.5
    sample["items"]["sensors"]["motor_temperatures"] = [38.0] * 23
    sample["items"]["drive_status"] = {"left_leg": True, "right_leg": True}
    sample["items"]["motor_torques"] = {"Left_Hip_Pitch": 4.2}
    sample["items"]["liveness"] = True
    items = _evaluate(sample)
    assert items["real.battery"]["status"] == "nominal"
    assert items["real.battery"]["value"] == 84.5
    assert items["real.motor_temperature"]["status"] == "nominal"
    assert items["real.drive_status"]["status"] == "nominal"
    assert items["real.motor_torque"]["status"] == "nominal"
    assert items["real.liveness"]["status"] == "nominal"
    assert items["real.liveness"]["value"] is True

    # Explicit unhealthy drive status or not-alive liveness is attention, never nominal;
    # bool/str numeric values and unrecognized fault codes are rejected as unknown.
    unwell = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    unwell["items"]["battery"] = True
    unwell["items"]["motor_torques"] = {"Left_Hip_Pitch": True}
    unwell["items"]["drive_status"] = {"left_leg": True, "right_leg": False}
    unwell["items"]["liveness"] = False
    unwell_items = _evaluate(unwell)
    assert unwell_items["real.battery"]["status"] == "unknown"
    assert unwell_items["real.motor_torque"]["status"] == "unknown"
    assert unwell_items["real.drive_status"]["status"] == "attention"
    assert "right_leg" in unwell_items["real.drive_status"]["reason"]
    assert unwell_items["real.liveness"]["status"] == "attention"
    assert unwell_items["real.liveness"]["value"] is False

    # Unrecognized string/int fault status is never treated as nominal.
    ambiguous = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    ambiguous["items"]["drive_status"] = "FAULT_OVERCURRENT"
    ambiguous["items"]["liveness"] = {"": True}
    ambiguous_items = _evaluate(ambiguous)
    assert ambiguous_items["real.drive_status"]["status"] == "unknown"
    assert ambiguous_items["real.liveness"]["status"] == "unknown"

    # Direct adapter call with NaN readings (snapshot() rejects NaN upstream with allow_nan=False).
    nan_sample = deepcopy(sample)
    nan_sample["items"]["sensors"]["motor_temperatures"] = [float("nan")] * 23
    nan_results = {
        r.id: r
        for r in T1HealthAdapter().evaluate(
            HealthObservation(time_ns=nan_sample["time_ns"], snapshot=nan_sample)
        )
    }
    assert nan_results["real.motor_temperature"].status == "unknown"

    # Mapping-valued liveness reports attention when any topic/node is False.
    partial_live = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    partial_live["items"]["liveness"] = {"bms": True, "drive": False}
    live_item = _evaluate(partial_live)["real.liveness"]
    assert live_item["status"] == "attention"
    assert "drive" in live_item["reason"]


# --- advisory, parity, and staleness ----------------------------------------------------


def test_health_is_advisory_and_preserves_recorded_snapshots(tmp_path):
    directory = _pair_dir(tmp_path, "mujoco")
    before = _sim(directory / "sim-observations.mcap")
    after = list(
        replay_health(before, ["lpl_t1"], observation_dir=directory, include_host_vitals=False)
    )
    for original, enriched in zip(before, after):
        for key, value in original.items():
            if key != "items":
                assert enriched[key] == value
        for key, value in original["items"].items():
            assert enriched["items"][key] == value
        assert "verdict" not in enriched["items"]["health/lpl_t1"]
    assert after[-1]["health_adapters"]["advisory"] is True


@pytest.mark.parametrize("simulator", ["mujoco", "gazebo"])
def test_live_and_replay_paths_agree_on_real_recordings(simulator, tmp_path):
    directory = _pair_dir(tmp_path, simulator)
    samples = _sim(directory / "sim-observations.mcap")
    behavior = {"scenario": "straight-walk"}
    out = list(
        replay_health(
            samples,
            ["lpl_t1"],
            observation_dir=directory,
            behavior=behavior,
            include_host_vitals=False,
        )
    )
    for sample, replayed in zip(samples, out):
        live = evaluate_health(
            HealthObservation(
                time_ns=sample["time_ns"],
                snapshot=sample,
                observation_dir=directory,
                behavior=behavior,
                clock=sample["source"]["clock"],
            ),
            ["lpl_t1"],
            include_host_vitals=False,
        )
        assert live == replayed


def test_stale_observation_is_marked_stale():
    sample = _sim(DATA / "mujoco-t1-sim.mcap")[0]
    obs = HealthObservation(time_ns=sample["time_ns"] + S, snapshot=sample)
    items = _items(evaluate_health(obs, ["lpl_t1"], include_host_vitals=False))
    assert items["upright"]["status"] == "stale"
    assert items["contacts"]["status"] == "stale"
    assert items["imu.gyro"]["status"] == "stale"


# --- additional edge cases from independent review --------------------------------------


def test_joint_tracking_handles_overflow_and_partial_availability():
    base = _sim(DATA / "mujoco-t1-sim.mcap")[0]

    # Difference overflow (1e308 - (-1e308) -> inf) must not crash evaluate_health.
    diff_overflow = deepcopy(base)
    diff_overflow["items"]["joints"]["Left_Hip_Pitch"] = {"position": -1e308, "velocity": 0.0}
    diff_overflow["items"]["actuator_targets"] = {"Left_Hip_Pitch": 1e308}
    assert _evaluate(diff_overflow)["joint_tracking"]["status"] == "unknown"

    # Large finite error (1e200) must not overflow RMS squaring.
    rms_large = deepcopy(base)
    rms_large["items"]["joints"]["Left_Hip_Pitch"] = {"position": 1e200, "velocity": 0.0}
    rms_large["items"]["actuator_targets"] = {"Left_Hip_Pitch": 0.0}
    large_item = _evaluate(rms_large)["joint_tracking"]
    assert large_item["status"] == "nominal"
    assert large_item["value"]["max_abs_error_rad"] == pytest.approx(1e200)
    assert large_item["value"]["rms_error_rad"] == pytest.approx(1e200)

    # Partial availability on joints or actuator_targets marks joint_tracking partial.
    for key in ("joints", "actuator_targets"):
        partial = deepcopy(base)
        partial["items"]["actuator_targets"] = {"Left_Hip_Pitch": 0.0}
        partial["availability"][key] = "partial"
        assert _evaluate(partial)["joint_tracking"]["status"] == "partial"

    # Missing position or None joint entry counts as missing.
    bad_joint = deepcopy(base)
    bad_joint["items"]["joints"]["Left_Hip_Pitch"] = None
    bad_joint["items"]["joints"]["Right_Knee_Pitch"] = {}
    bad_joint["items"]["actuator_targets"] = {
        "Left_Hip_Pitch": 0.0,
        "Right_Knee_Pitch": 0.0,
        "Waist": 0.0,
    }
    res = _evaluate(bad_joint)["joint_tracking"]
    assert res["status"] == "partial"
    assert res["value"]["joints_missing"] == ["Left_Hip_Pitch", "Right_Knee_Pitch"]


def test_paired_partial_availability_and_observation_subdir(tmp_path, monkeypatch):
    obs_dir = tmp_path / "observation"
    obs_dir.mkdir()
    (obs_dir / "observations.mcap").write_bytes((DATA / "mujoco-t1-robot.mcap").read_bytes())
    sample = _sim(DATA / "mujoco-t1-sim.mcap")[0]
    assert _evaluate(sample, observation_dir=tmp_path)["joint_tracking"]["status"] == "nominal"

    # Simulate a paired sibling recording marked partial in availability.
    monkeypatch.setattr(health_mod, "_target_cache", {})
    monkeypatch.setattr(
        health_mod,
        "_paired",
        lambda *_args: ({"Left_Hip_Pitch": 0.0}, sample["time_ns"], "partial"),
    )
    partial_paired = _evaluate(sample, observation_dir=tmp_path)["joint_tracking"]
    assert partial_paired["status"] == "partial"
    assert "malformed" in partial_paired["reason"]


def test_tilt_upright_and_contacts_edge_cases():
    # Invalid quaternions return None.
    assert tilt_degrees({"w": 0.0, "x": 0.0, "y": 0.0, "z": 0.0}) is None
    assert tilt_degrees({"w": float("nan"), "x": 0.0, "y": 0.0, "z": 0.0}) is None
    assert tilt_degrees({"w": float("inf"), "x": 0.0, "y": 0.0, "z": 0.0}) is None
    assert tilt_degrees({"w": True, "x": 0.0, "y": 0.0, "z": 0.0}) is None
    assert tilt_degrees({"w": 1.0, "x": 0.0}) is None

    # Fallen height takes precedence over missing tilt (attention, not partial).
    fallen_no_tilt = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    fallen_no_tilt["items"]["base_pose"]["position"]["z"] = 0.25
    fallen_no_tilt["items"]["base_pose"]["orientation"] = None
    assert _evaluate(fallen_no_tilt)["upright"]["status"] == "attention"

    # Contacts: unknown configuration with fallen height stays unknown; non-foot stays attention.
    unknown_cfg_low = deepcopy(_sim(DATA / "mujoco-t1-sim.mcap")[0])
    unknown_cfg_low["items"]["base_pose"]["position"]["z"] = 0.25
    assert _evaluate(unknown_cfg_low, behavior={"configuration": "bad"})["contacts"]["status"] == (
        "unknown"
    )
    unknown_cfg_trunk = deepcopy(unknown_cfg_low)
    unknown_cfg_trunk["items"]["contacts"].append({"geom_a": "Trunk", "geom_b": "floor"})
    assert _evaluate(unknown_cfg_trunk, behavior={"configuration": "bad"})["contacts"][
        "status"
    ] == ("attention")


def test_real_robot_only_additional_edge_cases():
    base = _sim(DATA / "mujoco-t1-sim.mcap")[0]

    # Empty string mapping key, empty list/dict, and non-finite float are rejected.
    bad = deepcopy(base)
    bad["items"]["motor_torques"] = {"": 1.0}
    bad["items"]["battery"] = []
    bad["items"]["sensors"]["motor_temperatures"] = {}
    bad["items"]["drive_status"] = {}
    bad_items = _evaluate(bad)
    assert bad_items["real.motor_torque"]["status"] == "unknown"
    assert bad_items["real.battery"]["status"] == "unknown"
    assert bad_items["real.motor_temperature"]["status"] == "unknown"
    assert bad_items["real.drive_status"]["status"] == "unknown"

    # Alternate aliases and scalar drive_status booleans work; integer fault codes stay unknown.
    alt = deepcopy(base)
    alt["items"]["battery_state"] = 72.0
    alt["items"]["drive_status"] = True
    alt["items"]["sensors"]["tau_est"] = 9.0  # Unitree-only key must not satisfy Booster T1
    alt_items = _evaluate(alt)
    assert alt_items["real.battery"]["status"] == "nominal"
    assert alt_items["real.battery"]["value"] == 72.0
    assert alt_items["real.drive_status"]["status"] == "nominal"
    assert alt_items["real.motor_torque"]["status"] == "unknown"

    fault_false = deepcopy(base)
    fault_false["items"]["fault_code"] = False
    assert _evaluate(fault_false)["real.drive_status"]["status"] == "attention"

    fault_int = deepcopy(base)
    fault_int["items"]["fault_code"] = 0
    assert _evaluate(fault_int)["real.drive_status"]["status"] == "unknown"

    # Direct adapter call with Inf and non-string mapping key.
    direct = deepcopy(base)
    direct["items"]["battery"] = float("inf")
    direct["items"]["motor_torques"] = {123: 1.5}
    direct_res = {
        r.id: r
        for r in T1HealthAdapter().evaluate(
            HealthObservation(time_ns=direct["time_ns"], snapshot=direct)
        )
    }
    assert direct_res["real.battery"].status == "unknown"
    assert direct_res["real.motor_torque"].status == "unknown"
