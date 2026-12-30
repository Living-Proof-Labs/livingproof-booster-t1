# livingproof-booster-t1

**Start here: documentation** — [manual source and build instructions](docs/index.md).
The rendered manual is pending deployment verification.

Living Proof Labs robot package: Booster Robotics T1 humanoid. It pins an official model and a published, ready-made walking controller, and registers that controller as the `t1` robot for `livingproof_robot.load_robot("t1")`.

This package does not select a world or a scenario, and it does not import a simulator. Physics and world translation stay with the simulator that loads the robot by name. `Robot verification gate` requires the test suite and a recorded MuJoCo run of that robot.

Living Proof Labs does not train or tune controllers. A robot is validated only with a walking controller or policy its maker or a maintained project has already published.

## What is here

| File | Purpose |
|---|---|
| `robot.json` | Robot profile (robot-capability-specs v2.3.0). Its measured dimensions still cite the historical `profile:measure` task. The file is unchanged so its published sha256 stays |
| `manifest.json` | Robot manifest (`livingproof-robot-manifest/0.1`). It cites the profile, both configurations and every pinned asset. Its `adapter` field names `lpl_t1.robot:make_robot`. The package does not register a `[tool.livingproof]` adapter |
| `configurations/playground.json` | MuJoCo Playground `t1_policy.onnx` on Playground's own T1 MJCF and `<position>` actuators. This is the policy `load_robot("t1")` runs |
| `configurations/stock.json` | Booster's published booster_gym TorchScript profile (`deploy/models/T1.pt`). The provider does not load it. See below |
| `pins.json` | Upstream model, policy and schema files by repository, commit, bytes and sha256. Nothing is vendored in Git; build/packaging bundles verified copies into the sdist and wheel for offline runtime use. No world and no scenario file |
| `runner.json` | Runner settings that are not part of a specification. There is no seed and no noise |
| `src/lpl_t1/` | The `t1` provider: model description, policy and offline asset verification/materialization. Importing it loads no simulator and performs no network access |
| `pyproject.toml` | Depends on `livingproof-robot`, numpy and onnxruntime. It does not depend on `livingproof-sim-mujoco`. `uv.lock` records the registry builds |
| `.github/workflows/test.yml` | Runs ruff and the full test suite on pull requests and on main, on ubuntu-24.04 and ubuntu-24.04-arm, then records one MuJoCo run of `t1` |

**The provider runs Playground, not stock.** `T1Robot` reads `configurations/playground.json` and the pinned ONNX policy. It never reads `configurations/stock.json`, never loads `T1.pt`, and does not import torch. Stock is the booster_gym TorchScript policy. The only code that ran it was the legacy adapter, `publisher.py` and `reference.py`, which imported `livingproof_sim_mujoco` and torch. That code is deleted. `robot.json` still lists stock as the default configuration, and the booster_gym files stay in `pins.json`, so the published profile digest and the asset record stay. A later change can teach the provider to run stock. This one does not.

**Source of truth.** The observation and action layout comes from Playground's `play_t1_joystick.py` at 12ad7f3:

- Observation: 85 values. Local linvel, gyro, gravity, command, joint position minus home and joint velocity with `AAHead_yaw` and `Head_pitch` zeroed, last action, then `[cos, sin]` of two foot phases.
- A command whose norm is below 0.01 holds the reported phase at π. The internal phase keeps advancing.
- Action scale is 1.0. The provider acts on every `control` call (`control_dt_s` 0.02). The simulator owns the physics step.

The test suite keeps a 100-tick regression of `PolicyRunner` against a committed reference trace alongside tests for closed-loop velocity and heading tracking in `T1Robot`.

**Provider.** `livingproof_robot.load_robot("t1")` returns `lpl_t1.robot.T1Robot`, a `Robot` and a `ControllableRobot`. `model()` writes an MJCF under the prepared runtime from the pinned robot file with five horizontal head-mounted rangefinder sensors (`range_front`, `range_front_left`, `range_front_right`, `range_left`, `range_right`) and the `home` keyframe. `control(sensors, command)` returns 23 position targets keyed by actuator name. `command["velocity_command"]` is `[vx, vy, yaw rate]` and defaults to zero. The published `t1_policy.onnx` weights remain unmodified; `T1Robot` adds a deterministic fixed-gain outer-loop velocity and heading tracker using the declared inertial measurement unit sensors (`local_linvel`, `gyro`, `orientation`), maintaining per-trial state across ticks (create a fresh instance for each independent trial). Importing `lpl_t1.robot` loads no `mujoco`, `torch`, `livingproof_sim` or `livingproof_sim_mujoco`.

## Tasks

```
uv sync && uv run python tools/fetch_assets.py && uv run pytest tests
uv run ruff check . && uv run ruff format --check .
uv run pytest tests
task runtime
```

From a source checkout, `uv run python tools/fetch_assets.py` fetches and verifies the pinned upstream assets into `.cache/` before tests or builds. `task runtime` runs `python -m lpl_t1.runtime .cache/t1-runtime` against an installed wheel or source archive.

## Prepare an installed package

A wheel and source archive include the same robot, configurations, pin manifest, runner settings, and checksum-verified upstream assets as the checkout (fetched once at build time by `tools/fetch_assets.py` and bundled by `hatch_build.py`). Before using an installed provider, prepare its writable runtime directory offline:

```sh
python -m lpl_t1.runtime /path/to/new-directory
export LIVINGPROOF_BOOSTER_T1_ROOT=/path/to/new-directory
```

The destination must be a new absolute directory outside the installed package. Preparing and running make no network calls. The `--fetch` and `--group` flags are retained solely as deprecated compatibility flags for existing callers (unknown group names still fail validation, and all bundled groups are materialized offline). Importing the provider does not download files.

The `specs` pin group remains pinned to `robot-capability-specs` `v2.3.0` (`57317e6`) and is fetched only at build/test time (then bundled in the wheel/sdist and materialized offline by `lpl_t1.runtime`) because `livingproof-scenario-parameters` ships only scenario schemas (not `specs/robots/*.schema.json`) and later `robot-capability-specs` releases remove `LICENSES/CC-BY-4.0.txt`.

Official verification uses the recorded MuJoCo run in this repository's Test workflow. The shared livingproof image is unchanged.

## Rules

- No generated files are committed to Git: no downloaded models or policies, no run output.
- Upstream licenses are honoured. The Playground MJCF and policy are Apache-2.0. This repository's own code is Apache-2.0.
