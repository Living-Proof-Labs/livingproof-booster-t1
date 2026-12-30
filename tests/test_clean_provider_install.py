# SPDX-License-Identifier: Apache-2.0
"""A clean wheel install without livingproof-sim-mujoco still provides ``t1``.

Build the wheel, install it where the simulator package is absent, prepare the
runtime, resolve ``t1``, load the declared model, and produce actuator targets.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from lpl_t1 import ROOT


def _run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv to build and install the wheel")
def test_clean_wheel_install_resolves_t1_without_the_simulator(tmp_path: Path):
    dist = tmp_path / "dist"
    _run(["uv", "build", "--wheel", "--out-dir", str(dist), str(ROOT)])
    (wheel,) = dist.glob("*.whl")
    env = tmp_path / "env"
    _run(["uv", "venv", "--python", "3.12", str(env)])
    python = env / "bin" / "python"
    _run(["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)])
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "livingproof-robot>=4.1.0",
            "numpy>=2.5.4",
            "onnxruntime>=1.31.1",
        ]
    )
    runtime = tmp_path / "runtime"
    # The shared development image sets LIVINGPROOF_BOOSTER_T1_ROOT to its prior released
    # runtime; unset it so importing the candidate wheel prepares a fresh runtime directory.
    prepare_env = os.environ.copy()
    prepare_env.pop("LIVINGPROOF_BOOSTER_T1_ROOT", None)
    prepare_script = textwrap.dedent(
        """
        import socket
        import subprocess
        import sys


        def _block(*args, **kwargs):
            raise RuntimeError(f"Unexpected network or subprocess call attempted: {args!r}")


        socket.create_connection = _block
        socket.getaddrinfo = _block
        socket.socket.connect = _block
        socket.socket.connect_ex = _block
        socket.socket.sendto = _block
        socket.socket.sendmsg = _block
        subprocess.Popen = _block

        from lpl_t1.runtime import main as runtime_main

        assert runtime_main([sys.argv[1]]) == 0
        """
    )
    _run([str(python), "-I", "-c", prepare_script, str(runtime)], env=prepare_env)
    expected_scenarios = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "verifier" / "scenarios").glob("*.json"))
    }
    script = textwrap.dedent(
        """
        import hashlib
        import importlib.metadata
        import json
        import math
        import os
        import socket
        import subprocess
        import sys
        from pathlib import Path


        def _block(*args, **kwargs):
            raise RuntimeError(f"Unexpected network or subprocess call attempted: {args!r}")


        socket.create_connection = _block
        socket.getaddrinfo = _block
        socket.socket.connect = _block
        socket.socket.connect_ex = _block
        socket.socket.sendto = _block
        socket.socket.sendmsg = _block
        subprocess.Popen = _block

        names = {dist.metadata["Name"] for dist in importlib.metadata.distributions()}
        assert "livingproof-sim-mujoco" not in names, sorted(names)
        try:
            import livingproof_sim_mujoco
        except ImportError:
            pass
        else:
            raise SystemExit("livingproof-sim-mujoco imported")

        from lpl_t1 import pins
        from livingproof_robot import load_robot, validate_scenario_configs

        runtime_root = Path(os.environ["LIVINGPROOF_BOOSTER_T1_ROOT"])
        pins.verify(runtime_root)
        scenario_configs = validate_scenario_configs("t1")
        robot = load_robot("t1")
        model = robot.model()
        path = Path(model.path)
        assert path.is_file(), path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == model.sha256
        assert path.is_relative_to(runtime_root)
        sensors = {
            "sensors": {
                "local_linvel": [0.0, 0.0, 0.0],
                "gyro": [0.0, 0.0, 0.0],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            },
            "joints": {
                name: {"position": 0.0, "velocity": 0.0} for name in model.actuators
            },
        }
        targets = robot.control(sensors, {"velocity_command": [0.2, 0.0, 0.0]})
        assert list(targets) == list(model.actuators)
        assert all(type(value) is float and math.isfinite(value) for value in targets.values())
        assert "livingproof_sim_mujoco" not in sys.modules
        print(
            json.dumps(
                {
                    "actuators": len(targets),
                    "sha256": model.sha256,
                    "scenarios": scenario_configs,
                }
            )
        )
        """
    )
    child_env = os.environ.copy()
    child_env.pop("MUJOCO_GL", None)
    child_env.pop("PYOPENGL_PLATFORM", None)
    child_env.pop("PYTHONPATH", None)
    child_env["LIVINGPROOF_BOOSTER_T1_ROOT"] = str(runtime)
    done = subprocess.run(
        [str(python), "-I", "-c", script],
        capture_output=True,
        text=True,
        env=child_env,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    summary = json.loads(done.stdout.splitlines()[-1])
    assert summary["actuators"] == 23
    assert summary["scenarios"] == expected_scenarios
