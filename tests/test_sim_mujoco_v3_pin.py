# SPDX-License-Identifier: Apache-2.0
"""Check the installed MuJoCo simulator against the PyPI lock and its CLI contract."""

import importlib.metadata
import re
import subprocess
import sys
import tomllib
from urllib.parse import urlsplit

from packaging.requirements import Requirement

from lpl_t1 import ROOT

ADAPTER = "lpl_t1.adapter:ROBOT"
DIST = "livingproof-sim-mujoco"
REGISTRY = "https://pypi.org/simple"
MIN_VERSION = (3, 10, 2)


def test_simulator_requirement_registry_lock_and_install_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    uv = project["tool"]["uv"]
    (req,) = (
        r for dep in project["project"]["dependencies"] if (r := Requirement(dep)).name == DIST
    )
    assert req.url is None and DIST not in uv["sources"]
    assert req.extras == {"media", "torch"}
    assert any(Requirement(dep).name == "torch" for dep in project["project"]["dependencies"])
    assert uv["sources"]["torch"] == {"index": "pytorch-cpu"}
    (cpu,) = (index for index in uv["index"] if index["name"] == "pytorch-cpu")
    assert cpu["url"] == "https://download.pytorch.org/whl/cpu" and cpu["explicit"] is True

    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (simulator,) = (p for p in lock["package"] if p["name"] == DIST)
    assert simulator["source"] == {"registry": REGISTRY}
    version = simulator["version"]
    assert re.fullmatch(r"3\.\d+\.\d+", version), version
    assert tuple(map(int, version.split("."))) >= MIN_VERSION and version in req.specifier
    assert importlib.metadata.version(DIST) == version
    assert set(simulator["optional-dependencies"]) >= {"media", "torch"}
    prefix = f"livingproof_sim_mujoco-{version}"
    source = simulator["sdist"]
    wheels = simulator["wheels"]
    assert source["url"].endswith(f"/{prefix}.tar.gz")
    assert wheels
    for wheel in wheels:
        name = urlsplit(wheel["url"]).path.rsplit("/", 1)[-1]
        assert name.startswith(f"{prefix}-") and name.endswith(".whl")
    for artifact in [source, *wheels]:
        url = urlsplit(artifact["url"])
        assert url.scheme == "https" and url.netloc == "files.pythonhosted.org"
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", artifact["hash"])
    torch = [p for p in lock["package"] if p["name"] == "torch"]
    assert torch and all(p["source"] == {"registry": cpu["url"]} for p in torch)
    assert not any(p["name"].startswith(("cuda-", "nvidia-")) for p in lock["package"])


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", *args], capture_output=True, text=True, timeout=120, cwd=ROOT
    )


def test_installed_stand_command_requires_lock():
    result = _run("livingproof_sim_mujoco.walk", "stand", ADAPTER, "--configuration", "stock")
    assert result.returncode == 2, result.stderr
    assert "required" in result.stderr and "--lock" in result.stderr


def test_installed_evidence_command_requires_lock():
    result = _run("livingproof_sim_mujoco.evidence", ADAPTER, "stock", "out")
    assert result.returncode == 2, result.stderr
    assert "required" in result.stderr and "--lock" in result.stderr
