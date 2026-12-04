# SPDX-License-Identifier: Apache-2.0
"""The suite runs against this checkout and its own locked environment.

CI runs the tests in the shared Living Proof development image, which bundles its own copies
of the Living Proof packages. A bundled copy must not stand in for the checkout's code or for
the simulator that the checkout's lock selects.
"""

from pathlib import Path
import sys

import livingproof_sim_mujoco
import lpl_t1

ROOT = Path(__file__).resolve().parents[1]


def test_the_robot_package_under_test_is_this_checkouts_source():
    assert Path(lpl_t1.__file__).resolve().is_relative_to(ROOT / "src")


def test_the_simulator_comes_from_the_environment_that_the_lock_built():
    environment = Path(sys.prefix).resolve()
    assert Path(livingproof_sim_mujoco.__file__).resolve().is_relative_to(environment)
