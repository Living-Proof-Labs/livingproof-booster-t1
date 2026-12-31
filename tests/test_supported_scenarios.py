# SPDX-License-Identifier: Apache-2.0
"""The robot manifest declares the scenarios this package records support for.

livingproof-robot-manifest/0.1: ``scenarios`` names those ids. The provider does
not drive them. This file is excluded from the scenario-name search because it
contains those ids.
"""

import json
from importlib.resources import files

import pytest
from jsonschema import Draft202012Validator

from lpl_t1 import ROOT

SCHEMA = "robot-manifest.schema.json"
DECLARED = [
    "walk-hallway",
    "walk-corner",
    "walk-corner-left",
    "walk-corner-right",
    "walk-hallway-coaming-step-over",
    "walk-hallway-threshold-5cm",
    "walk-hallway-threshold-15cm",
    "walk-hallway-doorway-90cm",
    "walk-hallway-doorway-80cm",
    "walk-hallway-watertight-doorway",
    "climb-stairs-straight",
    "descend-stairs-straight",
    "walk-ramp-ada-incline",
    "walk-ramp-ada-decline",
    "walk-ramp-industrial-incline",
    "hold-ramp-industrial-slope",
    "walk-floor-uneven",
]


def _validate(document: dict) -> None:
    schema_path = files("livingproof_scenario_parameters").joinpath("robots", SCHEMA)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema.get("title") == "livingproof-robot-manifest/0.1"
    assert "scenarios" in schema.get("properties", {})
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(document), key=str)
    if errors:
        raise ValueError(
            "robot_manifest does not match "
            + SCHEMA
            + ": "
            + "; ".join(error.message for error in errors[:5])
        )


def test_manifest_declares_walk_hallway_and_walk_corner_and_validates_against_the_spec():
    """Declared scenarios validate against the packaged robot-manifest schema."""
    document = json.loads((ROOT / "manifest.json").read_text())
    assert document["format"] == "livingproof-robot-manifest/0.1"
    assert document["scenarios"] == DECLARED
    assert document["adapter"]["entry_point"] == "lpl_t1.robot:make_robot"

    groups = json.loads((ROOT / "pins.json").read_text())["groups"]
    assert "specs" not in groups
    for group in groups.values():
        repo = (
            str(group.get("repository", "")).strip().lower().removesuffix("/").removesuffix(".git")
        )
        assert "living-proof-labs/robot-capability-specs" not in repo

    _validate(document)
    illegal = {**document, "scenarios": ["Walk-Hallway"]}
    with pytest.raises(ValueError, match="robot_manifest"):
        _validate(illegal)
