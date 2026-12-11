# Booster T1 manual

This robot package pins the Booster T1 model and a published walking controller
and registers them as the `t1` robot. Start with the existing
[installation and configuration guide](../README.md).
It does not train controllers, select a world or a scenario, or certify real-world robot safety.

The package does not import a simulator. Physics and world translation stay
with the simulator that loads the robot by name. The guide describes the
Playground policy the provider runs, and the stock profile that remains a
published record. Read those limits before interpreting a result.

## Build and preview this manual

From the repository root, with Python 3.12:

```sh
python3 -m venv .cache/docs-venv
.cache/docs-venv/bin/pip install --require-hashes -r tools/docs/requirements.lock
python3 tools/docs/install-task.py
PATH="$PWD/.cache/docs-bin:$PATH" .cache/docs-venv/bin/python tools/docs/build.py
python3 -m http.server 8000 --directory artifacts/docs/html
```

Open http://localhost:8000/ and search for `playground`. This documentation build
never runs the simulation tasks or downloads robot models and controllers.
The dependency lock is the published guidelines v7.10.8 manual toolchain,
including its browser/test tools; only the renderer is used by this build.

## Related manuals

Use [Documentation home](https://docs.livingprooflabs.com/) to discover the
simulator, capability specifications, verifier, and reporter manuals. Their
responsibilities remain separate; this manual does not copy their contracts.
