"""Third-party packages that importing a module must not load.

``tests/test_layer_order.py`` holds which Feedbax modules a module may import. This table holds the
third-party roots: each row names modules and the roots that importing them, in a fresh interpreter,
must leave out of ``sys.modules``. A root in a row also stands for the Feedbax modules that import it
at load (``feedbax.web`` loads ``fastapi``, ``feedbax.plot`` loads ``plotly``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.hang import HANG_SECONDS

ROOT = Path(__file__).resolve().parents[1]

ARRAYS = ("jax", "equinox", "diffrax", "optax")
PLOTTING = ("plotly",)
WEB = ("anyio", "fastapi", "httpx", "starlette", "uvicorn", "watchfiles")

ROWS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # The root facade and the plugin facade are what a downstream package imports first; their exports are lazy.
    "facades": (("feedbax", "feedbax.plugins"), (*ARRAYS, *PLOTTING, *WEB, "pydantic")),
    # A command's client answers `--help` and forwards to the backend without the web runtime or plot setup.
    "client": (("feedbax.cli", "feedbax.__main__"), (*PLOTTING, *WEB)),
    # Documents validate without the array runtime, so every contract module imports without it.
    "contracts": (("feedbax.contracts.*",), (*ARRAYS, *PLOTTING, *WEB)),
    # The core reads and writes projects, results and graphs without the web runtime.
    "core": (
        (
            "feedbax.builtins.templates.templates", "feedbax.compiler.graph_schema", "feedbax.compiler.serialization",
            "feedbax.orchestration.repo_snapshot", "feedbax.persistence.artifact_custody", "feedbax.project_folder",
            "feedbax.project_model_selection", "feedbax.training.methods",
        ),
        WEB,
    ),
}

_PROBE = """
import importlib, json, pkgutil, sys
modules, forbidden = json.loads(sys.argv[1]), json.loads(sys.argv[2])
loaded = {}
for name in modules:
    if name.endswith(".*"):
        package = importlib.import_module(name[:-2])
        names = [found.name for found in pkgutil.walk_packages(package.__path__, f"{package.__name__}.")]
    else:
        names = [name]
    for module in names:
        importlib.import_module(module)
        for root in forbidden:
            if root in sys.modules:
                loaded.setdefault(root, module)
print(json.dumps(loaded))
"""


@pytest.mark.real_process("A fresh interpreter importing each module must leave its forbidden roots unloaded.")
@pytest.mark.parametrize("row", sorted(ROWS))
def test_importing_a_module_leaves_its_forbidden_roots_unloaded(row, tmp_path):
    """Caught: a module that loads a heavy or optional package at import, such as a facade that imports jax."""
    modules, forbidden = ROWS[row]
    env = {name: value for name, value in os.environ.items() if name != "FEEDBAX_HOME"} | {
        "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
    }
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(modules), json.dumps(forbidden)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=HANG_SECONDS,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == {}


_REGISTRY = """
import asyncio, json
from jax._src import xla_bridge
from feedbax.application.composition import compose_application
asyncio.run(compose_application())
print(json.dumps(xla_bridge.backends_are_initialized()))
"""


@pytest.mark.real_process("The registry loads in a fresh interpreter, where nothing else has started the JAX runtime.")
def test_loading_the_registry_starts_no_jax_runtime(tmp_path):
    """Caught: a registry template, presentation or default built with JAX operations at load, which starts the XLA
    runtime and compiles eager operations in every backend's start."""
    env = {name: value for name, value in os.environ.items() if name != "FEEDBAX_HOME"} | {
        "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
    }
    result = subprocess.run(
        [sys.executable, "-c", _REGISTRY], cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
        timeout=HANG_SECONDS,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) is False
