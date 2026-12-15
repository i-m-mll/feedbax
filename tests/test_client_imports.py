"""A project command's client imports no project package, registry or planner."""

import json
import os
import subprocess
import sys

import pytest

from tests.support.hang import HANG_SECONDS

_FORBIDDEN = (
    "feedbax.application.composition", "feedbax.plugins.bootstrap", "feedbax.planner", "feedbax.project_environment",
)
"""What plans, discovers plugins and loads registries, or prepares an environment. `feedbax.plugins.declarations`
is the metadata the contracts validate keys with, and loads no plugin."""

_CLIENT = """
import json, sys
from feedbax.cli import main
code = main(sys.argv[1:])
print(json.dumps({"code": code, "modules": sorted(sys.modules)}))
"""


@pytest.mark.real_process("The client's imports are measured in a fresh interpreter, which pytest's own has not loaded.")
@pytest.mark.parametrize("command", ["run", "status", "help apply"])
def test_a_client_command_loads_no_project_code(command, tmp_path):
    """Caught: a client that plans, loads registries or prepares an environment in its own process."""
    env = {name: value for name, value in os.environ.items() if name != "FEEDBAX_HOME"} | {"HOME": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", _CLIENT, *command.split(), str(tmp_path), "--json"],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=HANG_SECONDS,
    )
    reported = json.loads(result.stdout.splitlines()[-1])
    assert reported["code"] == 2 and json.loads(result.stderr)["code"] == "studio_not_running", result.stderr
    assert [
        module for module in reported["modules"]
        if any(module == name or module.startswith(f"{name}.") for name in _FORBIDDEN)
    ] == []
