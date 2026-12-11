"""The versions a Feedbax checkout's own lock resolves, for locking a project offline within them."""

import json
from pathlib import Path
import subprocess

from tests.support.hang import HANG_SECONDS


def checkout_pins(checkout: Path) -> list[str]:
    """Requirement lines for every package the checkout installs, so an offline lock needs only wheels its environment has."""
    exported = subprocess.run(
        ["uv", "export", "--frozen", "--no-emit-project", "--no-hashes", "--all-extras", "--all-groups"],
        cwd=checkout, check=True, capture_output=True, text=True, timeout=HANG_SECONDS,
    ).stdout
    return [line for line in exported.splitlines() if line and not line.startswith(("#", " "))]


def constraint_dependencies(checkout: Path) -> str:
    """The checkout's pins as the value of ``constraint-dependencies`` in a ``[tool.uv]`` table."""
    return json.dumps(checkout_pins(checkout))
