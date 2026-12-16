"""Fresh-process regressions for application import layering."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.real_process("Each application module must import in a fresh interpreter that has loaded nothing before it.")
@pytest.mark.parametrize(
    "module_name",
    (
        "feedbax.host.light_worker",
        "feedbax.orchestration.runpod",
        "feedbax.web.app",
    ),
)
def test_application_modules_import_in_fresh_process(module_name: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo_root), env.get("PYTHONPATH"))))

    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

