import subprocess
import sys

import pytest


@pytest.mark.real_process("Each execution support module must import in a fresh interpreter.")
@pytest.mark.parametrize(
    "module_name",
    ("feedbax.training.methods", "feedbax.orchestration.runpod"),
)
def test_execution_support_modules_import_in_a_fresh_process(module_name: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
