import subprocess
import sys

import pytest

import feedbax
from feedbax.runtime.mapping import WhereDict


def test_runtime_mapping_is_available_from_package_root() -> None:
    assert feedbax.WhereDict is WhereDict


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
