"""Every xdist worker collects the whole suite before its first test, so collection imports only what tests share."""

from pathlib import Path
import subprocess
import sys

import pytest

from tests.support.collection import COLLECTED_MODULES
from tests.support.hang import HANG_SECONDS

# Each is imported by the code or test that uses it, inside the function that uses it.
UNSHARED = ("IPython", "mujoco.mjx", "plotly.offline", "scipy")


# Catches: a test module, or a Feedbax module one imports, importing one of these at module level, which every worker
# of every run then pays for before its first test.
def test_collection_imports_no_unshared_dependency(request: pytest.FixtureRequest) -> None:
    collected = request.config.stash[COLLECTED_MODULES]
    assert [name for name in UNSHARED if name in collected] == []


# Catches: the root conftest or one of its plugins importing JAX at module level. The xdist controller loads them before
# it starts a single worker and never runs a test, so every distributed run starts its workers that much later.
@pytest.mark.real_process("A fresh interpreter must load the conftest and its plugins without importing JAX.")
def test_conftest_and_plugins_import_no_jax() -> None:
    probe = "import sys, tests.conftest as c; [__import__(p) for p in c.pytest_plugins]; print('jax' in sys.modules)"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=root, capture_output=True, text=True, timeout=HANG_SECONDS, check=True
    )
    assert result.stdout.strip() == "False"
