"""Every xdist worker collects the whole suite before its first test, so collection imports only what tests share."""

import pytest

from tests.support.collection import COLLECTED_MODULES

# Each is imported by the code or test that uses it, inside the function that uses it.
UNSHARED = ("IPython", "mujoco.mjx", "plotly.offline", "scipy")


# Catches: a test module, or a Feedbax module one imports, importing one of these at module level, which every worker
# of every run then pays for before its first test.
def test_collection_imports_no_unshared_dependency(request: pytest.FixtureRequest) -> None:
    collected = request.config.stash[COLLECTED_MODULES]
    assert [name for name in UNSHARED if name in collected] == []
