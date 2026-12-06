"""Record what collection imported, and keep the collected heap out of later garbage collections."""

import gc
import sys

import pytest

COLLECTED_MODULES = pytest.StashKey[frozenset[str]]()
YOUNG_GENERATION_THRESHOLD = 100_000


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    session.config.stash[COLLECTED_MODULES] = frozenset(sys.modules)
    # Modules, test functions and their parameters live for the whole session, so every later full collection would
    # otherwise traverse them again.
    gc.freeze()
    # Tests allocate far more short-lived containers than long-lived ones; the default threshold of 700 collects
    # the young generation thousands of times per test.
    gc.set_threshold(YOUNG_GENERATION_THRESHOLD, *gc.get_threshold()[1:])
