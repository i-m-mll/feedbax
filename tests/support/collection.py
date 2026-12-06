"""Record what collection imported, and keep the collected heap out of later garbage collections."""

import gc
import sys

import pytest

COLLECTED_MODULES = pytest.StashKey[frozenset[str]]()


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    session.config.stash[COLLECTED_MODULES] = frozenset(sys.modules)
    # Modules, test functions and their parameters live for the whole session, so every later full collection would
    # otherwise traverse them again.
    gc.freeze()
