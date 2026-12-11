"""Studio apps whose startup has run, as the desktop backend serves them."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack

import pytest


@pytest.fixture
def served() -> Iterator[Callable]:
    """Return how to run a Studio app's startup and get its client; each app it started is stopped when the test ends."""
    from fastapi.testclient import TestClient

    with ExitStack() as stack:
        def started(app) -> TestClient:
            return stack.enter_context(TestClient(app))

        yield started
