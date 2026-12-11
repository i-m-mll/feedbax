"""The one limit after which a test, or a gate it installs in a worker, treats a wait as hung.

A wait in the tests ends when the state it waits for arrives. This limit only turns a hang into a failure;
it is not an estimate of how long anything takes, so no wait carries a deadline of its own.
"""

from collections.abc import Callable
from time import monotonic, sleep

HANG_SECONDS = 120


def hold_until(released: Callable[[], bool], what: str) -> None:
    """Hold a gate a test installed in a worker until ``released()``; raise if the test has not released ``what``
    within the hang limit."""
    deadline = monotonic() + HANG_SECONDS
    while not released():
        if monotonic() > deadline:
            raise TimeoutError(f"The test did not release {what}.")
        sleep(.005)
