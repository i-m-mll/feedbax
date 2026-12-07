"""End each xdist worker as soon as it has reported its session.

After a worker's `pytest_sessionfinish` has torn down its session fixtures and sent `workerfinished`, the
controller needs nothing more from it. What a normal exit would still do is cost paid at the end of every
run, by all workers at once: pytest's unraisable-exception cleanup collects the whole heap five times, JAX's
`atexit` handler destroys its backends, and the interpreter frees every object.

A worker none of whose tests failed also removes its own temporary directory, in parallel with the other
workers. Left in place, it would be removed by the controller of some later run, one tree after another,
when that controller exits.
"""

import os
from pathlib import Path
import sys

from _pytest.pathlib import rm_rf
import pytest


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_sessionfinish(session: pytest.Session):
    result = yield
    if hasattr(session.config, "workerinput"):
        if session.testsfailed == 0 and (basetemp := session.config.option.basetemp):
            rm_rf(Path(basetemp))
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(session.exitstatus))
    return result
