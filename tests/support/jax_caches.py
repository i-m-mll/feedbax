"""Bound what JAX's in-memory caches hold in a test process.

JAX keeps every program it lowers, and the executables and traces around it, for the life of the process.
Over the in-process tests that is about 70% of a worker's memory (3 of 4.4 GiB after an eighth of the tests).
After a test, once the process's footprint has grown `CLEAR_GROWTH_BYTES` since the last clear,
`jax.clear_caches()` drops them; the on-disk compilation cache serves what is compiled again.
"""

import os
import sys

import pytest

from scripts.process_memory import memory_reader

CLEAR_GROWTH_BYTES = 128 * 2**20

_footprint = memory_reader()
_pid = os.getpid()
_after_clear = _footprint(_pid)


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    global _after_clear
    if "jax" not in sys.modules or _footprint(_pid) - _after_clear < CLEAR_GROWTH_BYTES:
        return
    sys.modules["jax"].clear_caches()
    _after_clear = _footprint(_pid)
