# The Python version must be checked before imports that another version may fail.
# Native pool budgets must be set before importing JAX or NumPy.
# ruff: noqa: E402
from functools import partial
from scripts.bundled_python import require_bundled_python

require_bundled_python()

from tests.support.audit_hooks import record_audit_hooks

record_audit_hooks()

from collections.abc import Callable, Iterator
import gc
import itertools
import logging.config
import re
from pathlib import Path

from scripts.full_suite import PROCESS_MARKS, auto_worker_count, names_only_files, configure_native_threads

configure_native_threads()

import pytest
from _pytest.mark.expression import Expression


pytest_plugins = [
    "scripts.pytest_jax_cache", "tests.support.collection", "tests.support.commands", "tests.support.thread_failures", "tests.support.host", "tests.support.jax_caches",
    "tests.support.bytecode_store", "tests.support.probe_plugin", "tests.support.served",
    "tests.support.worker_exit",
]


# Each real-process or timed test can start a Host and job workers of its own; twelve at once exhausted memory.
REAL_PROCESS_WORKERS = 4
# What `admit` books for each real-process or timed worker. `pytest -m round -n 4` on develop, 6 December 2026, measured
# each xdist worker's peak physical footprint with the Hosts and job workers it starts at 3.16 to 4.45 GiB (the
# session's peak 11.84 GiB). admit.toml books the in-process tests' workers.
REAL_PROCESS_COST = {"mem_per_worker": "4.5GiB", "min": 1}
_MARKER_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _marked(marks: dict[str, bool], name: str, **_) -> bool:
    return marks.get(name, False)


def runs_process_tests_only(config: pytest.Config) -> bool:
    """Whether the session's `-m` selects only tests marked `real_process` or `timed`, whatever other markers they
    carry.

    The default `-m` of `addopts` leaves those tests out, so a session that names neither mark selects none of them.
    """
    markexpr = config.option.markexpr
    if not markexpr:
        return False
    expression = Expression.compile(markexpr)
    others = sorted(set(_MARKER_NAME.findall(markexpr)) - {"and", "or", "not", *PROCESS_MARKS})

    def selects(process_marks: tuple[bool, ...]) -> bool:
        return any(
            expression.evaluate(
                partial(_marked, {**dict(zip(others, values)), **dict(zip(PROCESS_MARKS, process_marks))})
            )
            for values in itertools.product((False, True), repeat=len(others))
        )

    unmarked = (False,) * len(PROCESS_MARKS)
    marked = [marks for marks in itertools.product((False, True), repeat=len(PROCESS_MARKS)) if marks != unmarked]
    return any(selects(marks) for marks in marked) and not selects(unmarked)


def named_paths(config: pytest.Config) -> list[Path]:
    """The paths the session's arguments name, without any `::test` suffix."""
    here = config.invocation_params.dir
    return [here / arg.split("::", 1)[0] for arg in config.args]


@pytest.hookimpl(optionalhook=True)
def pytest_admit_cost(config: pytest.Config) -> dict | None:
    """A run of named files accepts one worker; the suite waits for admit.toml's minimum."""
    if runs_process_tests_only(config):
        return REAL_PROCESS_COST
    return {"min": 1} if names_only_files(named_paths(config)) else None


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    option = config.option
    if option.collectonly or option.showfixtures or option.show_fixtures_per_test:
        return auto_worker_count(None)
    workers = auto_worker_count(named_paths(config))
    return min(workers, REAL_PROCESS_WORKERS) if runs_process_tests_only(config) else workers


@pytest.fixture(scope="session", autouse=True)
def _no_studio_home() -> Iterator[None]:
    """Name no Studio data home for the session, so a test that reaches one without naming its own fails."""
    from feedbax.home import WEB_DATA_VARIABLE

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv(WEB_DATA_VARIABLE, raising=False)
        yield


@pytest.fixture(scope="session", autouse=True)
def _process_logging_stays_configured() -> Iterator[None]:
    """Refuse to reconfigure the worker's logging from a test.

    ``logging.config`` closes every existing handler, and a handler that closes its stream (absl's) can close
    pytest's capture of the worker, which errors every later test on it. Serve in-process with
    ``tests.support.uvicorn_thread.serving``."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("A test reconfigured the process's logging; serve in-process with tests.support.uvicorn_thread.serving.")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(logging.config, "dictConfig", refuse)
        patch.setattr(logging.config, "fileConfig", refuse)
        yield


@pytest.fixture
def fresh_checkout_revisions() -> Iterator[None]:
    """Forget the checkout revisions a test resolved, for tests that point `feedbax.__file__` at their own checkouts."""
    from feedbax import revision

    cache = revision._CHECKOUT_REVISION_CACHE
    kept = dict(cache)
    yield
    cache.clear()
    cache.update(kept)


@pytest.fixture
def first_compile() -> Callable[[], None]:
    """Forget the work earlier compiles in this process shared, and return how to forget it again."""
    from feedbax._recent import forget_every_recent
    from feedbax.contracts import identity

    def forget() -> None:
        forget_every_recent()
        # A value a test module made as it was imported lives for the session, with all that was derived from it and the
        # record of each payload it was found for.
        identity._READS.clear()
        for held in list(identity._MODELS.values()):
            if hasattr(value := held(), "__derived__"):
                object.__delattr__(value, "__derived__")
        gc.collect()  # A value still waiting to be collected is found by its content, and its work is not done again.

    forget()
    return forget


@pytest.fixture
def enable_jax_x64() -> Iterator[None]:
    """Enable JAX x64 within one test's scope."""
    import jax

    with jax.enable_x64(True):
        yield
