# The Python version must be checked before imports that another version may fail.
# Native pool budgets must be set before importing JAX or NumPy.
# ruff: noqa: E402
from scripts.bundled_python import require_bundled_python

require_bundled_python()

from tests.support.audit_hooks import record_audit_hooks

record_audit_hooks()

from collections.abc import Callable, Iterator
import itertools
import logging.config
import os
from pathlib import Path
import re
import shutil

from scripts.full_suite import PROCESS_MARKS, auto_worker_count, configure_native_threads

configure_native_threads()

import pytest
from _pytest.mark.expression import Expression

import feedbax
from feedbax import revision as _revision


pytest_plugins = [
    "scripts.pytest_jax_cache", "tests.support.collection", "tests.support.commands", "tests.support.host", "tests.support.jax_caches",
    "tests.support.probe_plugin",
    "tests.support.worker_exit",
]


# Each real-process or timed test can start a Host and job workers of its own; twelve at once exhausted memory.
REAL_PROCESS_WORKERS = 4
# What `admit` books for each real-process or timed worker. `pytest -m round -n 4` on develop, 6 December 2026, measured
# each xdist worker's peak physical footprint with the Hosts and job workers it starts at 3.16 to 4.45 GiB (the
# session's peak 11.84 GiB). admit.toml books the in-process tests' workers.
REAL_PROCESS_COST = {"mem_per_worker": "4.5GiB", "min": 1}
_MARKER_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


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
                lambda name, **_: {**dict(zip(others, values)), **dict(zip(PROCESS_MARKS, process_marks))}.get(name, False)
            )
            for values in itertools.product((False, True), repeat=len(others))
        )

    unmarked = (False,) * len(PROCESS_MARKS)
    marked = [marks for marks in itertools.product((False, True), repeat=len(PROCESS_MARKS)) if marks != unmarked]
    return any(selects(marks) for marks in marked) and not selects(unmarked)


@pytest.hookimpl(optionalhook=True)
def pytest_admit_cost(config: pytest.Config) -> dict | None:
    return REAL_PROCESS_COST if runs_process_tests_only(config) else None


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    option = config.option
    if option.collectonly or option.showfixtures or option.show_fixtures_per_test:
        return auto_worker_count(None)
    here = config.invocation_params.dir
    workers = auto_worker_count([here / arg.split("::", 1)[0] for arg in config.args])
    return min(workers, REAL_PROCESS_WORKERS) if runs_process_tests_only(config) else workers


@pytest.fixture(scope="session", autouse=True)
def _isolated_repo_snapshot_cache(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep sealed test snapshots out of the per-checkout production snapshot cache.

    Tests that seal repo snapshots through a production entry point would otherwise share
    one content-addressed tree with real runs and with every other worker on the machine.
    Pytest's per-worker base temporary directory gives each xdist worker of each run its
    own parent, and prunes it on later runs.
    """
    cache_dir = tmp_path_factory.mktemp("repo-snapshot-cache", numbered=False)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FEEDBAX_REPO_SNAPSHOT_CACHE_DIR", str(cache_dir))
        yield
    # Sealed snapshot directories are read-only by design, which defeats pytest's own
    # temporary-directory pruning, so restore owner write permission before removal.
    for directory, _subdirectories, _files in os.walk(cache_dir, topdown=True):
        os.chmod(directory, 0o700)
    shutil.rmtree(cache_dir, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def _no_studio_home() -> Iterator[None]:
    """Name no Studio data home for the session, so a test that reaches one without naming its own fails."""
    from feedbax.home import TRAJECTORIES_VARIABLE, WEB_DATA_VARIABLE

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv(WEB_DATA_VARIABLE, raising=False)
        patch.delenv(TRAJECTORIES_VARIABLE, raising=False)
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


_WORKING_PACKAGE_ROOT = Path(feedbax.__file__).resolve().parent


@pytest.fixture(autouse=True)
def _isolate_test_checkout_revisions() -> Iterator[None]:
    """Discard synthetic checkout entries and preserve the imported code identity."""
    yield
    cache = _revision._CHECKOUT_REVISION_CACHE
    working_revision = cache.get(_WORKING_PACKAGE_ROOT)
    _revision._reset_checkout_revision_cache()
    if working_revision is not None:
        cache[_WORKING_PACKAGE_ROOT] = working_revision


@pytest.fixture(autouse=True)
def _tolerate_dirty_working_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report only the working checkout under test as clean to the provenance gate.

    Assembly now fails closed when the checkout supplying ``import feedbax`` has
    uncommitted changes, which is the normal state of a checkout someone is
    editing and running tests in. Tests that assemble a request are not the place
    that guarantee reproduces: they import the very source they are exercising.
    Only the real working package root is reported clean, so the tmp-checkout
    tests in ``tests/test_feedbax_revision_provenance.py`` and the assembly-gate
    tests still exercise genuine dirty detection.
    """
    original = _revision._feedbax_tree_is_dirty

    def _dirty(package_root: Path) -> bool:
        if package_root == _WORKING_PACKAGE_ROOT:
            return False
        return original(package_root)

    monkeypatch.setattr(_revision, "_feedbax_tree_is_dirty", _dirty)


_SUBPROCESS_DIRTY_TOLERANCE = '''\
"""Test-only startup hook: report the working checkout under test as clean.

Tests that run the real orchestration CLI in a child process exercise the
working checkout, which is routinely dirty while someone is editing it. The
in-process fixture cannot reach a child, so the same narrow tolerance is applied
here: only the real working package root is reported clean, and every other
path still goes through genuine Git dirty detection.
"""

from pathlib import Path

import feedbax
from feedbax import revision as _revision

_WORKING_PACKAGE_ROOT = Path(feedbax.__file__).resolve().parent
_original_tree_is_dirty = _revision._feedbax_tree_is_dirty


def _tree_is_dirty(package_root):
    if package_root == _WORKING_PACKAGE_ROOT:
        return False
    return _original_tree_is_dirty(package_root)


_revision._feedbax_tree_is_dirty = _tree_is_dirty
'''


@pytest.fixture
def subprocess_dirty_tolerance():
    """Return an installer for the child-process counterpart of the tolerance fixture.

    Call it with a directory that is first on the child's ``PYTHONPATH``; it
    writes a ``sitecustomize`` module there, which Python imports at interpreter
    startup before the CLI runs.
    """

    def install(directory: Path) -> None:
        (directory / "sitecustomize.py").write_text(_SUBPROCESS_DIRTY_TOLERANCE, encoding="utf-8")

    return install


@pytest.fixture
def first_compile() -> Callable[[], None]:
    """Forget the work earlier compiles in this process shared, and return how to forget it again."""
    from feedbax._recent import forget_every_recent

    forget = forget_every_recent
    forget()
    return forget


@pytest.fixture
def enable_jax_x64() -> Iterator[None]:
    """Enable JAX x64 within one test's scope."""
    import jax

    with jax.enable_x64(True):
        yield
