# The Python version must be checked before imports that another version may fail.
# Native pool budgets must be set before importing JAX or NumPy.
# ruff: noqa: E402
from scripts.bundled_python import require_bundled_python

require_bundled_python()

from tests.support.audit_hooks import record_audit_hooks

record_audit_hooks()

from collections.abc import Callable, Iterator
import logging.config
import os
from pathlib import Path
import shutil

from scripts.full_suite import auto_worker_count, configure_native_threads

configure_native_threads()

import pytest

import feedbax
from feedbax import revision as _revision


pytest_plugins = [
    "scripts.pytest_jax_cache", "tests.support.collection", "tests.support.host", "tests.support.jax_caches",
    "tests.support.probe_plugin",
    "tests.support.worker_exit",
]


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    option = config.option
    if option.collectonly or option.showfixtures or option.show_fixtures_per_test:
        return auto_worker_count(None)
    here = config.invocation_params.dir
    return auto_worker_count([here / arg.split("::", 1)[0] for arg in config.args])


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
    """Forget the pairings earlier compiles in this process made, and return how to forget them again."""
    from feedbax.execution.trial_resolution import PAIRS
    from feedbax.planner.project_plan import TRAIN_PREPARATIONS

    def forget() -> None:
        PAIRS.clear()
        TRAIN_PREPARATIONS.clear()

    forget()
    return forget


@pytest.fixture
def enable_jax_x64() -> Iterator[None]:
    """Enable JAX x64 within one test's scope."""
    import jax

    with jax.enable_x64(True):
        yield
