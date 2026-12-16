"""One bytecode store for the tests whose project environment is not their subject.

Preparing an environment compiles its installed packages, about 30 processor seconds. ``project_environment`` keeps
that bytecode in a store that environments with the same installed packages share, but each test's home has a store
of its own. A test that shares this one finds the compile already done, so the compile starts once for the pytest
session, however many tests open an environment.
"""

import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from filelock import FileLock
import pytest

from feedbax.desktop.release import AppPaths
from feedbax.host.source import host_source
from feedbax.project_environment import EnvironmentFailure, StudioFeedbax, project_environment
from tests.support.hang import HANG_SECONDS


def prepared_store(root: Path, *, uv: str) -> Path:
    """The store at ``root``/bytecode holding the installed packages of ``environment_project``, compiled once under
    a lock that every worker of the session takes, so that the first to need it compiles and the others find it."""
    # It imports JAX, which pytest's own process must not load with this plugin.
    from tests.support.environment_project import REPO, environment_project

    store = root / "bytecode"
    with FileLock(root / "bytecode.lock", timeout=HANG_SECONDS):
        if not (root / "bytecode.ready").exists():
            with TemporaryDirectory(prefix="prepare-", dir=root) as workspace:
                folder = environment_project(Path(workspace) / "repository")
                prepared = project_environment(
                    folder, uv=uv, feedbax=StudioFeedbax(host_source(), REPO), store=store,
                )
                assert not isinstance(prepared, EnvironmentFailure), prepared
                shutil.rmtree(Path(workspace) / "repository" / ".venv")
            (root / "bytecode.ready").touch()
    return store


def share_store(paths: AppPaths, store: Path) -> AppPaths:
    """Make the home at ``paths`` keep its project environments' bytecode in ``store``."""
    paths.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    (paths.cache / "bytecode").symlink_to(store, target_is_directory=True)
    return paths


@pytest.fixture(scope="session")
def shared_bytecode_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The session's store of compiled environment packages, for a test to give its home with ``share_store``."""
    root = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        root = root.parent
    uv = shutil.which("uv")
    assert uv is not None, "uv is not on PATH"
    return prepared_store(root, uv=uv)
