"""Studio's backend restarts after any edit to a project package that its worker may not have loaded."""

import os

import pytest
import uvicorn
from uvicorn.supervisors import basereload

from feedbax.web.serve import _Reload


@pytest.fixture
def package(tmp_path):
    directory = tmp_path / "package"
    (directory / "inner").mkdir(parents=True)
    for name in ("known.py", "inner/nested.py"):
        path = directory / name
        path.write_text("a = 1\n")
        os.utime(path, ns=(10**18, 10**18))
    return directory


@pytest.fixture
def reload(package, monkeypatch):
    """A reloader whose workers are fakes: starting one makes the next edit in ``during_start``."""
    during_start = []

    class Worker:
        exitcode = None

        def start(self):
            if during_start:
                during_start.pop(0)()

        def terminate(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(basereload, "get_subprocess", lambda **_: Worker())
    monkeypatch.setattr(basereload, "HANDLED_SIGNALS", ())
    config = uvicorn.Config("unused:app", reload=True, reload_dirs=[str(package)], reload_delay=0, log_config=None)
    reloader = _Reload(config, target=lambda sockets: None, sockets=[])
    reloader.during_start = during_start
    return reloader


def _modify(package):
    """Same size, and an older time, as when a file is restored from a copy."""
    path = package / "known.py"
    path.write_text("a = 2\n")
    os.utime(path, ns=(10**17, 10**17))


def _resize(package):
    """A different size at the same time, as when two saves fall in one tick of the file system's clock."""
    path = package / "known.py"
    path.write_text("a = 1000\n")
    os.utime(path, ns=(10**18, 10**18))


@pytest.mark.parametrize(("edit", "changed"), [
    (lambda package: (package / "inner" / "again.py").write_text("b = 1\n"), ["inner/again.py"]),
    (lambda package: (package / "inner" / "nested.py").unlink(), ["inner/nested.py"]),
    (lambda package: (package / "known.py").rename(package / "renamed.py"), ["known.py", "renamed.py"]),
    (_modify, ["known.py"]),
    (_resize, ["known.py"]),
], ids=["add", "delete", "rename", "modify", "resize"])
def test_each_edit_restarts_the_backend_once(reload, package, edit, changed):
    """Caught: plans and catalogs that keep the old package after a file is added, removed, renamed or restored."""
    reload.startup()
    assert reload.should_restart() is None
    edit(package)
    assert [path.relative_to(package.resolve()).as_posix() for path in reload.should_restart()] == changed
    reload.restart()
    assert reload.should_restart() is None


def test_an_edit_made_while_a_worker_starts_restarts_it(reload, package):
    """Caught: a baseline taken on the first poll, which hides a file added while the worker was starting."""
    first, second = package / "first.py", package / "second.py"
    reload.during_start.extend((lambda: first.write_text("c = 1\n"), lambda: second.write_text("d = 1\n")))
    reload.startup()
    assert reload.should_restart() == [first.resolve()]
    reload.restart()
    assert reload.should_restart() == [second.resolve()]
