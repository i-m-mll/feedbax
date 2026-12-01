"""Studio's backend restarts after any edit to a project package that its worker may not have loaded."""

import os
from types import SimpleNamespace

import pytest

from feedbax.web import serve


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
def supervise(package, monkeypatch):
    """Serve the package with fake workers, and give the events in order.

    Each of ``polls`` runs in place of the wait before one look at the package, and the supervisor is told to stop
    after the last. Starting a worker runs the next of ``during_start``.
    """
    def run(events, polls, during_start=()):
        remaining, starting = iter(polls), iter(during_start)

        class Worker:
            def __init__(self, *_args, **_kwargs):
                self.code = None
                events.append("start")
                next(starting, lambda: None)()

            def poll(self):
                return self.code

            def terminate(self):
                self.code = 0
                events.append("stop")

            def wait(self, timeout=None):
                return self.code

        class Stopping:
            stopped = False

            def set(self):
                self.stopped = True

            def is_set(self):
                return self.stopped

            def wait(self, _seconds):
                if (poll := next(remaining, None)) is None:
                    self.set()
                else:
                    poll()
                return self.stopped

        monkeypatch.setattr(serve, "project_package_sources", lambda: [package])
        monkeypatch.setattr(serve, "subprocess", SimpleNamespace(Popen=Worker))
        monkeypatch.setattr(serve, "Event", Stopping)
        serve.serve("unused:app", [])
        return events

    return run


def _unchanged():
    pass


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


@pytest.mark.parametrize("edit", [
    lambda package: (package / "inner" / "again.py").write_text("b = 1\n"),
    lambda package: (package / "inner" / "nested.py").unlink(),
    lambda package: (package / "known.py").rename(package / "renamed.py"),
    _modify,
    _resize,
], ids=["add", "delete", "rename", "modify", "resize"])
def test_each_edit_restarts_the_backend_once(supervise, package, edit):
    """Caught: plans and catalogs that keep the old package after a file is added, removed, renamed or restored."""
    events = []

    def edited():
        events.append("edit")
        edit(package)

    supervise(events, [_unchanged, edited, _unchanged, _unchanged])
    assert events == ["start", "edit", "stop", "start", "stop"]


def test_an_edit_made_while_a_worker_starts_restarts_it(supervise, package):
    """Caught: a baseline taken after a worker starts, which hides a file added while the worker was starting."""
    during_start = (
        lambda: (package / "first.py").write_text("c = 1\n"),
        lambda: (package / "second.py").write_text("d = 1\n"),
    )
    events = supervise([], [_unchanged] * 4, during_start)
    assert events == ["start", "stop"] * 3
