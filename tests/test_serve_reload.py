"""Studio's backend restarts after any edit to a project package that its worker may not have loaded."""

import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
from threading import Event, Thread

import pytest

from feedbax.web import serve
from tests.support.hang import HANG_SECONDS


@pytest.fixture
def package(tmp_path):
    directory = tmp_path / "project" / "package"
    (directory / "inner").mkdir(parents=True)
    for name in ("known.py", "inner/nested.py"):
        path = directory / name
        path.write_text("a = 1\n")
        os.utime(path, ns=(10**18, 10**18))
    return directory


@pytest.fixture
def supervise(package, monkeypatch):
    """Supervise real processes as the package's workers until the last one exits, and check how many there were.

    Each of ``edits`` runs once the reloader has nothing left to do but wait. Starting a worker runs the next of
    ``during_start``.
    """
    def run(edits=(), during_start=(), workers=1):
        started, starting, waiting, done = Queue(), iter(during_start), Event(), Event()
        any_ready = serve._any_ready
        failures = []

        def start(_self):
            waiting.clear()
            process = subprocess.Popen(["cat"], stdin=subprocess.PIPE)
            started.put(process)
            if done.is_set():
                process.stdin.close()
            next(starting, lambda: None)()
            return process

        def observed(descriptors, timeout=None):
            if timeout is None:
                waiting.set()
            return any_ready(descriptors, timeout)

        def drive():
            process = None
            remaining = iter(edits)
            try:
                for index in range(workers):
                    process = started.get(timeout=HANG_SECONDS)
                    if index >= len(during_start):
                        assert waiting.wait(timeout=HANG_SECONDS)
                        next(remaining, lambda: None)()
                assert started.empty()
            except BaseException as error:
                failures.append(error)
            finally:
                done.set()
                if process is not None:
                    process.stdin.close()
                while not started.empty():
                    started.get().stdin.close()

        monkeypatch.setattr(serve._Reload, "_start", start)
        monkeypatch.setattr(serve, "_any_ready", observed)
        driver = Thread(target=drive)
        driver.start()
        with pytest.raises(SystemExit) as ended:
            serve._Reload("unused:app", [], [package]).run()
        driver.join()
        assert not failures, failures
        assert ended.value.code == 0

    return run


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


def _save_atomically(package):
    """A new file renamed over the old one, as many editors save."""
    saved = package / "inner" / "nested.py.tmp"
    saved.write_text("a = 1000\n")
    saved.replace(package / "inner" / "nested.py")


def _add_folder(package):
    (package / "added").mkdir()
    (package / "added" / "again.py").write_text("b = 1\n")


@pytest.mark.parametrize("edit", [
    lambda package: (package / "inner" / "again.py").write_text("b = 1\n"),
    lambda package: (package / "inner" / "nested.py").unlink(),
    lambda package: (package / "known.py").rename(package / "renamed.py"),
    lambda package: package.parent.rename(package.parent.with_name("moved")),
    _modify,
    _resize,
    _save_atomically,
    _add_folder,
], ids=["add", "delete", "rename", "move-project", "modify", "resize", "atomic-save", "add-folder"])
def test_each_edit_restarts_the_backend_once(supervise, package, edit):
    """Caught: plans and catalogs that keep the old package after a file is added, removed, renamed, saved or restored."""
    supervise([lambda: edit(package)], workers=2)


def test_a_package_folder_that_returns_restarts_the_backend(supervise, package):
    """Caught: a package removed and put back, as by a branch switch, that Studio never loads again."""
    kept = package.parent.with_name("kept")
    shutil.copytree(package.parent, kept)
    edits = [lambda: shutil.rmtree(package.parent), lambda: kept.rename(package.parent)]
    supervise(edits, workers=3)


def test_an_edit_made_while_a_worker_starts_restarts_it(supervise, package):
    """Caught: a baseline taken after a worker starts, which hides a file added while the worker was starting."""
    during_start = (
        lambda: (package / "first.py").write_text("c = 1\n"),
        lambda: (package / "second.py").write_text("d = 1\n"),
    )
    supervise(during_start=during_start, workers=3)


@pytest.mark.real_process("A backend worker told to stop with unfinished work must really exit, within a bound.")
@pytest.mark.parametrize(("factory", "stop"), [
    ("tests.support.held_request:app", "SIGTERM"),
    # uvicorn re-raises the signal it stopped for; only an interrupt ends the process through interpreter exit.
    ("tests.support.held_request:executor_app", "SIGINT"),
])
def test_a_worker_told_to_stop_ends_work_that_never_ends(factory, stop):
    """Caught: a backend sent SIGTERM while a request hangs, or while a thread pool task waits on a download or the
    Store lock, waits for it forever, so every new window's ticket times out until someone kills the process."""
    from contextlib import closing
    import signal
    import socket
    import sys

    from feedbax.host.platform import ProcessExit
    from feedbax.web.start_phases import spawned_environment
    from tests.support.held_request import HELD_VARIABLE

    entered, held = os.pipe()
    with socket.socket() as listener, open(entered, "rb", buffering=0) as entered_file:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        worker = subprocess.Popen(
            [sys.executable, "-m", "feedbax.web.serve", "--worker", factory, str(listener.fileno())],
            pass_fds=(listener.fileno(), held), env=spawned_environment() | {HELD_VARIABLE: str(held)}, cwd=Path(__file__).parents[1],
        )
        os.close(held)
        try:
            with socket.create_connection(listener.getsockname()) as client, closing(ProcessExit(worker.pid)) as exited:
                client.sendall(b"GET /held HTTP/1.1\r\nHost: test\r\n\r\n")
                assert serve._any_ready([entered_file, exited], HANG_SECONDS) and entered_file.read(1) == b"\0"
                worker.send_signal(getattr(signal, stop))
                worker.wait(timeout=HANG_SECONDS)
        finally:
            worker.kill()
            worker.wait()
