"""Reach the Studio Service of a home, starting it for the caller when the home is not the installed one."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from feedbax.desktop.control import call_control
from feedbax.desktop.release import AddressedHome
from feedbax.host.python import python_argv

_STOP_SECONDS = 30


class StudioNotRunning(ValueError):
    def __init__(self, home: Path) -> None:
        self.home = home
        super().__init__(f"Studio is not running at {home}")


class ServiceFailed(RuntimeError):
    def __init__(self, home: Path, log: Path) -> None:
        super().__init__(f"The Studio Service at {home} exited before it was ready; see {log}")


def _answers(control: Path, on_busy: Callable[[], None]) -> bool:
    """Whether a Service listens at ``control``, waiting for one that is busy however long it takes."""
    try:
        call_control(control, "health", timeout=None, on_wait=on_busy)
    except (FileNotFoundError, ConnectionRefusedError):
        return False
    return True


@contextmanager
def service_at(home: AddressedHome, *, on_busy: Callable[[], None] = lambda: None) -> Iterator[Path]:
    """The control socket of the Service at ``home``.

    A Service that answers is used and left running; one that accepts the connection is waited for, and ``on_busy``
    runs once it has been slow to answer. At a home other than the installed one, a Service is otherwise started
    with this interpreter, owned by this process, and ended when the context exits; the Host it starts is not ended
    with it, and finishes its jobs. At the installed home only launchd starts the Service, so a missing socket or a
    refused connection raises `StudioNotRunning`.
    """
    paths = home.paths
    control = paths.service_socket
    if _answers(control, on_busy):
        yield control
        return
    if home.installed:
        raise StudioNotRunning(paths.state)
    root = paths.instance_root
    assert root is not None
    paths.logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = paths.logs / "service.log"
    ready, signalled = os.pipe()
    try:
        with log.open("ab") as output:
            process = subprocess.Popen(
                python_argv(
                    sys.executable, "-m", "feedbax.desktop", "--home", str(root), "serve", "--ready-fd", str(signalled),
                    "--owner-pid", str(os.getpid()),
                ),
                stdin=subprocess.DEVNULL, stdout=output,
                stderr=output, pass_fds=(signalled,), start_new_session=True,
            )
        os.close(signalled)
        signalled = -1
        with os.fdopen(ready, "rb") as reply:
            ready = -1
            started = reply.readline() == b"ready\n"
    finally:
        for descriptor in (ready, signalled):
            if descriptor >= 0:
                os.close(descriptor)
    try:
        if not started:
            process.wait(timeout=_STOP_SECONDS)
            raise ServiceFailed(root, log)
        yield control
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=_STOP_SECONDS)
