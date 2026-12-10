"""Reach the Studio Service of a home, starting it for the caller when the home is not the installed one."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from feedbax.desktop.control import call_control
from feedbax.desktop.release import AddressedHome, AppPaths
from feedbax.host.python import python_argv

_STOP_SECONDS = 30


class StudioNotRunning(ValueError):
    def __init__(self, home: Path) -> None:
        self.home = home
        super().__init__(f"Studio is not running at {home}")


class ServiceFailed(RuntimeError):
    def __init__(self, home: Path, log: Path) -> None:
        super().__init__(f"The Studio Service at {home} exited before it was ready; see {log}")


@dataclass(frozen=True)
class ReachedService:
    """A Service that answered: its control socket and its answer to ``health``."""

    control: Path
    health: dict


def _health(control: Path, on_busy: Callable[[], None]) -> dict | None:
    """The answer of the Service at ``control`` to ``health``, however long a busy one takes, or None if no Service
    listens there."""
    try:
        return call_control(control, "health", timeout=None, on_wait=on_busy)
    except (FileNotFoundError, ConnectionRefusedError):
        return None


def await_install(paths: AppPaths, on_wait: Callable[[], None]) -> bool:
    """Whether an installer held ``installing.lock`` in the home's control folder; if one did, return once it has
    released it, which it does when the new Service has started or the installer has ended.

    ``on_wait`` runs before the wait. The installer's own limit bounds it: the deploy ends an installer that
    exceeds it, and the kernel releases the lock with it.
    """
    try:
        descriptor = os.open(paths.control / "installing.lock", os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            on_wait()
        fcntl.flock(descriptor, fcntl.LOCK_SH)
        return True
    finally:
        os.close(descriptor)


@contextmanager
def service_at(home: AddressedHome, *, on_busy: Callable[[], None] = lambda: None) -> Iterator[ReachedService]:
    """The Service at ``home``, once it has answered ``health``.

    A Service that answers is used and left running; one that accepts the connection is waited for, and ``on_busy``
    runs once it has been slow to answer. At a home other than the installed one, a Service is otherwise started
    with this interpreter, owned by this process, and ended when the context exits; the Host it starts is not ended
    with it, and finishes its jobs. At the installed home only launchd starts the Service, so a missing socket or a
    refused connection raises `StudioNotRunning`.
    """
    paths = home.paths
    control = paths.service_socket
    if (health := _health(control, on_busy)) is not None:
        yield ReachedService(control, health)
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
        yield ReachedService(control, call_control(control, "health", timeout=None, on_wait=on_busy))
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=_STOP_SECONDS)
