"""Reach the Studio Service of a home, waiting for one that is starting, and starting one when the home is not the
installed one."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from feedbax.host import cache
from feedbax.desktop.control import call_control
from feedbax.desktop.release import AddressedHome, AppPaths
from feedbax.host.python import python_argv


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


class _Settling:
    """The Service holds ``owner.lock`` and does not answer as ready: it is starting or stopping."""


_SETTLING = _Settling()
_SETTLE_POLL_SECONDS = 0.05
"""How often a client waiting on a starting or stopping Service reads its state again."""


def _held(lock: Path) -> bool:
    """Whether a process holds ``lock``, probed with a shared lock as the Rust client and `await_install` probe it."""
    try:
        descriptor = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)


def _state(paths: AppPaths, on_busy: Callable[[], None]) -> ReachedService | _Settling | None:
    """The Service at ``paths`` read from its two facts: ready when its socket answers and does not say it is stopping;
    starting or stopping when it says so, or ``owner.lock`` is held and the socket is silent; absent (None) when the
    lock is free and the socket silent. A Service of another protocol is ready, for the caller to refuse."""
    control = paths.service_socket
    if (health := _health(control, on_busy)) is not None:
        return _SETTLING if health.get("status") == "stopping" else ReachedService(control, health)
    return _SETTLING if _held(paths.control / "owner.lock") else None


def service_at(home: AddressedHome, *, on_busy: Callable[[], None] = lambda: None) -> ReachedService:
    """The Service at ``home``, once it has answered ``health`` as ready.

    A Service that answers is used and left running; one that is busy, starting or stopping is waited for, without a
    deadline, and ``on_busy`` runs once when the wait is noticeable. With no Service at the installed home this raises
    `StudioNotRunning`: only launchd starts it there. At any other home this process starts one, unless another
    starter takes ``owner.lock`` first, in which case it waits for that one. Nothing ends with the caller: the Service
    ends by its own rule, and the Host it starts finishes its jobs.
    """
    paths = home.paths
    noticed = False

    def notice() -> None:
        nonlocal noticed
        if not noticed:
            noticed = True
            on_busy()

    starting: subprocess.Popen | None = None
    while True:
        state = _state(paths, notice)
        if isinstance(state, ReachedService):
            return state
        if state is None:
            if home.installed:
                raise StudioNotRunning(paths.state)
            if starting is not None and starting.poll() is not None:
                assert paths.instance_root is not None
                raise ServiceFailed(paths.instance_root, paths.logs / "service.log")
            starting = _start(paths) or starting
            continue
        notice()
        time.sleep(_SETTLE_POLL_SECONDS)


def _start(paths: AppPaths) -> subprocess.Popen | None:
    """A Service started at ``paths``, holding ``owner.lock``, which this process takes first so that concurrent
    starters start one Service between them; None when another process holds the lock.

    The Service holds the lock from its start to its end, so once it has exited the lock is free and its socket silent.
    """
    root = paths.instance_root
    assert root is not None
    paths.control.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = os.open(paths.control / "owner.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        paths.logs.mkdir(mode=0o700, parents=True, exist_ok=True)
        with cache.open_log(paths.logs / "service.log") as output:
            return subprocess.Popen(
                python_argv(sys.executable, "-m", "feedbax.desktop", "--home", str(root), "serve", "--owner-fd", str(lock)),
                stdin=subprocess.DEVNULL, stdout=output, stderr=output, pass_fds=(lock,), start_new_session=True,
            )
    finally:
        os.close(lock)
