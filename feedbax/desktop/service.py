"""Reach the Studio Service of a home by its state (`feedbax.process_state`), starting one when the home is not the
installed one."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from feedbax.contracts.refusal import ProtocolDiffers, Refused
from feedbax.desktop.control import call_operation
from feedbax.desktop.release import SERVICE_PROTOCOL, AddressedHome, AppPaths
from feedbax.host import cache
from feedbax.host.python import python_argv
from feedbax.process_state import Absent, Answer, Failed, Kind, Launched, Mismatch, Ready, Start, held, reach


class StudioNotRunning(ValueError):
    def __init__(self, home: Path) -> None:
        self.home = home
        super().__init__(f"Studio is not running at {home}")


class ServiceFailed(RuntimeError):
    def __init__(self, home: Path, log: Path | None) -> None:
        super().__init__(f"The Studio Service at {home} exited before it was ready; see {log}")


@dataclass(frozen=True)
class ReachedService:
    """A Service that answered: its control socket and its answer to ``health``."""

    control: Path
    health: dict


def await_install(paths: AppPaths, on_wait: Callable[[], None]) -> bool:
    """Whether an installer held ``installing.lock`` in the home's control folder; if one did, return once it has
    released it, which it does when the new Service has started or the installer has ended.

    ``on_wait`` runs before the wait. The installer's own limit bounds it: the deploy ends an installer that
    exceeds it, and the kernel releases the lock with it.
    """
    lock = paths.control / "installing.lock"
    if not held(lock):
        return False
    on_wait()
    try:
        descriptor = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return True
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH)
    finally:
        os.close(descriptor)
    return True


def service_kind(paths: AppPaths) -> Kind[dict]:
    """The Service at ``paths`` as a process kind: its identity is its answer to ``health``, which this client accepts
    when it speaks this client's protocol."""
    control = paths.service_socket

    def answer(on_wait: Callable[[], None]) -> Answer[dict] | None:
        try:
            health = call_operation(control, "health", timeout=None, on_wait=on_wait)
        except (FileNotFoundError, ConnectionRefusedError):
            return None
        return Answer(health, stopping=health.get("status") == "stopping")

    return Kind("Service", paths.control / "owner.lock", answer, lambda health: health["protocol"] == SERVICE_PROTOCOL)


def service_at(home: AddressedHome, *, on_busy: Callable[[], None] = lambda: None) -> ReachedService:
    """The Service at ``home``, once it has answered ``health`` as ready.

    A Service that answers is used and left running; one that is busy, starting or stopping is waited for, and
    ``on_busy`` runs once when the wait is noticeable. With no Service at the installed home this raises
    `StudioNotRunning`: only launchd starts it there. At any other home this process starts one, unless another
    starter does first. A Service of another protocol is refused as `ProtocolDiffers`. Nothing ends with the caller:
    the Service ends by its own rule, and the Host it starts finishes its jobs.
    """
    paths = home.paths
    start: Start | None = None
    if not home.installed:
        paths.control.mkdir(mode=0o700, parents=True, exist_ok=True)
        start = partial(_start, paths)
    match reach(service_kind(paths), start=start, on_wait=on_busy):
        case Ready(identity=health):
            return ReachedService(paths.service_socket, health)
        case Mismatch(identity=health):
            raise Refused(ProtocolDiffers(service=health["protocol"], client=SERVICE_PROTOCOL))
        case Absent():
            raise StudioNotRunning(paths.state)
        case Failed(log=log):
            assert paths.instance_root is not None
            raise ServiceFailed(paths.instance_root, log)


def _start(paths: AppPaths, lock: int) -> Launched:
    """A Service started at ``paths``, handed ``owner.lock``, which it holds from its start to its end."""
    root = paths.instance_root
    assert root is not None
    paths.logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = paths.logs / "service.log"
    with cache.open_log(log) as output:
        process = subprocess.Popen(
            python_argv(sys.executable, "-m", "feedbax.desktop", "--home", str(root), "serve", "--owner-fd", str(lock)),
            stdin=subprocess.DEVNULL, stdout=output, stderr=output, pass_fds=(lock,), start_new_session=True,
        )
    return Launched(process.poll, log)
