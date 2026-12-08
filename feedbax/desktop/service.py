"""Reach the Studio Service of a home, starting it for the caller when the home is not the installed one."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from feedbax.desktop.control import call_control
from feedbax.desktop.release import AppPaths, addressed_home
from feedbax.host.io import OWNER_ENV
from feedbax.host.python import python_argv

_STOP_SECONDS = 30


class StudioNotRunning(ValueError):
    def __init__(self, home: Path) -> None:
        self.home = home
        super().__init__(f"Studio is not running at {home}")


class ServiceFailed(RuntimeError):
    def __init__(self, home: Path, log: Path) -> None:
        super().__init__(f"The Studio Service at {home} exited before it was ready; see {log}")


def _answers(control: Path) -> bool:
    try:
        call_control(control, "health", timeout=5)
    except (OSError, TimeoutError):
        return False
    return True


def _home(paths: AppPaths) -> Path:
    return paths.state.parent


@contextmanager
def service_at(home: Path | None) -> Iterator[Path]:
    """The control socket of the Service at ``home``, the installed home when None.

    A Service that answers is used and left running. At a home other than the installed one, a Service is otherwise
    started with this interpreter, owned by this process, and ended when the context exits. At the installed home
    only launchd starts the Service, so a silent one raises `StudioNotRunning`.
    """
    installed = addressed_home(None)
    paths = addressed_home(home)
    control = paths.control / "service.sock"
    if _answers(control):
        yield control
        return
    if paths.state.resolve() == installed.state.resolve():
        raise StudioNotRunning(installed.state)
    root = _home(paths)
    paths.logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = paths.logs / "service.log"
    ready, signalled = os.pipe()
    try:
        with log.open("ab") as output:
            process = subprocess.Popen(
                python_argv(
                    sys.executable, "-m", "feedbax.desktop", "--home", str(root), "serve", "--ready-fd", str(signalled),
                ),
                env=os.environ | {OWNER_ENV: str(os.getpid())}, stdin=subprocess.DEVNULL, stdout=output,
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
