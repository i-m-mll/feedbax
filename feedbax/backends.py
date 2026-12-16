"""Supervise backends that serve on listeners held by their owner."""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from threading import Lock, Thread
from typing import Protocol

from feedbax.host.python import same_python_argv

_LOG = logging.getLogger("uvicorn.error")


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def rules_process(origins: Iterable[str]) -> Iterator[str]:
    """Queue requests on an inherited listener while the rules application starts in its own process."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        fd = listener.fileno()
        process = subprocess.Popen(
            same_python_argv(
                "-m", "feedbax.web.rules", "--fd", str(fd), "--owner", str(os.getpid()),
                *(argument for each in sorted(origins) for argument in ("--origin", each)),
            ),
            pass_fds=(fd,),
        )
    try:
        yield origin
    finally:
        stop_process(process)


def end_group(process: subprocess.Popen) -> None:
    """Stop the group leader, and end any children still holding its listeners."""
    stop_process(process)
    # macOS refuses to signal a group that holds only exited processes not yet reaped; those hold no listener.
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
        deadline = time.monotonic() + 5
        while True:
            os.killpg(process.pid, 0)
            if time.monotonic() >= deadline:
                raise TimeoutError(f"The processes of Studio backend {process.pid} did not exit")
            time.sleep(0.05)


class BackendProcess:
    """Keep the same spawn record and listeners across signal deaths."""

    def __init__(self, spawn: Callable[[], subprocess.Popen], name: str) -> None:
        self._spawn = spawn
        self._name = name
        self._lock = Lock()
        self._closed = False
        self._process = spawn()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            end_group(self._process)

    def restart(self) -> None:
        """End the running process and start another on the same listeners."""
        with self._lock:
            if self._closed:
                return
            end_group(self._process)
            self._process = self._spawn()

    def wait(self) -> int | None:
        """Return the backend's own exit code, or None after an owner-requested close."""
        while True:
            process = self._process
            code = process.wait()
            with self._lock:
                if self._closed:
                    return None
                if process is not self._process:
                    continue
                end_group(process)
                if code >= 0:
                    return code
                _LOG.warning("Studio backend %s killed by %s, restarting.", self._name, signal.Signals(-code).name)
                self._process = self._spawn()


class _ManagedBackend(Protocol):
    def close(self) -> None: ...


class BackendSupervisor[Backend: _ManagedBackend]:
    """Keep a backend per environment until it exits or its owner closes; the next ``serve`` after an exit starts
    another."""

    def __init__(self, exited: Callable[[int | Exception], None] | None = None) -> None:
        self._exited = exited
        self._lock = Lock()
        self._gates: dict[Path | None, Lock] = {}
        self._active: dict[Path | None, Backend] = {}
        self._closed = False

    def gate(self, root: Path | None) -> Lock:
        with self._lock:
            return self._gates.setdefault(root, Lock())

    def serve(self, root: Path | None, start: Callable[[], Backend]) -> Backend | None:
        with self._lock:
            if self._closed:
                return None
            if root not in self._active:
                self._active[root] = start()
            return self._active[root]

    def discard(self, root: Path | None, backend: Backend) -> bool:
        """Stop keeping ``backend`` for ``root``, so that the next ``serve`` starts another; False when it is not the
        one kept."""
        with self._lock:
            if self._active.get(root) is not backend:
                return False
            del self._active[root]
            return True

    def kept(self, root: Path | None) -> Backend | None:
        """The backend kept for ``root``, if one is."""
        with self._lock:
            return self._active.get(root)

    def active(self) -> tuple[Backend, ...]:
        with self._lock:
            return tuple(self._active.values())

    def watch(
        self, root: Path | None, process: BackendProcess, name: str, *,
        before_exit: Callable[[int | Exception], None] | None = None,
    ) -> None:
        """When ``process``, the backend ``serve`` keeps for ``root``, exits on its own, stop keeping it, give
        ``before_exit`` its exit status, or the error waiting for it raised, then tell the owner's ``exited``."""
        def run() -> None:
            result: int | Exception | None
            try:
                result = process.wait()
            except Exception as error:
                result = error
            if result is None:
                return
            with self._lock:
                if not self._closed:
                    del self._active[root]
            _LOG.warning("Studio backend %s exited: %r.", name, result)
            try:
                if before_exit is not None:
                    before_exit(result)
            except Exception:
                _LOG.exception("Studio backend %s did not close after it exited.", name)
            if self._exited is not None:
                self._exited(result)

        Thread(target=run, name=name, daemon=True).start()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            active = tuple(self._active.values())
            self._active.clear()
        with ExitStack() as scope:
            for backend in active:
                scope.callback(backend.close)
