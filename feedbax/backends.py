"""Supervise backends that serve on listeners held by their owner."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from threading import Lock

_LOG = logging.getLogger("uvicorn.error")


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def end_group(process: subprocess.Popen) -> None:
    """Stop the group leader, and end any children still holding its listeners."""
    stop_process(process)
    with suppress(ProcessLookupError):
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

    def wait(self) -> int | None:
        """Return the backend's own exit code, or None after an owner-requested close."""
        while True:
            process = self._process
            code = process.wait()
            with self._lock:
                if self._closed:
                    return None
                end_group(process)
                if code >= 0:
                    return code
                _LOG.warning("Studio backend %s killed by %s, restarting.", self._name, signal.Signals(-code).name)
                self._process = self._spawn()
