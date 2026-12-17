"""End the Service of a test's home, which outlives the commands that started it."""

from __future__ import annotations

import os
import signal
from contextlib import suppress

import psutil

from feedbax.desktop.control import call_operation
from feedbax.desktop.release import AppPaths
from tests.support.hang import HANG_SECONDS


def end_service(paths: AppPaths) -> None:
    """End the Service of the home at ``paths``, if one answers, and return once it has exited, which it does after
    ending its rules process and backends. Its Host is left running, for the caller to end."""
    try:
        pid = call_operation(paths.service_socket, "health", timeout=HANG_SECONDS)["pid"]
    except (FileNotFoundError, ConnectionRefusedError):
        return
    with suppress(psutil.NoSuchProcess):
        service = psutil.Process(pid)
        os.kill(pid, signal.SIGTERM)
        service.wait(HANG_SECONDS)
