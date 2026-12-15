"""How long each part of a backend worker's start took, from its spawn to serving."""

from __future__ import annotations

import os
import time

from feedbax.phases import Phases

SPAWNED_VARIABLE = "FEEDBAX_STUDIO_SPAWNED"
"""The wall-clock time, in seconds since the epoch, when the worker's process was spawned."""

_start = Phases(wall=time.time, used=lambda: {"CPU {:.2f} s": time.process_time()})


def spawned_environment() -> dict[str, str]:
    """The environment of a worker spawned now."""
    return os.environ | {SPAWNED_VARIABLE: repr(time.time())}


def mark(part: str) -> None:
    """End ``part`` of this process's start now."""
    _start.mark(part)


def summary() -> str:
    """Each part's wall and CPU seconds, the first from the spawn, and the whole start's."""
    return _start.summary("Started", started=(float(os.environ[SPAWNED_VARIABLE]), {}))
