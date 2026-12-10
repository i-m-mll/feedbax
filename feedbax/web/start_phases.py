"""How long each part of a backend worker's start took, from its spawn to serving."""

from __future__ import annotations

import os
import time

SPAWNED_VARIABLE = "FEEDBAX_STUDIO_SPAWNED"
"""The wall-clock time, in seconds since the epoch, when the worker's process was spawned."""

_marks: list[tuple[str, float, float]] = []


def spawned_environment() -> dict[str, str]:
    """The environment of a worker spawned now."""
    return os.environ | {SPAWNED_VARIABLE: repr(time.time())}


def mark(part: str) -> None:
    """End ``part`` of this process's start now."""
    _marks.append((part, time.time(), time.process_time()))


def summary() -> str:
    """Each part's wall and CPU seconds, the first from the spawn, and the whole start's."""
    spawned = float(os.environ[SPAWNED_VARIABLE])
    wall, cpu = spawned, 0.0
    parts = []
    for part, at, used in _marks:
        parts.append(f"{part} {at - wall:.2f} s (CPU {used - cpu:.2f} s)")
        wall, cpu = at, used
    return f"Started in {wall - spawned:.2f} s (CPU {cpu:.2f} s): " + ", ".join(parts)
