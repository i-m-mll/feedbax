"""How long each part of one piece of work took, written as one log line: the parts in order, each with its wall and
CPU seconds, and their counts.

A part ends where it is marked, so the parts add up to the whole. A part whose wall time far exceeds its CPU time
waited: for another thread, a lock, the GIL, I/O or another process.

The work of a command is recorded wherever it runs in the command's thread: `mark` adds to the recording `logged`
holds for that thread's context, and does nothing outside one.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_LOG = logging.getLogger("uvicorn.error")


class Phases:
    """The parts of one piece of work as they end, timed by ``wall`` and ``cpu``."""

    def __init__(
        self, wall: Callable[[], float] = time.perf_counter, cpu: Callable[[], float] = time.thread_time,
    ) -> None:
        self._wall = wall
        self._cpu = cpu
        self.started = (wall(), cpu())
        self._marks: list[tuple[str, float, float]] = []

    def mark(self, part: str, **counts: int) -> None:
        """End ``part`` now; ``counts`` say how much it covered, as ``rows=3``."""
        detail = ", ".join(f"{count} {name}" for name, count in counts.items())
        self._marks.append((f"{part} ({detail})" if detail else part, self._wall(), self._cpu()))

    def summary(self, head: str, *, started: tuple[float, float] | None = None) -> str:
        """``head``, the whole's wall and CPU seconds to the last mark, and each part's, the first from ``started``
        (by default, when this began)."""
        wall, cpu = origin = started if started is not None else self.started
        parts = []
        for part, at, used in self._marks:
            parts.append(f"{part} {at - wall:.2f} s (CPU {used - cpu:.2f} s)")
            wall, cpu = at, used
        return f"{head} in {wall - origin[0]:.2f} s (CPU {cpu - origin[1]:.2f} s): " + ", ".join(parts)


_recording: ContextVar[Phases | None] = ContextVar("phases", default=None)


def mark(part: str, **counts: int) -> None:
    """End ``part`` of the work being recorded in this context, if any."""
    if (phases := _recording.get()) is not None:
        phases.mark(part, **counts)


@contextmanager
def logged(head: str, *, last: str) -> Iterator[None]:
    """Record the parts of the work in this block, mark ``last`` when it ends, and log one line of them."""
    phases = Phases()
    token = _recording.set(phases)
    outcome = ""
    try:
        yield
    except BaseException:
        outcome = " (failed)"
        raise
    finally:
        _recording.reset(token)
        phases.mark(last)
        _LOG.info("%s", phases.summary(head + outcome))
