"""How long each part of one piece of work took, written as one log line: the parts in order, each with its wall and
CPU seconds, and their counts.

A part ends where it is marked, so the parts add up to the whole. A part whose wall time far exceeds its CPU time
waited: for another thread, a lock, the GIL, I/O or another process. A command's line gives the CPU of its own thread
and of the whole process: process CPU well above the thread's means other threads ran meanwhile, holding the GIL.

The work of a command is recorded wherever it runs in the command's thread: `mark` adds to the recording `logged`
holds for that thread's context, and does nothing outside one.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

_LOG = logging.getLogger("uvicorn.error")


_COMMAND_CPUS: Mapping[str, Callable[[], float]] = {"CPU": time.thread_time, "process CPU": time.process_time}


class Phases:
    """The parts of one piece of work as they end, timed by ``wall`` and each of the named ``cpus``."""

    def __init__(
        self, wall: Callable[[], float] = time.perf_counter,
        cpus: Mapping[str, Callable[[], float]] = _COMMAND_CPUS,
    ) -> None:
        self._clocks = (wall, *cpus.values())
        self._names = tuple(cpus)
        self.started = self._read()
        self._marks: list[tuple[str, tuple[float, ...]]] = []

    def _read(self) -> tuple[float, ...]:
        return tuple(clock() for clock in self._clocks)

    def mark(self, part: str, **counts: int) -> None:
        """End ``part`` now; ``counts`` say how much it covered, as ``rows=3``."""
        detail = ", ".join(f"{count} {name}" for name, count in counts.items())
        self._marks.append((f"{part} ({detail})" if detail else part, self._read()))

    def _span(self, start: tuple[float, ...], end: tuple[float, ...]) -> str:
        used = ", ".join(f"{name} {end[i + 1] - start[i + 1]:.2f} s" for i, name in enumerate(self._names))
        return f"{end[0] - start[0]:.2f} s ({used})"

    def summary(self, head: str, *, started: tuple[float, ...] | None = None) -> str:
        """``head``, the whole's wall and CPU seconds to the last mark, and each part's, the first from ``started``
        (by default, when this began), which reads the wall clock and then each CPU clock."""
        origin = previous = started if started is not None else self.started
        parts = []
        for part, at in self._marks:
            parts.append(f"{part} {self._span(previous, at)}")
            previous = at
        return f"{head} in {self._span(origin, previous)}: " + ", ".join(parts)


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
