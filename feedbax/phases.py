"""How long each part of one piece of work took, written as one log line: the parts in order, each with its wall and
CPU seconds, and their counts.

A part ends where it is marked, so the parts add up to the whole. A part whose wall time far exceeds its CPU time
waited: for another thread, a lock, the GIL, I/O or another process. A command's line gives the CPU of its own thread
and of the whole process: process CPU well above the thread's means other threads ran meanwhile, holding the GIL.

The work of a command is recorded wherever it runs in the command's thread: `mark` adds to the recording `logged`
holds for that thread's context, and does nothing outside one. Within a part, `attributed` sums the thread CPU of
named kinds of work, each excluding the work attributed inside it, and `count` adds to named amounts; both are written
after the part's counts and reset when it ends, so the attributed seconds of a part add up to no more than its CPU.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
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
        self._attributed: dict[str, list[float]] = {}
        self._amounts: Counter[str] = Counter()
        self._nested: list[float] = []

    def _read(self) -> tuple[float, ...]:
        return tuple(clock() for clock in self._clocks)

    def mark(self, part: str, **counts: int) -> None:
        """End ``part`` now; ``counts`` say how much it covered, as ``rows=3``."""
        detail = "; ".join(filter(None, (
            ", ".join(f"{count} {name}" for name, count in counts.items()),
            ", ".join(f"{name} {int(count)} {seconds:.3f} s" for name, (count, seconds) in self._attributed.items()),
            ", ".join(f"{amount} {name}" for name, amount in self._amounts.items()),
        )))
        self._attributed.clear()
        self._amounts.clear()
        self._marks.append((f"{part} ({detail})" if detail else part, self._read()))

    @contextmanager
    def attributed(self, kind: str) -> Iterator[None]:
        """Add the thread CPU of the block, less what blocks inside it attribute, to ``kind`` of the current part."""
        started = time.thread_time()
        self._nested.append(0.0)
        try:
            yield
        finally:
            spent = time.thread_time() - started
            inner = self._nested.pop()
            if self._nested:
                self._nested[-1] += spent
            entry = self._attributed.setdefault(kind, [0, 0.0])
            entry[0] += 1
            entry[1] += spent - inner

    def count(self, name: str, amount: int = 1) -> None:
        self._amounts[name] += amount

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
def attributed(kind: str) -> Iterator[None]:
    """Attribute the block's thread CPU to ``kind`` of the part being recorded in this context, if any."""
    if (phases := _recording.get()) is None:
        yield
        return
    with phases.attributed(kind):
        yield


def count(name: str, amount: int = 1) -> None:
    """Add ``amount`` to ``name`` of the part being recorded in this context, if any."""
    if (phases := _recording.get()) is not None:
        phases.count(name, amount)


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
