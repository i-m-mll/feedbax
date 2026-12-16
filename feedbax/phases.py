"""How long each part of one piece of work took, written as one log line: the parts in order, each with its wall
seconds and what it used, and their counts.

A part ends where it is marked, so the parts add up to the whole. A part whose wall time far exceeds its CPU time
waited: for another thread, a lock, the GIL, I/O or another process. A command's line gives the CPU of its own thread
and of the whole process: process CPU well above the thread's means other threads ran meanwhile, holding the GIL. It also
gives what the process waited for, summed over its threads: a core, where the system says (macOS), with the bytes it
read from disk, and the Store's lock.

The work of a command is recorded wherever it runs in the command's thread: `mark` adds to the recording `logged`
holds for that thread's context, and does nothing outside one. Within a part, `attributed` sums the thread CPU of
named kinds of work, each excluding the work attributed inside it, and `count` adds to named amounts; both are written
after the part's counts and reset when it ends, so the attributed seconds of a part add up to no more than its CPU.
"""

from __future__ import annotations

import logging
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

from feedbax.process_usage import process_usage

_LOG = logging.getLogger("uvicorn.error")


class _StoreWaits:
    """The seconds this process's threads have waited for a Store's lock, each added when its wait ends."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.seconds = 0.0

    @contextmanager
    def waiting(self) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            waited = time.perf_counter() - started
            with self._lock:
                self.seconds += waited


_store_waits = _StoreWaits()
waiting_for_store = _store_waits.waiting
"""Wraps taking a Store's lock: the block is time the process waited for it."""


def _command_used() -> dict[str, float]:
    used = {"CPU {:.2f} s": time.thread_time(), "process CPU {:.2f} s": time.process_time()}
    if sys.platform == "darwin":
        usage = process_usage()
        used["waited for a core {:.2f} s"] = usage.waited_for_core
        used["read from disk {:.1f} MB"] = usage.diskio_bytesread / 1e6
    return used | {"waited for the Store {:.2f} s": _store_waits.seconds}


type _Reading = tuple[float, Mapping[str, float]]


class Phases:
    """The parts of one piece of work as they end, timed by ``wall``. ``used`` reads what has been used so far, each
    amount under the format that shows it."""

    def __init__(
        self, wall: Callable[[], float] = time.perf_counter,
        used: Callable[[], Mapping[str, float]] = _command_used,
    ) -> None:
        self._wall = wall
        self._used = used
        self.started = self._read()
        self._marks: list[tuple[str, _Reading]] = []
        self._attributed: dict[str, list[float]] = {}
        self._amounts: Counter[str] = Counter()
        self._nested: list[float] = []

    def _read(self) -> _Reading:
        return self._wall(), self._used()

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

    @staticmethod
    def _span(start: _Reading, end: _Reading) -> str:
        """The wall seconds and use between two readings. macOS updates its counts of one thread at slightly different
        times, so a wait read as a difference of two can come out a little below zero, which is none."""
        used = ", ".join(shown.format(max(0.0, amount - start[1].get(shown, 0.0))) for shown, amount in end[1].items())
        return f"{end[0] - start[0]:.2f} s ({used})"

    def summary(self, head: str, *, started: _Reading | None = None) -> str:
        """``head``, the whole's wall seconds and use to the last mark, and each part's, the first from ``started``
        (by default, when this began): the wall clock's reading and the amounts already used, zero where not given."""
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
