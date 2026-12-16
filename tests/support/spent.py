"""What a piece of work costs its processes."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from time import perf_counter

from feedbax.process_usage import ProcessUsage, process_usage


@dataclass(frozen=True)
class Spent:
    instructions: float
    """Billions retired by the work's processes, which another program's load does not change."""
    idle: float
    """Seconds in which none of them ran or waited for a core: a sleep, a poll's interval, a lock, a disk. Where two of
    them run at once it reads low, below zero at times, and beside a heavy load it varies by some 0.4 s."""
    wall: float
    """Seconds, which grow with the machine's load."""

    def __str__(self) -> str:
        return f"{self.instructions:.2f} G instructions, {self.idle:.3f} s idle, {self.wall:.2f} s wall"


class Spending:
    """The cost of the work that this process, or process ``pid`` and those it starts, do from now until `stop`."""

    def __init__(self, pid: int | None = None) -> None:
        self._pid = pid
        self._usage, self._start = process_usage(pid), perf_counter()

    def stop(self, started: Callable[[], Iterable[int]] = tuple) -> Spent:
        """The cost until now, with the whole of that of the processes ``started`` since, which it finds afterwards."""
        wall, now = perf_counter() - self._start, process_usage(self._pid)
        others = [process_usage(pid) for pid in started()]

        def total(count: Callable[[ProcessUsage], float]) -> float:
            return count(now) - count(self._usage) + sum(map(count, others))

        return Spent(
            total(lambda usage: usage.instructions) / 1e9, wall - total(lambda usage: usage.ran_or_waited_for_core), wall,
        )
