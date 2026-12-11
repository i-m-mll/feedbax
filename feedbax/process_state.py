"""How a process that nothing owns knows it is unused.

A process that nothing owns ends when nothing has used it for the idle period, and the next request starts another.
Use is anything that holds the process, while which the clock does not run, and any request not marked background.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

IDLE_SECONDS = 600.0
"""The idle period of every kind of process: long enough to keep a process warm for work resumed minutes after the
last, short enough that an unused one does not hold memory for hours."""


class Use:
    """The holders of a process and the time of its last use, read and changed from one thread."""

    def __init__(self, period: float = IDLE_SECONDS, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.period = period
        self._clock = clock
        self._holders = 0
        self._last = clock()

    @contextmanager
    def held(self) -> Iterator[None]:
        """Hold the process for the block; its end is a use."""
        self._holders += 1
        try:
            yield
        finally:
            self._holders -= 1
            self._last = self._clock()

    def used(self) -> None:
        self._last = self._clock()

    def idle_in(self) -> float:
        """Seconds until the process could be idle: the whole period while something holds it, zero once it is."""
        if self._holders:
            return self.period
        return max(0.0, self._last + self.period - self._clock())
