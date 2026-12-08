"""What the running job has done, and about how long it has left.

A job reports through the reporter of its delivery (`current`), which appends `phase` and `progress` events to the
delivery's event log. Code that runs where there is no delivery (a notebook, the CLI, a test) reports to nobody.

Work is counted by nested counts: `counting(total)` opens one and `advance(n)` moves the innermost. A count opened
inside another divides the outer count's next `span` units (one by default), so the fraction done is of the whole,
however deep the counts.
A `progress` event carries that fraction, the outermost shown count, and the time left. Events are at most one per
`INTERVAL` seconds, and always the first, when the outermost count opens, and the last, when it closes.

Time left is the fraction not done over the recent rate of the fraction, smoothed exponentially with the newest
interval weighted `SMOOTHING` (as tqdm does). Only time in the `running` phase counts toward the rate.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import time
from typing import Any, TypeVar

from feedbax.host.delivery import Delivery, current_delivery
from feedbax.host.io import append

INTERVAL = 0.4
SMOOTHING = 0.3
RUNNING = "running"

Emit = Callable[[str, Mapping[str, Any]], None]
T = TypeVar("T")


@dataclass
class _Count:
    total: int
    completed: int
    span: int
    shown: bool
    detail: Callable[[], Mapping[str, Any]] | None


class Count:
    """An open count, moved by `advance`."""

    def __init__(self, reporter: Reporter, count: _Count) -> None:
        self._reporter = reporter
        self._count = count

    def advance(self, n: int = 1) -> None:
        self._reporter._advance(self._count, n)

    def advance_to(self, completed: int) -> None:
        """Move the count to `completed` units, if that is more than it has."""
        if completed > self._count.completed:
            self.advance(completed - self._count.completed)


class Reporter:
    """The phases and counts of one job, reported to `emit`, or to nobody when it is None."""

    def __init__(
        self, emit: Emit | None, *, clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._emit = emit
        self._clock = clock
        self._wall = wall
        self._started = clock()
        self._phase: str | None = None
        self._entered = 0.0
        self._run_before = 0.0
        self._counts: list[_Count] = []
        self._reported_at: float | None = None
        self._changed = False
        self._sample: tuple[float, float] | None = None
        self._ema_df = 0.0
        self._ema_dt = 0.0

    @property
    def phase_name(self) -> str | None:
        return self._phase

    def phase(self, name: str) -> None:
        """Enter a phase. Time outside `running` does not count toward the rate."""
        now = self._clock()
        if self._phase == RUNNING:
            self._run_before += now - self._entered
        self._phase = name
        if name == RUNNING:
            self._entered = now
        self._send("phase", {
            "phase": name, "elapsed_seconds": now - self._started, "at_ms": int(self._wall() * 1000),
        })

    @contextmanager
    def counting(
        self, total: int, *, completed: int = 0, span: int = 1, shown: bool = True,
        detail: Callable[[], Mapping[str, Any]] | None = None,
    ) -> Iterator[Count]:
        """Open a count of `total` units, `completed` of them already done, within the next `span` units of any open
        count. The caller advances that count by `span` when this one is done.

        A count that is not `shown` moves the fraction and is not the count an event names. `detail` gives fields
        that ride on each event while the count is open.
        """
        count = _Count(total, completed, span, shown, detail)
        self._counts.append(count)
        outermost = len(self._counts) == 1
        if outermost:
            self._report(force=True)
        try:
            yield Count(self, count)
        except BaseException:
            self._counts.remove(count)
            raise
        if outermost and self._changed:
            self._report(force=True)
        self._counts.remove(count)

    def advance(self, n: int = 1) -> None:
        """Move the innermost open count by `n` units."""
        if self._counts:
            self._advance(self._counts[-1], n)

    def _advance(self, count: _Count, n: int) -> None:
        count.completed += n
        self._changed = True
        self._report(force=False)

    def fraction(self) -> float:
        done, unit = 0.0, 1.0
        for count in self._counts:
            if count.total <= 0:
                break
            width = unit * count.span if count is not self._counts[0] else 1.0
            done += width * min(count.completed, count.total) / count.total
            unit = width / count.total
        return min(done, 1.0)

    def _running_seconds(self) -> float:
        return self._run_before + (self._clock() - self._entered if self._phase == RUNNING else 0.0)

    def _report(self, *, force: bool) -> None:
        now = self._clock()
        if not force and self._reported_at is not None and now - self._reported_at < INTERVAL:
            return
        self._reported_at = now
        self._changed = False
        fraction = self.fraction()
        remaining = self._remaining(self._running_seconds(), fraction)
        shown = next((count for count in self._counts if count.shown), None)
        data: dict[str, Any] = {
            "fraction": fraction,
            "completed": shown.completed if shown is not None else 0,
            "total": shown.total if shown is not None else 0,
        }
        if remaining is not None:
            data["remaining_seconds"] = remaining
        for count in self._counts:
            if count.detail is not None:
                data.update(count.detail())
        self._send("progress", data)

    def _remaining(self, running: float, fraction: float) -> float | None:
        if self._sample is not None:
            then, before = self._sample
            dt, df = running - then, fraction - before
            if dt > 0:
                self._ema_dt = SMOOTHING * dt + (1 - SMOOTHING) * self._ema_dt
                self._ema_df = SMOOTHING * df + (1 - SMOOTHING) * self._ema_df
        self._sample = running, fraction
        if fraction >= 1 or self._ema_df <= 0 or self._ema_dt <= 0:
            return None
        return (1 - fraction) * self._ema_dt / self._ema_df

    def _send(self, kind: str, data: Mapping[str, Any]) -> None:
        if self._emit is not None:
            self._emit(kind, data)


@lru_cache(maxsize=8)
def _delivery_reporter(delivery: Delivery) -> Reporter:
    return Reporter(lambda kind, data: append(delivery.event_log, kind, dict(data)))


_NOBODY = Reporter(None)


def current() -> Reporter:
    """The reporter of this context's delivery, or one that reports to nobody when there is none."""
    try:
        delivery = current_delivery()
    except KeyError:
        return _NOBODY
    return _delivery_reporter(delivery)


def phase(name: str) -> None:
    current().phase(name)


def counting(
    total: int, *, completed: int = 0, span: int = 1, shown: bool = True,
    detail: Callable[[], Mapping[str, Any]] | None = None,
):
    """`Reporter.counting` on the current delivery's reporter."""
    return current().counting(total, completed=completed, span=span, shown=shown, detail=detail)


def advance(n: int = 1) -> None:
    current().advance(n)


_stepped: list[Count] = []


@contextmanager
def stepping(total: int, *, span: int = 1) -> Iterator[None]:
    """Count, without showing it, the `total` iterations that a running compiled loop reports through
    `feedbax.progress.step`, within the next `span` units of any open count.

    The loop reports from the runtime's own thread, so the count is held here rather than found by context.
    """
    with counting(total, span=span, shown=False) as count:
        _stepped.append(count)
        try:
            yield
        finally:
            _stepped.remove(count)


def stepped(done: Any) -> None:
    """The host side of `feedbax.progress.step`: `done` iterations of the innermost stepping count are done."""
    if _stepped:
        _stepped[-1].advance_to(int(done))


def track(items: Iterable[T], total: int | None = None) -> Iterator[T]:
    """Yield each item, counting one unit when the work on it is done; `total` defaults to the items' length."""
    if total is None:
        total = len(items) if hasattr(items, "__len__") else 0  # type: ignore[arg-type]
    with counting(total) as count:
        for item in items:
            yield item
            count.advance()
