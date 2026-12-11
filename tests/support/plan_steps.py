"""The steps a backend publishes for some projects, read from its journal as an event connection reads them."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from threading import Lock

from feedbax.feeds import Appended
from feedbax.web.services.plan_step_events import PlanStepEvent, PlanStepEvents


@contextmanager
def subscribed_steps(
    steps: PlanStepEvents, projects: Iterable[str], wake: Callable[[], None] = lambda: None,
) -> Iterator[Callable[[], list[PlanStepEvent]]]:
    """While entered, a function that takes the steps of ``projects`` published since it was last called.

    ``wake`` is called, on the publishing thread, after each step of ``projects`` is published.
    """
    journal = steps.journal
    names = {f"steps:{project}" for project in projects}
    lock = Lock()
    drained = peeked = journal.cursor

    def since(after) -> tuple[object, list[PlanStepEvent]]:
        answer = journal.appends(after, 0)
        assert isinstance(answer, Appended), "the backend's journal forgot while steps were followed"
        return answer.cursor, [
            value for append in answer.appends for name, value in append.values.items() if name in names
        ]

    def appended() -> None:
        nonlocal peeked
        with lock:
            peeked, published = since(peeked)
        if published:
            wake()

    def drain() -> list[PlanStepEvent]:
        nonlocal drained
        with lock:
            drained, published = since(drained)
        return published

    with journal.subscribed(appended):
        yield drain
