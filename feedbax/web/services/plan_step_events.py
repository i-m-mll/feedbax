"""The steps compiled and checked in each project, queued for each event connection that subscribes to the project."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from itertools import count
from threading import Lock

from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled

type PlanStepEvent = StudioPlanStepCompiled | StudioPlanStepChecked | StudioPlanCheckFailed


class PlanStepEvents:
    """Each event connection's queue of the steps compiled and checked in the folders it subscribes to."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._queues: dict[int, tuple[frozenset[str], deque[PlanStepEvent], Callable[[], None]]] = {}
        self._numbers = count()

    @contextmanager
    def subscribed(
        self, folders: Iterable[str], wake: Callable[[], None] = lambda: None,
    ) -> Iterator[Callable[[], list[PlanStepEvent]]]:
        """While entered, a function that takes the events queued since it was last called.

        ``wake`` is called, on the publishing thread, after each event is queued.
        """
        queue: deque[PlanStepEvent] = deque()
        with self._lock:
            number = next(self._numbers)
            self._queues[number] = frozenset(folders), queue, wake

        def drain() -> list[PlanStepEvent]:
            with self._lock:
                events = list(queue)
                queue.clear()
            return events

        try:
            yield drain
        finally:
            with self._lock:
                del self._queues[number]

    def publish(self, event: PlanStepEvent) -> None:
        woken: list[Callable[[], None]] = []
        with self._lock:
            for folders, queue, wake in self._queues.values():
                if event.project_id in folders:
                    queue.append(event)
                    woken.append(wake)
        for wake in woken:
            wake()
