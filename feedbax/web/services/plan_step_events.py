"""The steps compiled in each project, queued for each event connection that subscribes to the project."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from itertools import count
from threading import Lock

from feedbax.contracts.jobs import StudioPlanStepCompiled


class PlanStepEvents:
    """Each event connection's queue of the steps compiled in the folders it subscribes to."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._queues: dict[int, tuple[frozenset[str], deque[StudioPlanStepCompiled]]] = {}
        self._numbers = count()

    @contextmanager
    def subscribed(self, folders: Iterable[str]) -> Iterator[Callable[[], list[StudioPlanStepCompiled]]]:
        """While entered, a function that takes the events queued since it was last called."""
        queue: deque[StudioPlanStepCompiled] = deque()
        with self._lock:
            number = next(self._numbers)
            self._queues[number] = frozenset(folders), queue

        def drain() -> list[StudioPlanStepCompiled]:
            with self._lock:
                events = list(queue)
                queue.clear()
            return events

        try:
            yield drain
        finally:
            with self._lock:
                del self._queues[number]

    def publish(self, event: StudioPlanStepCompiled) -> None:
        with self._lock:
            for folders, queue in self._queues.values():
                if event.project_id in folders:
                    queue.append(event)
