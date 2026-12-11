"""The feed contract: how a reader learns which names of a source's state changed.

A source divides its state into names. ``changes(after, wait)`` answers with the names that changed after a
cursor, or with ``ReadAgain`` when it cannot say. A cursor is ``(instance, position)``; the source alone decides
whether a cursor it is given is one it can answer from. This module holds the vocabulary, the in-memory
``Journal`` that answers for a source that makes its own writes, and the ``Follower`` that is a process's one
loop over a source.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import count, islice
from threading import Condition, Event, Lock, Thread
from time import monotonic
from types import MappingProxyType

_log = logging.getLogger(__name__)

_NO_VALUES: Mapping[str, object] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class Cursor:
    """A place in a source's history: ``instance`` identifies one life of the source, ``position`` is ordered within it."""

    instance: str
    position: int


@dataclass(frozen=True, slots=True)
class Changed:
    """Every name whose state changed after the asked cursor and up to ``cursor``, possibly more and never fewer.

    ``values`` carries a name's new value where the source offers one; a reader may ignore it and read the name.
    """

    names: frozenset[str]
    cursor: Cursor
    values: Mapping[str, object] = field(default=_NO_VALUES)


@dataclass(frozen=True, slots=True)
class ReadAgain:
    """The source cannot say what changed since the asked cursor: the reader drops what it derived and reads again."""

    cursor: Cursor


type Answer = Changed | ReadAgain
type ChangesCall = Callable[[Cursor | None, float], Answer]


class Journal:
    """A bounded in-memory log of the names a source changed, which answers ``changes`` for that source.

    Each ``append`` takes the next position. The last ``capacity`` appends are kept; a cursor older than those, one
    of another instance, one ahead of the head, or ``None`` gets ``ReadAgain``.
    """

    def __init__(self, instance: str, capacity: int) -> None:
        self.instance = instance
        self._entries: deque[tuple[frozenset[str], Mapping[str, object]]] = deque(maxlen=capacity)
        self._head = 0
        self._changed = Condition()
        self._subscribers: dict[int, Callable[[], None]] = {}
        self._numbers = count()

    @property
    def cursor(self) -> Cursor:
        with self._changed:
            return Cursor(self.instance, self._head)

    def append(self, names: Iterable[str], values: Mapping[str, object] | None = None) -> Cursor:
        """Record that ``names`` changed, and return the cursor after the change.

        The keys of ``values`` are names of the change too.
        """
        values = dict(values or ())
        entry_names = frozenset(names) | values.keys()
        with self._changed:
            self._head += 1
            self._entries.append((entry_names, MappingProxyType(values)))
            cursor = Cursor(self.instance, self._head)
            woken = list(self._subscribers.values())
            self._changed.notify_all()
        for callback in woken:
            callback()
        return cursor

    @contextmanager
    def subscribed(self, callback: Callable[[], None]) -> Iterator[None]:
        """While entered, ``callback`` is called, on the appending thread, after each append.

        It is how an asyncio reader is woken: the callback hands off with ``loop.call_soon_threadsafe``.
        """
        with self._changed:
            number = next(self._numbers)
            self._subscribers[number] = callback
        try:
            yield
        finally:
            with self._changed:
                del self._subscribers[number]

    def changes(self, after: Cursor | None, wait: float) -> Answer:
        """The names appended after ``after``; at the head, wait up to ``wait`` seconds for one."""
        deadline = monotonic() + wait
        with self._changed:
            while True:
                head = Cursor(self.instance, self._head)
                floor = self._head - len(self._entries)
                if after is None or after.instance != self.instance or not floor <= after.position <= self._head:
                    return ReadAgain(head)
                if after.position < self._head:
                    return self._since(after.position, head)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return Changed(frozenset(), head)
                self._changed.wait(remaining)

    def _since(self, position: int, head: Cursor) -> Changed:
        names: set[str] = set()
        values: dict[str, object] = {}
        for entry_names, entry_values in reversed(list(islice(reversed(self._entries), head.position - position))):
            names |= entry_names
            for name in entry_names:
                values.pop(name, None)
            values.update(entry_values)
        return Changed(frozenset(names), head, MappingProxyType(values))


class Follower:
    """The one loop over a source in a process: it calls ``changes`` and tells its subscribers what it returns.

    A ``Changed`` with no names is not told. After ``ReadAgain`` the loop continues from the cursor that reply
    carries. An error from the source is logged and retried after a delay that doubles from ``retry_delay`` to
    ``retry_limit`` and starts again after an answer. A subscriber that raises is logged and the others are told.
    """

    def __init__(
        self, changes: ChangesCall, after: Cursor | None, *,
        wait: float = 5.0, retry_delay: float = 0.5, retry_limit: float = 30.0, name: str = "feed-follower",
    ) -> None:
        self._changes = changes
        self._after = after
        self._wait = wait
        self._retry_delay = retry_delay
        self._retry_limit = retry_limit
        self._name = name
        self._lock = Lock()
        self._subscribers: dict[int, Callable[[Answer], None]] = {}
        self._numbers = count()
        self._stopped = Event()
        self._thread: Thread | None = None

    @contextmanager
    def subscribed(self, callback: Callable[[Answer], None]) -> Iterator[None]:
        """While entered, ``callback`` is called, on the follower's thread, with each answer that has news."""
        with self._lock:
            number = next(self._numbers)
            self._subscribers[number] = callback
        try:
            yield
        finally:
            with self._lock:
                del self._subscribers[number]

    def start(self) -> None:
        self._thread = Thread(target=self._follow, name=self._name, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop following and return once the loop has made its last call to the source."""
        self._stopped.set()
        if self._thread is not None:
            self._thread.join()

    def __enter__(self) -> Follower:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _follow(self) -> None:
        delay = self._retry_delay
        while not self._stopped.is_set():
            try:
                answer = self._changes(self._after, self._wait)
            except Exception:
                _log.exception("A feed's source failed; asking again in %.2f s", delay)
                self._stopped.wait(delay)
                delay = min(2 * delay, self._retry_limit)
                continue
            delay = self._retry_delay
            self._after = answer.cursor
            if isinstance(answer, Changed) and not answer.names:
                continue
            with self._lock:
                told = list(self._subscribers.values())
            for callback in told:
                try:
                    callback(answer)
                except Exception:
                    _log.exception("A feed's subscriber failed")
