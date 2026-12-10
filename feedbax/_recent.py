"""The most recently used results of pure work, shared by every caller in the process."""

from collections import OrderedDict
from threading import Lock
from weakref import WeakSet


class Recent[K, V]:
    """Results by a key that holds everything each depends on, the most recently used ``size`` of them.

    Callers that miss the same key together each compute it.
    """

    def __init__(self, size: int) -> None:
        self._values: OrderedDict[K, V] = OrderedDict()
        self._size = size
        self._lock = Lock()
        _EVERY.add(self)

    def get(self, key: K) -> V | None:
        with self._lock:
            value = self._values.get(key)
            if value is not None:
                self._values.move_to_end(key)
            return value

    def put(self, key: K, value: V) -> None:
        with self._lock:
            self._values[key] = value
            self._values.move_to_end(key)
            while len(self._values) > self._size:
                self._values.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()


_EVERY: WeakSet[Recent] = WeakSet()


def forget_every_recent() -> None:
    """Clear every `Recent` in the process, as a new process starts."""
    for recent in tuple(_EVERY):
        recent.clear()
