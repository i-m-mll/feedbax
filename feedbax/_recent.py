"""The most recently used results of pure work, shared by every caller in the process."""

from collections import OrderedDict
from hashlib import blake2b
from threading import Lock
from weakref import WeakSet

from pydantic import BaseModel
import pydantic_core


def content_key(*values: object) -> bytes:
    """A digest of plain data and Pydantic documents by content, for keys of `Recent`.

    Members keep their order and their types: `1`, `1.0` and `true` differ.
    """
    digest = blake2b(digest_size=16)
    for value in values:
        digest.update(
            value.model_dump_json(round_trip=True).encode() if isinstance(value, BaseModel) else pydantic_core.to_json(value)
        )
        digest.update(b"\0")
    return digest.digest()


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
