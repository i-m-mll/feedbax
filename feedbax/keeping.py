"""How what a backend derived is kept on disk for a later process: written by one thread once nothing is being
answered, as pickles in which a value known by a name elsewhere is written as that name.

Only the code that wrote a file reads it, so a pickle has no format to keep stable.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import logging
import operator
import pickle
from threading import Condition
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

_LOG = logging.getLogger(__name__)


class _Answers:
    """What the process is answering, and how many calls wait for its writes to finish whatever is being answered."""

    def __init__(self) -> None:
        self.changed = Condition()
        self.underway = 0
        self.finishing = 0


_answers = _Answers()


@contextmanager
def underway() -> Iterator[None]:
    """Something a reader waits for is being made: until it ends, no `Writer` starts its next part."""
    with _answers.changed:
        _answers.underway += 1
    try:
        yield
    finally:
        with _answers.changed:
            _answers.underway -= 1
            _answers.changed.notify_all()


def wait_until_quiet(also: Callable[[], bool]) -> None:
    """Wait until nothing is `underway` and ``also`` holds, which is asked again after each `noted`."""
    with _answers.changed:
        _answers.changed.wait_for(lambda: not _answers.underway and also())


def noted() -> None:
    """Something a `wait_until_quiet` asks about has changed."""
    with _answers.changed:
        _answers.changed.notify_all()


class Writer:
    """One thread that writes what is kept, in the order given, while nothing is `underway`."""

    def __init__(self, name: str) -> None:
        self._thread = ThreadPoolExecutor(1, thread_name_prefix=name)

    def submit(self, write: Callable[[], None]) -> None:
        self._thread.submit(_logged, write)

    def pause(self) -> None:
        """Between the parts of a write, on the writer's thread: wait until nothing is underway or a `flush` waits."""
        with _answers.changed:
            _answers.changed.wait_for(lambda: not _answers.underway or _answers.finishing)

    def wait(self) -> None:
        """Wait for every write submitted so far."""
        self._thread.submit(lambda: None).result()

    def flush(self) -> None:
        """Wait for every write submitted so far, which no longer waits for what is underway."""
        with _answers.changed:
            _answers.finishing += 1
            _answers.changed.notify_all()
        try:
            self.wait()
        finally:
            with _answers.changed:
                _answers.finishing -= 1


def _logged(write: Callable[[], None]) -> None:
    try:
        write()
    except Exception:
        _LOG.error("What was derived could not be kept", exc_info=True)


def mapping_proxy(items: dict) -> MappingProxyType:
    return MappingProxyType(items)


def reduced_type(cls: type) -> Any:
    """How to pickle ``cls`` if it is a generic model of given types, which has no name of its own."""
    if issubclass(cls, BaseModel) and (generic := cls.__pydantic_generic_metadata__)["origin"] is not None:
        arguments = generic["args"]
        return operator.getitem, (generic["origin"], arguments[0] if len(arguments) == 1 else arguments)
    return NotImplemented


class _Pickler(pickle.Pickler):
    def __init__(self, stream: io.BytesIO, name: Callable[[object], object | None]) -> None:
        super().__init__(stream, protocol=5)
        self._name = name

    def persistent_id(self, obj: object) -> object | None:
        return self._name(obj)

    def reducer_override(self, obj: object) -> Any:
        if type(obj) is MappingProxyType:
            return mapping_proxy, (dict(obj),)
        return reduced_type(obj) if isinstance(obj, type) else NotImplemented


class _Unpickler(pickle.Unpickler):
    def __init__(self, stream: io.BufferedIOBase, named: Callable[[Any], object]) -> None:
        super().__init__(stream)
        self._named = named

    def persistent_load(self, pid: object) -> object:
        return self._named(pid)


def dumps(value: object, name: Callable[[object], object | None]) -> bytes:
    """``value`` as a pickle; each object ``name`` gives a name is written as the name."""
    stream = io.BytesIO()
    _Pickler(stream, name).dump(value)
    return stream.getvalue()


def load(stream: io.BufferedIOBase, named: Callable[[Any], object]) -> object:
    """The value `dumps` wrote, with ``named`` giving the object of each name. A damaged pickle can raise anything."""
    return _Unpickler(stream, named).load()
