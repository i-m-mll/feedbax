"""Garbage collection while a project compiles."""

from collections.abc import Iterator
from contextlib import contextmanager
import gc
from threading import Lock

_COMPILES = Lock()
_from_nothing: list[bool] = []
"""For each compile running, whether it starts from nothing."""
_usual = gc.get_threshold()
_YOUNG_THRESHOLD = 50_000
_NEVER = 2**31 - 1
_FROZEN_AT_START = gc.get_freeze_count()
"""The objects Python 3.12 itself freezes as it starts; later versions freeze none."""


@contextmanager
def collecting_for_compile(*, from_nothing: bool) -> Iterator[None]:
    """Collect garbage while a compile runs as suits one that keeps most of what it makes.

    New objects are collected less often. While a compile that starts ``from_nothing`` runs, only new objects are
    collected: a project's first compile grows the heap many times over, and each collection of older objects would
    walk what it has kept and free almost nothing. A compile that reuses an earlier one's work collects older objects
    too, because it replaces results, and what a replaced result held is freed only by such a collection.

    When the last compile from nothing ends, what it kept joins the oldest objects without being walked. Otherwise the
    next collection, which follows at once, would walk it all.

    A process that already collects less often keeps its threshold. Compiles can overlap, and the last to end restores
    the process's thresholds.
    """
    global _usual
    with _COMPILES:
        if not _from_nothing:
            _usual = gc.get_threshold()
        _from_nothing.append(from_nothing)
        _set_thresholds()
    try:
        yield
    finally:
        with _COMPILES:
            _from_nothing.remove(from_nothing)
            if from_nothing and not any(_from_nothing):
                _age_every_object()
            _set_thresholds()


def _age_every_object() -> None:
    """Move every object to the oldest generation, without walking any.

    A process that froze objects of its own, as the test session does, is left as it is: they would be thawed too.
    """
    if gc.get_freeze_count() <= _FROZEN_AT_START:
        gc.freeze()
        gc.unfreeze()


def _set_thresholds() -> None:
    young, *older = _usual
    if _from_nothing:
        young = max(young, _YOUNG_THRESHOLD)
    if any(_from_nothing):
        older = [_NEVER, _NEVER]
    gc.set_threshold(young, *older)
