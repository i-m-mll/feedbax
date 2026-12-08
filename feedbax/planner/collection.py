"""Garbage collection while a project compiles."""

from collections.abc import Iterator
from contextlib import contextmanager
import gc
from threading import Lock

_COMPILES = Lock()
_compiles = 0
_usual_threshold = 0
_COMPILE_THRESHOLD = 50_000


@contextmanager
def collect_less_often() -> Iterator[None]:
    """Collect garbage less often while a compile runs, because the compile keeps most of what it makes.

    A process that already collects less often keeps its threshold. Compiles can overlap, and the last to end restores
    the process's threshold.
    """
    global _compiles, _usual_threshold
    with _COMPILES:
        if not _compiles:
            _usual_threshold = gc.get_threshold()[0]
            gc.set_threshold(max(_usual_threshold, _COMPILE_THRESHOLD), *gc.get_threshold()[1:])
        _compiles += 1
    try:
        yield
    finally:
        with _COMPILES:
            _compiles -= 1
            if not _compiles:
                gc.set_threshold(_usual_threshold)

