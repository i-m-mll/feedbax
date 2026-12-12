"""Count the opens of a Store's objects."""

import builtins
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
import io
import os
from pathlib import Path


@contextmanager
def opened(store: Path, monkeypatch) -> Iterator[Counter[str]]:
    """Count the opens of each of the Store's objects while the block runs, by the object's digest.

    An open counts by the file it opened, whatever name or reader it was opened through.
    """
    objects = {}
    for path in (store / "artifacts" / "sha256").glob("*/*"):
        state = path.stat()
        objects[state.st_dev, state.st_ino] = path.name
    assert objects
    opened: Counter[str] = Counter()

    def record(descriptor: int) -> None:
        state = os.fstat(descriptor)
        if (digest := objects.get((state.st_dev, state.st_ino))) is not None:
            opened[digest] += 1

    def counting(original: Callable, descriptor: Callable[..., int]):
        @wraps(original)
        def counted(*args, **kwargs):
            result = original(*args, **kwargs)
            record(descriptor(result))
            return result
        return counted

    with monkeypatch.context() as patch:
        stream = counting(io.open, lambda file: file.fileno())
        patch.setattr(os, "open", counting(os.open, lambda file: file))
        patch.setattr(io, "open", stream)
        patch.setattr(builtins, "open", stream)
        yield opened
