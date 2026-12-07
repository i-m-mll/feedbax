"""The real location of a file name, resolved once per process."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path


def real_path(path: str | os.PathLike[str]) -> Path:
    """`Path(path).resolve()`, remembered by the absolute name.

    Only the name's identity is remembered: a file's content, and whatever a caller reads through the name, is
    never cached here.
    """
    return _real(os.path.abspath(path))


@lru_cache(maxsize=16384)
def _real(name: str) -> Path:
    return Path(name).resolve()


def within(path: Path, root: Path) -> bool:
    """`path.is_relative_to(root)` for absolute, normalized paths, without building `path`'s parents."""
    named, prefix = str(path), str(root)
    return named == prefix or named.startswith(prefix if prefix.endswith(os.sep) else prefix + os.sep)
