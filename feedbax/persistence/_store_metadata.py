"""Atomic writes for mutable metadata under the project store lock."""

import stat
from collections.abc import Callable
from pathlib import Path

from feedbax._atomic import sync_directory, write_bytes_atomic


def ensure_store_directory(
    root: Path, path: Path, *, error_factory: Callable[[str], Exception]
) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise error_factory("store metadata path escapes the canonical content store") from exc
    current = root
    for part in relative.parts:
        current = current / part
        try:
            current.mkdir()
        except FileExistsError:
            pass
        mode = current.lstat().st_mode
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise error_factory(f"store metadata path contains an unsafe component: {current}")
        # An earlier attempt may have created the directory but failed to sync its parent.
        sync_directory(current.parent)


def write_store_metadata(
    root: Path,
    path: Path,
    data: bytes,
    *,
    error_factory: Callable[[str], Exception],
) -> None:
    ensure_store_directory(root, path.parent, error_factory=error_factory)
    write_bytes_atomic(path, data)
