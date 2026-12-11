"""Filesystem identity for source and environment observations.

A stamp is persisted (in a Host's deferred projections), so it holds no device number: macOS assigns those at boot.
"""

from collections.abc import Callable
from hashlib import file_digest
from os import stat_result
from pathlib import Path
from time import time_ns
from typing import Protocol

from feedbax.file_feed import FileStamp, file_stamp

_digests: dict[Path, tuple[FileStamp, str]] = {}


class DigestTable(Protocol):
    """Digests kept for later processes, by path and stamp."""

    def digest(self, path: str, stamp: FileStamp) -> str | None: ...

    def keep_digest(self, path: str, stamp: FileStamp, sha256: str) -> None: ...


def stamped_sha256(
    path: Path, info: stat_result, table: DigestTable | None = None, clock: Callable[[], int] = time_ns,
) -> str:
    """The SHA-256 of the file at ``path``, whose stat is ``info``.

    The process keeps one digest per path, and reads the file again only when its stamp differs from the one that
    digest was taken under: any write to the file, in place or by replacing it, changes the stamp. With a ``table``
    the digest is also kept for later processes. A digest is kept only if the file's modification time is in an
    earlier second than the moment before the file was read: a file written later in that second may leave the same
    stamp on a filesystem with coarse times (git's racy-index rule), and is read again each time until a second has
    passed.
    """
    stamp = file_stamp(info)
    if (kept := _digests.get(path)) is not None and kept[0] == stamp:
        return kept[1]
    if table is not None and (digest := table.digest(str(path), stamp)) is not None:
        _digests[path] = stamp, digest
        return digest
    recording = clock()
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if stamp[2] // 1_000_000_000 < recording // 1_000_000_000:
        _digests[path] = stamp, digest
        if table is not None:
            table.keep_digest(str(path), stamp, digest)
    else:
        _digests.pop(path, None)
    return digest


def occurrence(path: Path) -> FileStamp | None:
    try:
        return file_stamp(path.stat())
    except (FileNotFoundError, NotADirectoryError):
        return None
