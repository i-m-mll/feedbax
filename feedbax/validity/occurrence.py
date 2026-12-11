"""Filesystem identity for source and environment observations.

A stamp is persisted (in a Host's deferred projections), so it holds no device number: macOS assigns those at boot.
"""

from hashlib import file_digest
from os import stat_result
from pathlib import Path

type FileStamp = tuple[int, int, int, int]


def file_stamp(info: stat_result) -> FileStamp:
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


_digests: dict[Path, tuple[FileStamp, str]] = {}


def stamped_sha256(path: Path, info: stat_result) -> str:
    """The SHA-256 of the file at ``path``, whose stat is ``info``.

    The process keeps one digest per path, and reads the file again only when its stamp differs from the one that
    digest was taken under: any write to the file, in place or by replacing it, changes the stamp.
    """
    stamp = file_stamp(info)
    if (kept := _digests.get(path)) is not None and kept[0] == stamp:
        return kept[1]
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    _digests[path] = stamp, digest
    return digest


def occurrence(path: Path) -> FileStamp | None:
    try:
        return file_stamp(path.stat())
    except (FileNotFoundError, NotADirectoryError):
        return None
