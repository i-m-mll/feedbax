"""Filesystem identity for source and environment observations.

A stamp is persisted (in a Host's deferred projections), so it holds no device number: macOS assigns those at boot.
"""

from os import stat_result
from pathlib import Path

type FileStamp = tuple[int, int, int, int]


def file_stamp(info: stat_result) -> FileStamp:
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def occurrence(path: Path) -> FileStamp | None:
    try:
        return file_stamp(path.stat())
    except (FileNotFoundError, NotADirectoryError):
        return None
