"""Owner-only JSON records."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile


def write_private_json(path: Path, value: object) -> None:
    fd, filename = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def read_private_json(path: Path, *, max_bytes: int = 8192) -> dict:
    value = read_private_json_value(path, max_bytes=max_bytes)
    if not isinstance(value, dict):
        raise ValueError(f"invalid desktop service record: {path}")
    return value


def read_private_json_value(path: Path, *, max_bytes: int) -> object:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_size > max_bytes
        ):
            raise PermissionError(f"invalid private desktop service record: {path}")
        return json.load(stream)
