"""A Train attempt's latest frame: the trajectory of one sampled trial at an update, kept as one file per job in the
Host's frames folder and replaced by the next. The attempt's `frame` notice says that it changed. The folder is a
`feedbax.host.cache.FRAMES` cache: a frame can be drawn again, and the least recently read go first."""

import json
from pathlib import Path
import sqlite3

from feedbax.host import cache
from feedbax.host.io import encode
from feedbax.host.protocol import JsonObject

DIRECTORY = "frames"
"""The folder, beside the Host database, of each job's latest frame."""


def path(directory: Path, job_id: str) -> Path:
    return directory / f"{job_id}.json"


def write(file: Path, completed_updates: int, trajectory: JsonObject) -> None:
    """Replace the frame at `file`. A frame is a view, not a record, so the write is not synced."""
    frame = encode({"completed_updates": completed_updates, "trajectory": trajectory})
    cache.Cache(file.parent, cache.FRAMES).write(file, frame)


def latest(db: sqlite3.Connection, directory: Path, job_id: str) -> JsonObject | None:
    """The latest frame of `job_id`, with the attempt that made it: that of the nearest attempt in its `continues`
    lineage that has one. None when no attempt has one."""
    attempt = job_id
    while attempt is not None:
        file = path(directory, attempt)
        try:
            frame = {"job_id": attempt, **json.loads(file.read_bytes())}
        except FileNotFoundError:
            row = db.execute("SELECT continues FROM jobs WHERE id=?", (attempt,)).fetchone()
            attempt = None if row is None else row[0]
        else:
            cache.touch(file)
            return frame
    return None
