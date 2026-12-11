"""A Train attempt's latest frame: the trajectory of one sampled trial at an update, kept as a file in the attempt's
delivery and replaced by the next. The attempt's `frame` notice says that it changed."""

import json
from pathlib import Path
import sqlite3

from feedbax.host.io import write_json
from feedbax.host.protocol import JsonObject

FILE = "frame.json"
DELIVERIES = "deliveries"
"""The directory, beside the Host database, of each job's deliveries."""


def write(path: Path, completed_updates: int, trajectory: JsonObject) -> None:
    """Replace the frame at `path`. A frame is a view, not a record, so the write is not synced."""
    write_json(path, {"completed_updates": completed_updates, "trajectory": trajectory}, sync=False)


def latest(db: sqlite3.Connection, deliveries: Path, job_id: str) -> JsonObject | None:
    """The latest frame of `job_id`, with the attempt that made it: that of the nearest attempt in its `continues`
    lineage that has one, from that attempt's latest delivery that has one. None when no attempt has one."""
    attempt = db.execute("SELECT id, continues, delivery FROM jobs WHERE id=?", (job_id,)).fetchone()
    while attempt is not None:
        attempt_id, continues, delivery = attempt
        for number in range(delivery, 0, -1):
            try:
                frame = json.loads((deliveries / attempt_id / str(number) / FILE).read_bytes())
            except FileNotFoundError:
                continue
            return {"job_id": attempt_id, **frame}
        attempt = None if continues is None else db.execute(
            "SELECT id, continues, delivery FROM jobs WHERE id=?", (continues,),
        ).fetchone()
    return None
