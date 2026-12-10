"""The Host's custody of outputs the Store does not keep.

A not-kept output is written by its worker into the delivery's scratch. When the job succeeds, the Host links the
object into ``<host root>/held/`` (a provider with the Store's object layout) and records it here, in the transaction
that ends the job; the delivery's scratch is deleted once the job is terminal. The record is keyed by the producer's
request in its Store, and the file is named by its digest, so the file is removed when no record names it.

A held output is released when nothing needs it (`HeldOutputs.release`). A job reads a held output if it has an edge to
a job of the producer's request, or pins the producer's receipt in its delivery's ``retained``. The output is needed
while such a job is live, or ended without success, has no later success of its request, and was not dismissed.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import sqlite3

from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path

HELD_SCHEMA = """
CREATE TABLE IF NOT EXISTS held_outputs (
    store_id TEXT NOT NULL,
    request TEXT NOT NULL,
    job TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    PRIMARY KEY (store_id, request)
);
CREATE INDEX IF NOT EXISTS held_outputs_by_digest ON held_outputs(sha256);
"""

DISMISSED_PREFIX = "activity/seen/"
"""The Host record that Dismiss writes for a settled job."""

_UNSUCCESSFUL = "('failed','stopped','interrupted','blocked')"
_LIVE = "('queued','assigned','running','stopping')"

# A job reads the held output of `held` when it has an edge to a job of the producer's request, or pins the producer's
# receipt in its delivery.
_READS_HELD = """reader.store_id = held.store_id
    AND (
        EXISTS (
            SELECT 1 FROM edges JOIN jobs producer ON producer.id = edges.parent
            WHERE edges.job = reader.id AND producer.request = held.request
        )
        OR json_type(reader.launch, '$.payload.retained."' || held.request || '"') IS NOT NULL
    )"""

# Such a reader needs it while it is live, or ended without success, its request has no later success, and it was not
# dismissed.
_NEEDED = f"""EXISTS (
    SELECT 1 FROM jobs reader
    WHERE {_READS_HELD}
    AND (
        reader.state IN {_LIVE}
        OR reader.state IN {_UNSUCCESSFUL}
        AND NOT EXISTS (
            SELECT 1 FROM jobs later
            WHERE later.store_id = reader.store_id AND later.request = reader.request AND later.seq > reader.seq
            AND later.state IN ('succeeded', 'reused')
        )
        AND NOT EXISTS (SELECT 1 FROM records WHERE key = '{DISMISSED_PREFIX}' || reader.id)
    )
)"""

_READ_LIVE = f"EXISTS (SELECT 1 FROM jobs reader WHERE {_READS_HELD} AND reader.state IN {_LIVE})"


def held_state(db: sqlite3.Connection, store_id: str) -> dict:
    """What the Host holds, as a plan read and an admission see it: the size of each output it holds for the Store
    `store_id`, by producer request; the bytes of every held object; and of those, the bytes of the objects no live job
    reads, which it holds for runs that ended without success."""
    requests: dict[str, int] = {}
    sizes: dict[str, int] = {}
    live: set[str] = set()
    for held_store, request, digest, size, read_live in db.execute(
        f"SELECT store_id, request, sha256, size, {_READ_LIVE} FROM held_outputs held"
    ):
        if held_store == store_id:
            requests[request] = size
        sizes[digest] = size
        if read_live:
            live.add(digest)
    return {
        "requests": requests, "bytes": sum(sizes.values()),
        "failed_bytes": sum(size for digest, size in sizes.items() if digest not in live),
    }


class HeldOutputs:
    """The held outputs of the Host whose database is `db` and whose held objects are under `root`."""

    def __init__(self, db: sqlite3.Connection, root: Path):
        self.db = db
        self.root = root
        self.db.executescript(HELD_SCHEMA)
        self.changed = True
        """Whether a job ended, a run was dismissed or the Host started since the last `release`."""

    def provider(self) -> ImmutableArtifactBlobProvider:
        return ImmutableArtifactBlobProvider(self.root)

    def _path(self, sha256: str) -> Path:
        return self.root / content_object_relative_path(sha256)

    def install(self, store_id: str, request: str, job: str, source: Path, sha256: str, size: int) -> None:
        """Link the verified object at `source` into held custody and record it for `request`.

        The record is written in the caller's transaction. `source` keeps its link until the job's scratch is deleted,
        so a crash before that transaction commits leaves the bytes where the job's terminal event finds them again.
        """
        target = self._path(sha256)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except FileExistsError:
            if target.stat().st_size != size:
                raise ValueError(f"A held object named {sha256} has a different size.") from None
        else:
            _sync_directory(target.parent)
        self.db.execute(
            """INSERT INTO held_outputs VALUES (?,?,?,?,?)
               ON CONFLICT(store_id, request) DO UPDATE SET job=excluded.job, sha256=excluded.sha256, size=excluded.size""",
            (store_id, request, job, sha256, size),
        )

    def release(self) -> list[tuple[str, str]]:
        """Delete every held output that nothing needs, and return the (Store id, request) of each."""
        with self.db:
            released = [
                (row[0], row[1], row[2]) for row in self.db.execute(
                    f"SELECT store_id, request, sha256 FROM held_outputs held WHERE NOT {_NEEDED}"
                )
            ]
            self.db.executemany(
                "DELETE FROM held_outputs WHERE store_id=? AND request=?",
                [(store_id, request) for store_id, request, _ in released],
            )
        for digest in {digest for *_, digest in released}:
            if self.db.execute("SELECT 1 FROM held_outputs WHERE sha256=?", (digest,)).fetchone() is None:
                self._path(digest).unlink(missing_ok=True)
        self.changed = False
        return [(store_id, request) for store_id, request, _ in released]

    def reconcile(self) -> None:
        """Make the held objects equal to the records: delete each file no record names, and each record whose file
        is gone."""
        recorded = {row[0] for row in self.db.execute("SELECT DISTINCT sha256 FROM held_outputs")}
        present = set()
        for path in self._objects():
            if path.name in recorded:
                present.add(path.name)
            else:
                path.unlink()
        with self.db:
            self.db.executemany(
                "DELETE FROM held_outputs WHERE sha256=?", [(digest,) for digest in recorded - present],
            )
        self.changed = True

    def _objects(self) -> Iterator[Path]:
        objects = self.root / "artifacts" / "sha256"
        if not objects.is_dir():
            return
        for prefix in objects.iterdir():
            yield from prefix.iterdir()

    def held(self) -> dict[tuple[str, str], tuple[str, int]]:
        """Each held output's digest and size, by (Store id, producer request)."""
        return {
            (row[0], row[1]): (row[2], row[3])
            for row in self.db.execute("SELECT store_id, request, sha256, size FROM held_outputs")
        }


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
