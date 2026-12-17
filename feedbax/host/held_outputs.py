"""The Host's custody of outputs the Store does not keep.

A not-kept output is written by its worker into the delivery's scratch. When the job succeeds, the Host links the
object into ``<host root>/held/`` (a provider with the Store's object layout) and records it here, in the transaction
that ends the job; the delivery's scratch is deleted once the job is terminal. The record is keyed by the producer's
request in its Store and the output's role and name, and the file is named by its digest, so the file is removed when no
record names it.

A held output is released when nothing needs it (`HeldOutputs.release`). It is needed while a job that may still run
reads its request (`feedbax.host.bindings`), or while a viewer holds the request. A viewer hold lasts `HOLD_SECONDS`
from its last renewal, and does not expire while a job of its request is live. A release reads only the outputs whose
need may have ended since the last one: those installed, those whose last reader stopped reading them, and those whose
viewer hold ended (`_PENDING`); the first release after the Host opens reads every one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import json
import os
from pathlib import Path
import sqlite3
import time

from feedbax._atomic import sync_directory
from feedbax.host.bindings import LIVE, readers
from feedbax.host.records import HeldRequests, HeldTotals
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path

HELD_DIRECTORY = "held"
"""The directory under a Host root that holds the outputs Stores do not keep."""

HOLD_SECONDS = 600.0
"""How long a viewer hold lasts after its last renewal."""

RELEASED = "released"
"""The kind of the event the Host appends on the producing job when it deletes a held output; its data is empty."""

# A job that may still run and reads the held output of `held` needs it; `job_reads` holds only such jobs.
_READ = f"""EXISTS (
    SELECT 1 FROM {readers('held.request')}
    WHERE reader.store_id = held.store_id
)"""
# Of those, a reader that ended without success, which Dismiss would let go.
_READ_FAILED = f"""EXISTS (
    SELECT 1 FROM {readers('held.request')}
    WHERE reader.store_id = held.store_id AND reader.state NOT IN {LIVE}
)"""
_VIEWED = "EXISTS (SELECT 1 FROM viewer_holds hold WHERE hold.store_id = held.store_id AND hold.request = held.request)"
_NEEDED = f"({_READ} OR {_VIEWED})"
_PENDING = """
CREATE TEMP TABLE IF NOT EXISTS held_pending (
    store_id TEXT NOT NULL, request TEXT NOT NULL, PRIMARY KEY (store_id, request)
) WITHOUT ROWID;
CREATE TEMP TRIGGER IF NOT EXISTS held_installed AFTER INSERT ON main.held_outputs BEGIN
    INSERT OR IGNORE INTO held_pending VALUES (NEW.store_id, NEW.request);
END;
CREATE TEMP TRIGGER IF NOT EXISTS held_unread AFTER DELETE ON main.job_reads WHEN EXISTS (
    SELECT 1 FROM main.held_outputs WHERE store_id = OLD.store_id AND request = OLD.request
) BEGIN
    INSERT OR IGNORE INTO held_pending VALUES (OLD.store_id, OLD.request);
END;
CREATE TEMP TRIGGER IF NOT EXISTS held_unviewed AFTER DELETE ON main.viewer_holds BEGIN
    INSERT OR IGNORE INTO held_pending VALUES (OLD.store_id, OLD.request);
END;
"""
"""The outputs whose need may have ended since the last release, kept by this connection's triggers in its own
transactions: one installed, one whose reader's read ended, one whose viewer hold ended."""


def held_requests(db: sqlite3.Connection, store_id: str, requests: Iterable[str]) -> HeldRequests:
    """The outputs the Host holds for the Store `store_id` of each of `requests` that has one, each one's size by its
    digest. A request's entry changes only with an event of that request: the terminal event of the job that installs
    its output, and the `RELEASED` event of the release that deletes it."""
    held: HeldRequests = {}
    for request, digest, size in db.execute(
        """SELECT held.request, held.sha256, held.size FROM json_each(?) asked
           CROSS JOIN held_outputs held ON held.store_id=? AND held.request=asked.value""",
        (json.dumps(sorted(requests)), store_id),
    ):
        held.setdefault(request, {})[digest] = size
    return held


def held_totals(db: sqlite3.Connection) -> HeldTotals:
    """The bytes of every object the Host holds, and of those, the bytes of the objects a run that ended without
    success needs, which Dismiss would free. Bytes a viewer holds count only among the held."""
    total, failed = db.execute(
        f"""SELECT coalesce(sum(size), 0), coalesce(sum(size) FILTER (WHERE read_failed), 0) FROM (
                SELECT max(size) AS size, max({_READ_FAILED}) AS read_failed FROM held_outputs held GROUP BY sha256
            )"""
    ).fetchone()
    return {"bytes": total, "failed_bytes": failed}


class HeldOutputs:
    """The held outputs of the Host whose database is `db` and whose held objects are under `root`."""

    def __init__(self, db: sqlite3.Connection, root: Path, *, clock: Callable[[], float] = time.time):
        self.db = db
        self.root = root
        self.clock = clock
        self.everything = True
        """Whether the next `release` reads every held output: none has since the Host opened."""
        self.db.executescript(_PENDING)
        self.deadline: float | None = None
        """When the next viewer hold that no live job keeps lapses; None when it is not known."""
        self.replaced: set[str] = set()
        """The digests of held objects a later install replaced, removed by the next `release` if no record names
        them."""

    def provider(self) -> ImmutableArtifactBlobProvider:
        return ImmutableArtifactBlobProvider(self.root)

    def _path(self, sha256: str) -> Path:
        return self.root / content_object_relative_path(sha256)

    def install(
        self, store_id: str, request: str, role: str, name: str, job: str, source: Path, sha256: str, size: int,
    ) -> None:
        """Link the verified object at `source` into held custody and record it as output (`role`, `name`) of
        `request`, in place of an earlier object recorded for that output.

        The record is written in the caller's transaction. `source` keeps its link until the job's scratch is deleted,
        so a crash before that transaction commits leaves the bytes where the job's terminal event finds them again.
        The object it replaces is removed by the next `release`, after that transaction.
        """
        if source.stat().st_size != size:
            raise ValueError(f"The output {name!r} in the job's scratch differs from its recorded size.")
        target = self._path(sha256)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except FileExistsError:
            if target.stat().st_size != size:
                raise ValueError(f"A held object named {sha256} has a different size.") from None
        else:
            sync_directory(target.parent)
        key = (store_id, request, role, name)
        earlier = self.db.execute(
            "SELECT sha256 FROM held_outputs WHERE store_id=? AND request=? AND role=? AND name=?", key,
        ).fetchone()
        self.db.execute(
            """INSERT INTO held_outputs VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(store_id, request, role, name)
               DO UPDATE SET job=excluded.job, sha256=excluded.sha256, size=excluded.size""",
            (*key, job, sha256, size),
        )
        if earlier is not None and earlier[0] != sha256:
            self.replaced.add(earlier[0])

    def hold(self, store_id: str, request: str) -> dict[str, dict[str, str]]:
        """Place or renew a viewer's hold on the outputs of `request` in the Store `store_id`, held or still to be
        made; the path of each held object, by role and name."""
        now = self.clock()
        with self.db:
            self.db.execute(
                """INSERT INTO viewer_holds VALUES (?,?,?)
                   ON CONFLICT(store_id, request) DO UPDATE SET renewed=excluded.renewed""",
                (store_id, request, now),
            )
            rows = self.db.execute(
                "SELECT role, name, sha256 FROM held_outputs WHERE store_id=? AND request=?", (store_id, request),
            ).fetchall()
        if self.deadline is not None:
            self.deadline = min(self.deadline, now + HOLD_SECONDS)
        paths: dict[str, dict[str, str]] = {}
        for role, name, digest in rows:
            paths.setdefault(role, {})[name] = str(self._path(digest))
        return paths

    def end_hold(self, store_id: str, request: str) -> None:
        """End the viewer hold on the output of `request`, so that the release rule alone decides whether it is
        kept. Run inside the caller's transaction."""
        self.db.execute("DELETE FROM viewer_holds WHERE store_id=? AND request=?", (store_id, request))

    def ended(self, job: str, store_id: str | None) -> None:
        """Note that the job ``job`` of the Store ``store_id`` ended, so that the next `release` expires a lapsed viewer
        hold its live job kept. Run inside the caller's transaction."""
        self.db.execute(
            """INSERT OR IGNORE INTO held_pending SELECT hold.store_id, hold.request
               FROM main.job_requests r CROSS JOIN main.viewer_holds hold ON hold.store_id = ? AND hold.request = r.request
               WHERE r.job = ?""",
            (store_id, job),
        )

    def due(self) -> bool:
        """Whether `release` has anything to do: the Host opened, an output's need may have ended, an object was
        replaced, or a viewer hold may have lapsed."""
        return (
            self.everything or bool(self.replaced) or self.deadline is None or self.clock() >= self.deadline
            or self.db.execute("SELECT EXISTS (SELECT 1 FROM temp.held_pending)").fetchone()[0]
        )

    def _expire(self) -> None:
        """Delete each viewer hold renewed more than `HOLD_SECONDS` ago whose request has no live job, and note when
        the next one lapses. The holds are those viewers renewed within `HOLD_SECONDS` and those live jobs keep."""
        lapsed = self.clock() - HOLD_SECONDS
        self.db.execute(
            f"""DELETE FROM viewer_holds WHERE renewed <= ? AND NOT EXISTS (
                SELECT 1 FROM job_requests r INDEXED BY job_requests_open CROSS JOIN jobs ON jobs.id = r.job
                WHERE r.request = viewer_holds.request AND r.open AND jobs.store_id = viewer_holds.store_id
                AND jobs.state IN {LIVE}
            )""",
            (lapsed,),
        )
        (earliest,) = self.db.execute("SELECT min(renewed) FROM viewer_holds WHERE renewed > ?", (lapsed,)).fetchone()
        self.deadline = earliest + HOLD_SECONDS if earliest is not None else float("inf")

    def release(self) -> list[tuple[str, str, str, str]]:
        """Delete every lapsed viewer hold and every held output that nothing needs of those whose need may have
        ended, appending a `RELEASED` event on its producing job in the same transaction, then each object no record
        names any longer, replaced ones included; return the (Store id, request, role, name) of each output deleted."""
        with self.db:
            self._expire()
            candidates = "held_outputs held" if self.everything else (
                "temp.held_pending pending CROSS JOIN held_outputs held "
                "ON held.store_id = pending.store_id AND held.request = pending.request"
            )
            released = self._delete(self.db.execute(
                f"SELECT held.store_id, held.request, role, name, sha256, job FROM {candidates} WHERE NOT {_NEEDED}"
            ).fetchall())
            self.db.execute("DELETE FROM temp.held_pending")
        self._unlink({row[4] for row in released} | self.replaced)
        self.replaced.clear()
        self.everything = False
        return [tuple(row[:4]) for row in released]

    def drop_gone(self, store_id: str, request: str, outputs: Iterable[str]) -> None:
        """Delete the record of each of `outputs` (``role/name``) of `request` whose object is gone from held custody,
        so that a reader that finds the output not kept demands it again. Run inside the caller's transaction."""
        rows = self.db.execute(
            "SELECT store_id, request, role, name, sha256, job FROM held_outputs WHERE store_id=? AND request=?",
            (store_id, request),
        ).fetchall()
        wanted = set(outputs)
        gone = [row for row in rows if f"{row[2]}/{row[3]}" in wanted and not self._path(row[4]).exists()]
        self._delete(gone)

    def _delete(self, rows: list[tuple]) -> list[tuple]:
        """Delete the records `rows` (Store id, request, role, name, digest, job), each producing job recording a
        `RELEASED` event."""
        now = self.clock()
        self.db.executemany(
            "INSERT INTO events(job, project, kind, data, time) SELECT id, project, ?, '{}', ? FROM jobs WHERE id=?",
            [(RELEASED, now, job) for job in dict.fromkeys(row[5] for row in rows)],
        )
        self.db.executemany(
            "DELETE FROM held_outputs WHERE store_id=? AND request=? AND role=? AND name=?", [row[:4] for row in rows],
        )
        return rows

    def _unlink(self, digests: set[str]) -> None:
        for digest in digests:
            if self.db.execute("SELECT 1 FROM held_outputs WHERE sha256=?", (digest,)).fetchone() is None:
                self._path(digest).unlink(missing_ok=True)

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
        self.everything = True

    def _objects(self) -> Iterator[Path]:
        objects = self.root / "artifacts" / "sha256"
        if not objects.is_dir():
            return
        for prefix in objects.iterdir():
            yield from prefix.iterdir()
