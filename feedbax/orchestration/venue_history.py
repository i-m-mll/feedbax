"""Read the controller's authenticated Host journal without attaching to the venue."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import sqlite3
from pathlib import Path
from threading import Condition
import time
from uuid import UUID

from feedbax.contracts.strict_json import strict_json_loads
from feedbax.host import logs as host_logs
from feedbax.host.protocol import Event, JsonObject
from feedbax.host.records import JobsSnapshot
from feedbax.orchestration.session import SessionDriver, SessionError


_LIVE = ("queued", "assigned", "running", "stopping")
MACHINE_LOST = {"code": "machine_lost", "message": "The machine was lost while this run was training."}
RESULT_CHANGED_HERE = {
    "code": "result_changed_here", "message": "Held beside the result here, which changed after the machine was approved.",
}
"""How a collected success ended when its request's result here changed after its machine was approved: its attempt
is held, and the result here stays."""


def shown_held(attempt: JsonObject) -> bool:
    """Whether a collected attempt is shown from its custody record: it did not succeed, or its record says why its
    success is not the result here. Any other collected success is the Store's."""
    return attempt["state"] != "succeeded" or bool((attempt.get("outcome") or {}).get("error"))


@dataclass(frozen=True)
class HeldAttempt:
    """An ended attempt observed on a machine whose content ``store`` holds."""

    session: UUID
    store: Path
    attempt: JsonObject

    @property
    def project(self) -> str:
        return str(self.attempt["project"])


_VERSION = 1
"""The controller database's `user_version` once its mirrored `log` events are kept logs."""

_recorded = Condition()
"""Notified when a poll in this process records an observation, for log reads waiting on a venue job's log."""


def _placeholders(values: Sequence[object]) -> str:
    return ", ".join("?" for _ in values)


class VenueHistory:
    def __init__(self, driver: SessionDriver) -> None:
        self.driver = driver
        with driver.connection() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_observations(
                    session TEXT PRIMARY KEY, stream TEXT NOT NULL, cursor INTEGER NOT NULL, snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_events(
                    session TEXT NOT NULL, cursor INTEGER NOT NULL, event TEXT NOT NULL,
                    PRIMARY KEY(session, cursor)
                );
                CREATE TABLE IF NOT EXISTS session_custody(
                    session TEXT NOT NULL, attempt TEXT NOT NULL, store TEXT NOT NULL, sha256 TEXT NOT NULL,
                    observed TEXT NOT NULL, PRIMARY KEY(session, attempt)
                );
                CREATE TABLE IF NOT EXISTS session_frames(
                    job TEXT PRIMARY KEY, session TEXT NOT NULL, frame TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_logs(
                    job TEXT PRIMARY KEY, session TEXT NOT NULL, text TEXT NOT NULL,
                    start INTEGER NOT NULL, end INTEGER NOT NULL
                );
                """
            )
            _keep_mirrored_logs(db)

    def observation(self, session: UUID | str) -> tuple[str, int, JobsSnapshot] | None:
        with self.driver.connection() as db:
            row = db.execute(
                "SELECT stream, cursor, snapshot FROM session_observations WHERE session=?", (str(session),)
            ).fetchone()
        return (row[0], row[1], strict_json_loads(row[2])) if row is not None else None

    def record_custody(self, session: UUID | str, attempt: JsonObject, *, store: Path, sha256: str) -> None:
        """Record that ``store`` holds this observed attempt's verified content, before the venue is acknowledged.

        Custody of an attempt last recorded live advances; an ended attempt's custody is final.
        """
        row = (str(session), str(attempt["id"]), str(store), sha256, json.dumps(attempt, sort_keys=True))
        with self.driver.connection() as db:
            db.execute(
                f"""INSERT INTO session_custody(session, attempt, store, sha256, observed) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(session, attempt) DO UPDATE SET sha256=excluded.sha256, observed=excluded.observed
                    WHERE store=excluded.store AND json_extract(observed, '$.state') IN ({_placeholders(_LIVE)})""",
                (*row, *_LIVE),
            )
            held = db.execute(
                "SELECT store, sha256 FROM session_custody WHERE session=? AND attempt=?", row[:2],
            ).fetchone()
        if tuple(held) != row[2:4]:
            raise SessionError("This attempt is already held with different evidence.")

    def custody(self, session: UUID | str) -> dict[str, str]:
        """The digest of what a destination Store holds for each attempt of ``session``."""
        with self.driver.connection() as db:
            rows = db.execute("SELECT attempt, sha256 FROM session_custody WHERE session=?", (str(session),)).fetchall()
        return dict(rows)

    def lose(self, session: UUID | str, *, at_ms: int) -> bool:
        """Record that ``session``'s machine is gone: each attempt held while live ends interrupted at its held entry.

        Returns whether any attempt changed; a second call changes nothing.
        """
        with self.driver.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            live = db.execute(
                f"""SELECT attempt, observed FROM session_custody
                    WHERE session=? AND json_extract(observed, '$.state') IN ({_placeholders(_LIVE)})""",
                (str(session), *_LIVE),
            ).fetchall()
            for attempt, observed in live:
                ended = strict_json_loads(observed) | {
                    "state": "interrupted", "ended_at_ms": at_ms,
                    "outcome": {"outcome": "interrupted", "error": MACHINE_LOST},
                }
                db.execute(
                    "UPDATE session_custody SET observed=? WHERE session=? AND attempt=?",
                    (json.dumps(ended, sort_keys=True), str(session), attempt),
                )
        return bool(live)

    def held(self) -> tuple[HeldAttempt, ...]:
        """Every ended attempt whose content a destination Store holds, in the order custody was taken."""
        with self.driver.connection() as db:
            rows = db.execute(
                f"""SELECT c.session, c.store, c.observed
                   FROM session_custody c WHERE json_extract(c.observed, '$.state') NOT IN ({_placeholders(_LIVE)})
                   ORDER BY c.rowid""", _LIVE,
            ).fetchall()
        return tuple(
            HeldAttempt(UUID(session), Path(store), strict_json_loads(observed))
            for session, store, observed in rows
        )

    def cursors(self) -> dict[UUID, tuple[str, int]]:
        with self.driver.connection() as db:
            rows = db.execute("SELECT session, stream, cursor FROM session_observations").fetchall()
        return {UUID(session): (stream, cursor) for session, stream, cursor in rows}

    def destination_stores(self, session: UUID | str) -> dict[str, Path]:
        with self.driver.connection() as db:
            destinations = db.execute(
                """SELECT DISTINCT json_extract(request, '$.project'), json_extract(request, '$.local_store')
                   FROM session_delegations WHERE session=? AND json_extract(request, '$.local_store') IS NOT NULL""",
                (str(session),),
            ).fetchall()
        stores = dict(destinations)
        if len(stores) != len(destinations):
            raise SessionError("The machine has more than one destination Store for the same project.")
        return {project: Path(store) for project, store in stores.items()}

    def frame(self, job: str) -> JsonObject | None:
        """The latest frame of a venue job as last observed, as the venue Host's `job_frame` gave it."""
        with self.driver.connection() as db:
            row = db.execute("SELECT frame FROM session_frames WHERE job=?", (job,)).fetchone()
        return strict_json_loads(row[0]) if row is not None else None

    def log(
        self, job: str, start: int | None = None, limit: int = host_logs.LIMIT, wait: float = 0,
    ) -> host_logs.LogPart | None:
        """`limit` bytes of a venue job's log as kept here (`host_logs.kept`), waiting up to `wait` seconds for a poll
        in this process to keep bytes past `start`. None for a job no machine's log is kept for."""
        deadline = time.monotonic() + wait
        with _recorded:
            while True:
                with self.driver.connection() as db:
                    row = db.execute("SELECT text, start FROM session_logs WHERE job=?", (job,)).fetchone()
                if row is None:
                    return None
                part = host_logs.kept(row[0], row[1], start, limit)
                remaining = deadline - time.monotonic()
                if start is None or part["end"] > start or remaining <= 0:
                    return part
                _recorded.wait(remaining)

    def log_ends(self, session: UUID | str) -> dict[str, int]:
        """The end offset of each kept log of ``session``: where the next read of the venue's log starts."""
        with self.driver.connection() as db:
            rows = db.execute("SELECT job, end FROM session_logs WHERE session=?", (str(session),)).fetchall()
        return dict(rows)

    def events(
        self, session: UUID, stream: str, *, after: int, through: int, projects: Sequence[str],
    ) -> tuple[int, tuple[Event, ...]]:
        if not projects:
            return through, ()
        placeholders = ", ".join("?" for _ in projects)
        with self.driver.connection() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT stream, cursor FROM session_observations WHERE session=?", (str(session),)
            ).fetchone()
            if row is None or row[0] != stream or not 0 <= after <= through <= row[1]:
                raise SessionError("The machine's retained event boundary changed.")
            events = []
            remaining = 8 * 1024 * 1024
            for (content,) in db.execute(
                f"""SELECT event FROM session_events
                    WHERE session=? AND cursor>? AND cursor<=? AND json_extract(event,'$.project') IN ({placeholders})
                    ORDER BY cursor LIMIT 257""",
                (str(session), after, through, *projects),
            ):
                size = len(content.encode())
                if len(events) == 256 or events and size > remaining:
                    return events[-1]["cursor"], tuple(events)
                remaining -= size
                events.append(strict_json_loads(content))
            return through, tuple(events)

    def record(
        self, session: str, observed: tuple[str, int, JobsSnapshot] | None, stream: str,
        cursor: int, snapshot: JobsSnapshot, events: Sequence[Event],
        *, frames: Mapping[str, JsonObject], logs: Mapping[str, host_logs.LogPart],
    ) -> None:
        """Record a poll of the venue: its events, its snapshot, and the frames and log parts read with them, each
        part joined to the kept log it continues and the result cut to its last `logs.LIMIT` bytes."""
        position = snapshot["cursor"]["position"]
        if position < cursor or (observed is not None and position < observed[2]["cursor"]["position"]):
            raise SessionError("The venue Host event stream no longer matches the saved cursor.")
        with self.driver.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT stream, cursor, snapshot FROM session_observations WHERE session=?", (session,)
            ).fetchone()
            current = (current[0], current[1], strict_json_loads(current[2])) if current is not None else None
            if current != observed:
                raise SessionError("Another poll advanced the session observation. Poll again.")
            db.executemany(
                "INSERT INTO session_events VALUES (?, ?, ?)",
                ((session, item["cursor"], json.dumps(item)) for item in events),
            )
            db.execute(
                """INSERT INTO session_observations VALUES (?, ?, ?, ?)
                   ON CONFLICT(session) DO UPDATE SET cursor=excluded.cursor, snapshot=excluded.snapshot""",
                (session, stream, cursor, json.dumps(snapshot)),
            )
            db.executemany(
                """INSERT INTO session_frames VALUES (?, ?, ?)
                   ON CONFLICT(job) DO UPDATE SET frame=excluded.frame""",
                ((job, session, json.dumps(frame)) for job, frame in frames.items()),
            )
            for job, part in logs.items():
                kept = db.execute("SELECT text, start, end FROM session_logs WHERE job=?", (job,)).fetchone()
                text, start = (
                    (kept[0] + part["text"], kept[1]) if kept is not None and part["start"] == kept[2]
                    else (part["text"], part["start"])
                )
                last = host_logs.kept(text, start)
                db.execute(
                    """INSERT INTO session_logs VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(job) DO UPDATE SET text=excluded.text, start=excluded.start, end=excluded.end""",
                    (job, session, last["text"], last["start"], last["end"]),
                )
        with _recorded:
            _recorded.notify_all()



def _keep_mirrored_logs(db: sqlite3.Connection) -> None:
    """Once per controller database: each job's mirrored `log` events become its kept log, whole, unless it has one;
    then the `log` events go. Other mirrored events stay."""
    if db.execute("PRAGMA user_version").fetchone()[0] == _VERSION:
        return
    db.execute("BEGIN IMMEDIATE")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == _VERSION:
        db.commit()
        return
    if version != 0:
        raise SessionError(f"This controller database is of a later Studio (version {version}).")
    lines: dict[str, tuple[str, list[str]]] = {}
    for session, job, line in db.execute(
        """SELECT session, json_extract(event, '$.job_id'), json_extract(event, '$.data.line') FROM session_events
           WHERE json_extract(event, '$.kind')='log' ORDER BY session, cursor"""
    ):
        lines.setdefault(job, (session, []))[1].append(line if isinstance(line, str) else "")
    for job, (session, text) in lines.items():
        whole = "".join(f"{line}\n" for line in text)
        db.execute(
            "INSERT OR IGNORE INTO session_logs VALUES (?, ?, ?, 0, ?)", (job, session, whole, len(whole.encode())),
        )
    db.execute("DELETE FROM session_events WHERE json_extract(event, '$.kind')='log'")
    db.execute(f"PRAGMA user_version={_VERSION}")
    db.commit()
