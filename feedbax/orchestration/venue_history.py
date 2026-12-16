"""Read the controller's authenticated Host journal without attaching to the venue."""

import json
from collections.abc import Mapping, Sequence
from contextlib import closing
import sqlite3
from pathlib import Path
from threading import Condition
import time
from uuid import UUID

from feedbax.contracts.effective_success import attempt_predecessor
from feedbax.contracts.jobs import StudioVenueStream
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.host import logs as host_logs
from feedbax.host.protocol import Event, JsonObject
from feedbax.host.records import JobsSnapshot
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults
from feedbax.orchestration.session import (
    HELD_INDEX, LIVE_ATTEMPT_STATES, RECORDS_VERSION, LiveSession, RecordsNewer, SessionDriver, SessionError,
    live_sessions, recorded_tables, shown_held, upgrade_journal,
)


_LIVE = LIVE_ATTEMPT_STATES
MACHINE_LOST = {"code": "machine_lost", "message": "The machine was lost while this run was training."}
MACHINE_OFF = {"code": "machine_off", "message": "The machine went off before the result reached this project."}
RESULT_CHANGED_HERE = {
    "code": "result_changed_here", "message": "Held beside the result here, which changed after the machine was approved.",
}
"""How a collected success ended when its request's result here changed after its machine was approved: its attempt
is held, and the result here stays."""


_recorded = Condition()
"""Notified when a poll in this process records an observation, for log reads waiting on a venue job's log."""


def _placeholders(values: Sequence[object]) -> str:
    return ", ".join("?" for _ in values)


class VenueHistory:
    def __init__(self, driver: SessionDriver) -> None:
        self.driver = driver
        with driver.connection() as db:
            upgrade_records(db)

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
            if tuple(held) == row[2:4] and attempt["state"] not in _LIVE and not shown_held(attempt):
                # A collected success is the Store's; its request's earlier records end at `end_resulted`.
                db.execute("UPDATE session_custody SET ended=1 WHERE session=? AND attempt=?", row[:2])
        if tuple(held) != row[2:4]:
            raise SessionError("This attempt is already held with different evidence.")

    def custody(self, session: UUID | str) -> dict[str, str]:
        """The digest of what a destination Store holds for each attempt of ``session``."""
        with self.driver.connection() as db:
            rows = db.execute("SELECT attempt, sha256 FROM session_custody WHERE session=?", (str(session),)).fetchall()
        return dict(rows)

    def lose(
        self, session: UUID | str, *, at_ms: int, uncollected: Mapping[Path, Sequence[JsonObject]] = {},
    ) -> bool:
        """Record that ``session``'s machine is gone: each attempt held while live ends interrupted at its held entry,
        and each success ``uncollected`` lists for a Store, whose result never reached it, ends failed.

        Returns whether any record changed; a second call changes nothing.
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
            added = 0
            for store, attempts in uncollected.items():
                for attempt in attempts:
                    failed = dict(attempt) | {"state": "failed", "outcome": {"outcome": "failed", "error": MACHINE_OFF}}
                    # No content of it is in the Store: its record holds no digest.
                    added += db.execute(
                        "INSERT OR IGNORE INTO session_custody(session, attempt, store, sha256, observed) VALUES (?, ?, ?, '', ?)",
                        (str(session), str(attempt["id"]), str(store), json.dumps(failed, sort_keys=True)),
                    ).rowcount
        return bool(live) or bool(added)

    def end_resulted(self, project: str, store: Path) -> None:
        """End the held records of ``project`` for ``store`` whose request has a result there, made here or collected,
        other than the one its attempt was admitted over: a Resume continues no attempt a later result followed
        (`JobService.continuable`). One ref read for each held record of that project."""
        with self.driver.connection() as db:
            held = db.execute(
                f"""SELECT session, attempt, json_extract(observed, '$.request'),
                           json_extract(observed, '$.data') FROM session_custody
                    WHERE json_extract(observed, '$.project')=? AND store=? AND ended=0
                    AND json_extract(observed, '$.state') NOT IN ({_placeholders(_LIVE)}, 'succeeded')""",
                (project, str(store), *_LIVE),
            ).fetchall()
        if not held:
            return
        results = CommittedResults(ImmutableArtifactBlobProvider(store))
        resulted = [
            (session, attempt) for session, attempt, request, data in held
            if (current := results.authored_ref(request)) is not None
            and current != attempt_predecessor(strict_json_loads(data) if data is not None else {})
        ]
        with self.driver.connection() as db:
            db.executemany("UPDATE session_custody SET ended=1 WHERE session=? AND attempt=?", resulted)

    def dismiss(self, attempt: str) -> None:
        """End the custody record of ``attempt``, which the person dismissed."""
        with self.driver.connection() as db:
            db.execute("UPDATE session_custody SET ended=1 WHERE attempt=? AND ended=0", (attempt,))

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

    def job_events(self, job: str) -> tuple[StudioVenueStream, tuple[Event, ...]] | None:
        """Every kept event of a venue job, in order, and the Host stream they are of; None for a job no machine's
        events are kept for."""
        with self.driver.connection() as db:
            rows = db.execute(
                """SELECT session, stream, event FROM session_events JOIN session_observations USING (session)
                   WHERE json_extract(event, '$.job_id')=? ORDER BY session_events.cursor""", (job,),
            ).fetchall()
        if not rows:
            return None
        session, stream, _ = rows[0]
        return StudioVenueStream(session_id=UUID(session), stream_id=stream), tuple(strict_json_loads(row[2]) for row in rows)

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



_JOB_EVENTS_INDEX = """CREATE INDEX IF NOT EXISTS session_events_job
    ON session_events(json_extract(event, '$.job_id'), cursor)"""
"""The index through which one job's events are read, whatever else its machine ran."""

_TABLES = """
    CREATE TABLE IF NOT EXISTS session_observations(
        session TEXT PRIMARY KEY, stream TEXT NOT NULL, cursor INTEGER NOT NULL, snapshot TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS session_events(
        session TEXT NOT NULL, cursor INTEGER NOT NULL, event TEXT NOT NULL,
        PRIMARY KEY(session, cursor)
    );
    CREATE TABLE IF NOT EXISTS session_custody(
        session TEXT NOT NULL, attempt TEXT NOT NULL, store TEXT NOT NULL, sha256 TEXT NOT NULL,
        observed TEXT NOT NULL, ended INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(session, attempt)
    );
    CREATE TABLE IF NOT EXISTS session_frames(
        job TEXT PRIMARY KEY, session TEXT NOT NULL, frame TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS session_logs(
        job TEXT PRIMARY KEY, session TEXT NOT NULL, text TEXT NOT NULL,
        start INTEGER NOT NULL, end INTEGER NOT NULL
    );
"""


def staged_live_sessions(root: Path, at_ms: int) -> tuple[LiveSession, ...]:
    """The live sessions recorded at the controller ``root`` at ``at_ms``, as an installer asks a staged release before it replaces
    the one that recorded them, whatever release that was. Writes nothing: records of an earlier release are read
    from a copy in memory brought up to date and then discarded. Raises `RecordsNewer` for records of a later one."""
    database = root / "sessions.sqlite3"
    if not database.exists():
        return ()
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > RECORDS_VERSION:
            raise RecordsNewer(version)
        if version == RECORDS_VERSION:
            return live_sessions(db, at_ms)
        with closing(sqlite3.connect(":memory:")) as copy:
            db.backup(copy)
            upgrade_records(copy)
            return live_sessions(copy, at_ms)


def staged_answer(root: Path, at_ms: int) -> JsonObject:
    """A staged release's answer to an installer that asks for the live sessions recorded at the controller ``root``
    (`service live-sessions`): their ids, or ``records_newer`` with both versions for records of a later release."""
    try:
        live = staged_live_sessions(root, at_ms)
    except RecordsNewer as newer:
        return {"status": "records_newer", "records": newer.records, "release": RECORDS_VERSION}
    return {"sessions": [str(session.request.id) for session in live]}


def upgrade_records(db: sqlite3.Connection) -> None:
    """Bring the controller database ``db`` to `RECORDS_VERSION`, once: the home backend's when it starts, or an
    installer's copy (`staged_live_sessions`)."""
    if db.execute("PRAGMA user_version").fetchone()[0] == RECORDS_VERSION:
        return
    db.execute("BEGIN IMMEDIATE")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > RECORDS_VERSION:
        raise RecordsNewer(version)
    existing = recorded_tables(db)
    for statement in _TABLES.split(";"):
        if statement.strip():
            db.execute(statement)
    if version == 0 and "session_events" in existing:
        _keep_logs(db)
    if version <= 1 and "session_custody" in existing:
        db.execute("ALTER TABLE session_custody ADD COLUMN ended INTEGER NOT NULL DEFAULT 0")
        db.execute(
            """UPDATE session_custody SET ended=1 WHERE json_extract(observed, '$.state')='succeeded'
               AND json_extract(observed, '$.outcome.error') IS NULL"""
        )
    upgrade_journal(db)
    db.execute(HELD_INDEX)
    db.execute(_JOB_EVENTS_INDEX)
    db.execute(f"PRAGMA user_version={RECORDS_VERSION}")
    db.commit()


def _keep_logs(db: sqlite3.Connection) -> None:
    """Each job's mirrored `log` events become its kept log, whole, unless it has one; then the `log` events go. Other
    mirrored events stay."""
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
