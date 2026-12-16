"""Attempts held from the custody records of a controller: an example attempt, and every held one of an owner."""

from contextlib import closing
import sqlite3
from pathlib import Path

from feedbax.orchestration.session import HeldAttempt, recorded_held


REQUEST = "train:" + "a" * 64


def interrupted(attempt: str) -> dict:
    """An attempt as a machine last reported it: interrupted after it published checkpoints up to update 1150."""
    return {
        "id": attempt, "project": "project", "store_id": None, "request": REQUEST, "slot": "gpu", "state": "interrupted",
        "stop_mode": None, "delivery": 1, "worker_pid": None, "submitted_at_ms": 1, "ended_at_ms": 2,
        "data": {"run_key": "train", "stage_id": "train", "scenario_id": "default", "label": "Train", "coordinates": {}}, "progress": {"fraction": 0.5, "completed": 1150, "total": 2300},
        "outcome": None, "checkpoint": {"completed_updates": 1150}, "phase": None, "train_entry": None,
        "train_entry_error": None, "continues": None, "continued": False, "edges": [],
    }


def held_attempts(controllers: tuple[Path, ...]) -> tuple[HeldAttempt, ...]:
    """Every held attempt recorded at ``controllers``, read for each project and Store they recorded."""
    held: list[HeldAttempt] = []
    for root in controllers:
        database = root / "sessions.sqlite3"
        if not database.exists():
            continue
        with closing(sqlite3.connect(database)) as db:
            pairs = db.execute(
                "SELECT DISTINCT json_extract(observed, '$.project'), store FROM session_custody"
            ).fetchall()
        for project, store in pairs:
            held.extend(recorded_held(root, project, Path(store)))
    return tuple(held)


def custody_states(controllers: tuple[Path, ...]) -> dict[str, str]:
    """How each attempt whose custody ``controllers`` took last ended or stood, as its machine reported it."""
    states: dict[str, str] = {}
    for root in controllers:
        database = root / "sessions.sqlite3"
        if database.exists():
            with closing(sqlite3.connect(database)) as db:
                states.update(db.execute("SELECT attempt, json_extract(observed, '$.state') FROM session_custody"))
    return states


_RELEASE_1 = """
    CREATE TABLE sessions(id TEXT PRIMARY KEY, state TEXT NOT NULL, token TEXT NOT NULL);
    CREATE TABLE session_delegations(
        session TEXT NOT NULL, token TEXT NOT NULL, request TEXT NOT NULL, submission TEXT,
        PRIMARY KEY(session, token)
    );
    CREATE TABLE session_openings(
        session TEXT PRIMARY KEY, approval TEXT NOT NULL, adoption_token TEXT NOT NULL,
        close_reason TEXT, failure TEXT
    );
    CREATE TABLE session_stops(
        session TEXT NOT NULL, job TEXT NOT NULL, mode TEXT NOT NULL, reply TEXT,
        PRIMARY KEY(session, job, mode)
    );
    CREATE TRIGGER session_closed_snapshots AFTER UPDATE OF state ON sessions
    WHEN json_extract(NEW.state, '$.phase') = 'closed' BEGIN
        UPDATE session_delegations SET request=json_remove(request, '$.files')
        WHERE session=NEW.id AND json_extract(request, '$.files') IS NOT NULL;
    END;
    CREATE TABLE session_observations(
        session TEXT PRIMARY KEY, stream TEXT NOT NULL, cursor INTEGER NOT NULL, snapshot TEXT NOT NULL
    );
    CREATE TABLE session_events(
        session TEXT NOT NULL, cursor INTEGER NOT NULL, event TEXT NOT NULL,
        PRIMARY KEY(session, cursor)
    );
    CREATE TABLE session_custody(
        session TEXT NOT NULL, attempt TEXT NOT NULL, store TEXT NOT NULL, sha256 TEXT NOT NULL,
        observed TEXT NOT NULL, PRIMARY KEY(session, attempt)
    );
    CREATE TABLE session_frames(job TEXT PRIMARY KEY, session TEXT NOT NULL, frame TEXT NOT NULL);
    CREATE TABLE session_logs(
        job TEXT PRIMARY KEY, session TEXT NOT NULL, text TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL
    );
"""
"""The controller database a release at `user_version` 1 left: the tables and the trigger as `_create_journal`,
`SessionDriver` and `VenueHistory` created them at d5fa736708^, the last commit of that release, without an index."""

_RELEASE_2_ADDED = """
    ALTER TABLE session_custody ADD COLUMN ended INTEGER NOT NULL DEFAULT 0;
    CREATE INDEX session_custody_held
        ON session_custody(json_extract(observed, '$.project'), store) WHERE ended=0;
    CREATE INDEX sessions_phase ON sessions(json_extract(state, '$.phase'));
    CREATE INDEX session_delegations_unsubmitted ON session_delegations(session) WHERE submission IS NULL;
    CREATE INDEX session_openings_closing ON session_openings(session)
        WHERE close_reason IS NOT NULL AND failure IS NULL;
    CREATE INDEX session_delegations_project ON session_delegations(
        json_extract(request, '$.project'), json_extract(request, '$.local_store')
    );
"""
"""What a release at `user_version` 2 added to `_RELEASE_1`, as dd861f1ce0^, the last commit of that release,
created it."""


def as_release(database: Path, version: int) -> None:
    """Rewrite the controller database ``database``, at the current version, as release ``version`` (1 or 2) wrote it:
    the schema that release created (`_RELEASE_1`, `_RELEASE_2_ADDED`, from git history) holding ``database``'s rows. An
    approved opening's failure is on the opening; its delegation has no failure or ended rows; for 1 a custody record
    has no `ended`."""
    old = database.with_name(database.name + ".old")
    old.unlink(missing_ok=True)
    with closing(sqlite3.connect(old)) as db:
        db.executescript(_RELEASE_1)
        if version == 2:
            db.executescript(_RELEASE_2_ADDED)
        db.execute("ATTACH ? AS current", (str(database),))
        kept = {name for (name,) in db.execute("SELECT name FROM current.sqlite_master WHERE type='table'")}
        for (table,) in db.execute("SELECT name FROM main.sqlite_master WHERE type='table'").fetchall():
            if table not in kept:
                continue
            columns = [name for (_, name, *_rest) in db.execute(f"PRAGMA main.table_info({table})")]
            if table == "session_openings":
                selected = ", ".join(
                    "(SELECT d.failure FROM current.session_delegations d WHERE d.session=o.session AND d.token=d.session)"
                    if column == "failure" else f"o.{column}" for column in columns
                )
                db.execute(f"INSERT INTO main.{table}({', '.join(columns)}) SELECT {selected} FROM current.{table} o")
            else:
                db.execute(
                    f"INSERT INTO main.{table}({', '.join(columns)}) SELECT {', '.join(columns)} FROM current.{table}"
                )
        db.commit()
        db.execute("DETACH current")
        db.execute(f"PRAGMA user_version={version}")
    old.replace(database)
