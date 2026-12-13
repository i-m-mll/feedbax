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
