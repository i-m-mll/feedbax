"""A project's plan reads the machines from the controller's records, and asks the home backend only while a
session is live or a window shows the machines."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
import json
import sqlite3
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from uuid import uuid4

from feedbax.contracts.execution_target import ExecutionTargets
from feedbax.contracts.jobs import RemoteRunsState
import feedbax.orchestration.session as session_module
from feedbax.orchestration.session import recorded_held
from feedbax.orchestration.session_jobs import _create_journal
from feedbax.orchestration.venue_history import VenueHistory
from feedbax.web.services.project_plan import MACHINES
from feedbax.web.services.remote_runs import ProjectRemoteRuns
from tests.support.host import wait_until
from tests.support.held import interrupted

PROJECT = "project"


class _Driver:
    def __init__(self, root: Path) -> None:
        self.root = root
        with self.connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, state TEXT NOT NULL, token TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS sessions_phase ON sessions(json_extract(state, '$.phase'))")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.root / "sessions.sqlite3")) as db, db:
            yield db


class _Owner:
    """The home backend as a project backend reaches it, counting each time it is asked."""

    def __init__(self, controllers: tuple[Path, ...]) -> None:
        self.controllers = controllers
        self.document = RemoteRunsState(
            version=0, catalog_version=0, catalog=ExecutionTargets(default="local", targets=()),
            machines=[], queued=[], openings=[], cursors=[],
        )
        self.asked = 0
        self.followers: list = []

    def state(self, after: int | None = None, wait: float = 0):
        self.asked += 1
        return self.document

    def follow(self, receive):
        self.asked += 1
        self.followers.append(receive)
        Thread(target=receive, args=(self.document,), daemon=True).start()
        return lambda: self.followers.remove(receive)

    def move(self) -> None:
        self.document = self.document.model_copy(update={"version": self.document.version + 1})
        for receive in tuple(self.followers):
            receive(self.document)


def _held(history: VenueHistory, project: str, store: Path, attempt: str) -> None:
    history.record_custody(uuid4(), interrupted(attempt) | {"project": project}, store=store, sha256="0" * 64)


def _records(root: Path, store: Path, *, asked: int, others: int, closed: int) -> VenueHistory:
    """A controller whose records hold ``asked`` ended attempts of this project, ``others`` of other projects, and
    ``closed`` closed sessions."""
    driver = _Driver(root)
    history = VenueHistory(driver)
    for index in range(asked):
        _held(history, PROJECT, store, f"asked-{index}")
    for index in range(others):
        _held(history, f"other-{index}", store, f"other-{index}")
    with driver.connection() as db:
        db.executemany(
            "INSERT INTO sessions VALUES (?, ?, '')",
            ((str(uuid4()), json.dumps({"phase": "closed"})) for _ in range(closed)),
        )
    return history


@contextmanager
def _steps(monkeypatch, statements: list[str] | None = None) -> Iterator[list[int]]:
    """The SQLite virtual-machine steps of every read of the controller's records, and with ``statements`` each
    statement those reads ran."""
    steps = [0]
    connect = sqlite3.connect

    def counted(*args, **kwargs):
        db = connect(*args, **kwargs)

        def step() -> int:
            steps[0] += 1
            return 0

        db.set_progress_handler(step, 1)
        if statements is not None:
            db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(session_module, "sqlite3", SimpleNamespace(connect=counted, Connection=sqlite3.Connection))
    yield steps


def test_a_plan_check_with_no_live_session_reads_only_the_records_in_proportion_to_its_attempts(tmp_path, monkeypatch):
    """Caught: a plan check asked the home backend while no session was live, which kept the home backend running
    beside every open project; or its read of the records grew with other projects' records or closed sessions.
    Varies what is asked (this project's attempts), the rest (other projects) and the history (closed sessions)."""
    sizes = {
        "small": dict(asked=2, others=2, closed=2),
        "asked": dict(asked=40, others=2, closed=2),
        "rest": dict(asked=2, others=400, closed=2),
        "history": dict(asked=2, others=2, closed=400),
    }
    steps: dict[str, int] = {}
    for name, size in sizes.items():
        root, store = tmp_path / name, tmp_path / name / "store"
        root.mkdir()
        _records(root, store, **size)
        owner = _Owner((root,))
        remote = ProjectRemoteRuns(owner)
        reviewed = SimpleNamespace(project_id=PROJECT, store_path=store, plan=SimpleNamespace(runs=()))
        with _steps(monkeypatch) as counted:
            attempts, openings = remote.plan_facts(reviewed)
        monkeypatch.undo()
        assert len(attempts) == size["asked"] and openings == {}, name
        assert owner.asked == 0, ("a plan check with no live session asked the home backend", name)
        steps[name] = counted[0]
    assert steps["rest"] <= steps["small"] * 1.1 + 50, ("the read grew with other projects", steps)
    assert steps["history"] <= steps["small"] * 1.1 + 50, ("the read grew with closed sessions", steps)
    assert steps["asked"] > steps["small"], steps


def test_a_plan_check_reads_the_records_through_their_indexes_by_project(tmp_path, monkeypatch):
    """Caught: a plan check scanned a table of the controller's records whole, so its cost grew with every project's
    sessions however few its own were."""
    store = tmp_path / "store"
    driver = _Driver(tmp_path)
    VenueHistory(driver)
    _create_journal(driver)
    _held(VenueHistory(driver), PROJECT, store, "asked")
    remote = ProjectRemoteRuns(_Owner((tmp_path,)))
    reviewed = SimpleNamespace(project_id=PROJECT, store_path=store, plan=SimpleNamespace(runs=()))
    statements: list[str] = []
    with _steps(monkeypatch, statements):
        remote.plan_facts(reviewed)
    monkeypatch.undo()
    tables = ("session_custody", "session_delegations", "session_openings", "sessions")
    reads = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT") and any(t in sql for t in tables)]
    assert len(reads) >= 3, reads
    with driver.connection() as db:
        for sql in reads:
            plan = [detail for *_, detail in db.execute(f"EXPLAIN QUERY PLAN {sql}")]
            # A scan reads only what is unsettled: approved openings not yet submitted, or closing.
            unsettled = ("session_delegations_unsubmitted", "session_openings_closing", "sqlite_")
            assert not [
                step for step in plan if step.startswith("SCAN") and not any(index in step for index in unsettled)
            ], (sql, plan)


def test_a_plan_check_with_a_live_session_asks_once_and_follows_until_none_is(tmp_path, monkeypatch):
    """Caught: a live session's rows read stale facts, every plan check asked the home backend again, or the
    following outlived the session."""
    from feedbax.contracts.jobs import RemoteOpening
    from feedbax.web.services import remote_runs as module

    owner = _Owner((tmp_path,))
    owner.document = owner.document.model_copy(update={"openings": [RemoteOpening.model_construct()]})
    remote = ProjectRemoteRuns(owner)
    reviewed = SimpleNamespace(project_id=PROJECT, store_path=tmp_path / "store", plan=SimpleNamespace(runs=()))
    monkeypatch.setattr(module, "recorded_live_sessions", lambda root: (object(),))
    monkeypatch.setattr(module, "remote_facts", lambda state, held=(), failed=(): {})
    remote.plan_facts(reviewed)
    wait_until(lambda: remote.followed_version == 0 or None)
    remote.plan_facts(reviewed)
    assert owner.asked == 2, "one state, then one follow, and nothing for the second check"
    owner.document = owner.document.model_copy(update={"openings": []})
    owner.move()
    wait_until(lambda: not owner.followers or None)
    assert remote.followed_version is None


def test_an_idle_project_asks_nothing_and_showing_the_machines_follows_once(tmp_path):
    """Caught: a project backend asked the home backend on a schedule, or a shown view asked once per change."""
    owner = _Owner((tmp_path,))
    remote = ProjectRemoteRuns(owner)
    cursor = remote.journal.cursor
    assert owner.asked == 0 and remote.journal.appends(cursor, 0.3).appends == ()
    with remote.shown():
        wait_until(lambda: remote.followed_version == 0 or None)
        owner.move()
        owner.move()
        wait_until(lambda: remote.followed_version == 2 or None)
        assert owner.asked == 1
        moves = remote.journal.appends(cursor, 0).appends
        assert sum(MACHINES in append.names for append in moves) == 3
    assert not owner.followers and remote.followed_version is None


def test_a_held_record_ends_when_dismissed_or_when_its_request_later_succeeds_here(tmp_path):
    """Caught: a dismissed attempt, or a failed one whose request a later attempt collected, still read as failed."""
    store = tmp_path / "store"
    history = _records(tmp_path, store, asked=2, others=0, closed=0)
    assert [held.attempt["id"] for held in recorded_held(tmp_path, PROJECT, store)] == ["asked-0", "asked-1"]
    history.dismiss("asked-0")
    assert [held.attempt["id"] for held in recorded_held(tmp_path, PROJECT, store)] == ["asked-1"]
    succeeded = interrupted("later") | {
        "project": PROJECT, "state": "succeeded", "outcome": {"outcome": "succeeded"},
    }
    history.record_custody(uuid4(), succeeded, store=store, sha256="1" * 64)
    assert recorded_held(tmp_path, PROJECT, store) == ()


def test_a_window_reads_the_machines_only_while_it_shows_them(tmp_path):
    """Caught: Activity of this Mac asked the home backend though no window showed the machines, which kept the home
    backend running beside every open window; or showing them did not ask it."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from feedbax.contracts.jobs import StudioCursor, StudioJobSnapshot
    from feedbax.web.api import jobs

    owner = _Owner((tmp_path,))
    app = FastAPI()
    app.include_router(jobs.router)
    app.state.remote_runs = ProjectRemoteRuns(owner)
    app.state.job_activity = SimpleNamespace(snapshot=lambda project=None: StudioJobSnapshot(
        jobs=[], unreadable=[], cursor=StudioCursor(instance="here", position=0), sessions=[],
    ))
    with TestClient(app) as client:
        assert client.get("/api/jobs").status_code == 200
        assert owner.asked == 0
        assert client.get("/api/jobs", params={"machines": True}).status_code == 200
        assert owner.asked == 1
