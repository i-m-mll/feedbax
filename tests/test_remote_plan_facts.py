"""A project's plan reads the machines from the controller's records, and asks the home backend only while a
session is live or a window shows the machines."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from feedbax.desktop.__main__ import main as desktop_main
from feedbax.desktop.release import AppPaths
from feedbax.contracts.effective_success import predecessor_data
from feedbax.contracts.jobs import JobStatus
from feedbax.contracts.project_resolution import RunKey
import feedbax.orchestration.session as session_module
from feedbax.orchestration.session import RECORDS_VERSION, now_ms, recorded_held, recorded_live_sessions
from feedbax.orchestration.session_jobs import recorded_failed_openings
from feedbax.orchestration.venue_history import VenueHistory, staged_live_sessions
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import run_ref_name, run_value
from feedbax.web.services.project_plan import MACHINES
from feedbax.web.services.remote_runs import ProjectRemoteRuns
from tests.support.desktop_idle_remote import Controller
from tests.support.host import wait_until
from tests.support.failed_openings import CountedOwner, FailedOpenings
from tests.support.held import REQUEST, as_release, interrupted

PROJECT = "project"


def _held(history: VenueHistory, project: str, store: Path, attempt: str) -> None:
    history.record_custody(uuid4(), interrupted(attempt) | {"project": project}, store=store, sha256="0" * 64)


def _dismissing(controller: FailedOpenings, store: Path):
    """Dismiss on a row of a train step of this project, through the window's route; the route's status."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from feedbax.web.api import jobs

    app = FastAPI()
    app.include_router(jobs.router)
    app.state.remote_runs = ProjectRemoteRuns(CountedOwner((controller.driver.root,), controller.openings))
    app.state.project_folders = SimpleNamespace(
        project_id=lambda project: project,
        read_authored_snapshot=lambda project, revision: SimpleNamespace(store_path=store),
    )
    client = TestClient(app)
    return lambda row: client.post(
        f"/api/projects/{PROJECT}/runs/dismiss", json={"variant": "main", "step": "train", "row": row},
    ).status_code


def _records(root: Path, store: Path, *, asked: int, others: int, closed: int) -> FailedOpenings:
    """A controller whose records hold ``asked`` ended attempts of this project, ``others`` of other projects and as
    many of their failed openings, ``closed`` closed sessions, and ``closed`` failed openings of this project that
    ended: half approved again by a later opening of the same row, half dismissed. One failed opening of this project
    has not ended."""
    controller = FailedOpenings(root)
    dismiss = _dismissing(controller, store)
    for index in range(asked):
        _held(controller.history, PROJECT, store, f"asked-{index}")
    for index in range(others):
        _held(controller.history, f"other-{index}", store, f"other-{index}")
        controller.failed(f"other-{index}", store, "row")
    for index in range(closed):
        if index % 2:
            controller.failed(PROJECT, store, f"dismissed-{index}")
            assert dismiss(f"dismissed-{index}") == 204
        else:
            controller.failed(PROJECT, store, "again")
    controller.failed(PROJECT, store, "again")
    with controller.driver.connection() as db:
        db.executemany(
            "INSERT INTO sessions VALUES (?, ?, '')",
            ((str(uuid4()), json.dumps({"phase": "closed"})) for _ in range(closed)),
        )
    return controller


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
    beside every open project; or its read of the records grew with other projects' records, closed sessions, or
    failed openings that were dismissed or approved again. Varies what is asked (this project's attempts), the rest
    (other projects) and the history (closed sessions and ended failed openings)."""
    sizes = {
        "small": dict(asked=2, others=2, closed=2),
        "asked": dict(asked=40, others=2, closed=2),
        "rest": dict(asked=2, others=400, closed=2),
        "history": dict(asked=2, others=2, closed=400),
    }
    steps: dict[str, int] = {}
    for name, size in sizes.items():
        root, store = tmp_path / name, tmp_path / name / "store"
        _records(root, store, **size)
        owner = CountedOwner((root,))
        remote = ProjectRemoteRuns(owner)
        reviewed = SimpleNamespace(project_id=PROJECT, store_path=store, plan=SimpleNamespace(runs=()))
        with _steps(monkeypatch) as counted:
            attempts, openings = remote.plan_facts(reviewed)
        monkeypatch.undo()
        assert len(attempts) == size["asked"] and openings == {}, name
        (shown,) = recorded_failed_openings(root, PROJECT, store)
        assert [row.key.row for row in shown.rows] == ["again"], name
        assert owner.asked == 0, ("a plan check with no live session asked the home backend", name)
        steps[name] = counted[0]
    assert steps["rest"] <= steps["small"] * 1.1 + 50, ("the read grew with other projects", steps)
    assert steps["history"] <= steps["small"] * 1.1 + 50, ("the read grew with closed sessions", steps)
    assert steps["asked"] > steps["small"], steps


def test_an_observe_reads_the_openings_in_proportion_to_those_shown(tmp_path, monkeypatch):
    """Caught: the home backend's observe read every approved opening the controller ever recorded, so its cost grew
    with openings that had ended, dismissed or approved again, of this project or of others. Varies what is shown
    (this project's failed openings), the rest (other projects' ended openings) and the history (this project's)."""
    from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
    from tests.support.session_venue import ENVIRONMENT

    def observed(root: Path, *, shown: int, others_ended: int, ended: int) -> int:
        store = root / "store"
        controller = FailedOpenings(root)
        for project, rows, keep in ((PROJECT, ended, 0), ("other", others_ended, 0), (PROJECT, shown, shown)):
            for index in range(rows):
                controller.failed(project, store, f"{project}-{index}-{keep}")
                if not keep:
                    controller.openings.dismiss(project, store, RunKey("main", "train", f"{project}-{index}-{keep}"))
        venue = StudioVenue(
            controller.driver, ENVIRONMENT, lambda *_: pytest.fail("no Host is reached"), 90,
            lambda request: StudioVenueQuote(controller.provider.hourly_microusd(request)),
        )
        remote = StudioRemoteRuns((controller.profile,), (venue,), attest=lambda *_: pytest.fail("nothing is approved"))
        with _steps(monkeypatch) as counted:
            remote.observe(None)
        monkeypatch.undo()
        document = remote.state()
        assert document is not None and len(document.openings) == shown
        return counted[0]

    steps = {
        name: observed(tmp_path / name, **size) for name, size in {
            "small": dict(shown=2, others_ended=2, ended=2),
            "shown": dict(shown=40, others_ended=2, ended=2),
            "rest": dict(shown=2, others_ended=300, ended=2),
            "history": dict(shown=2, others_ended=2, ended=300),
        }.items()
    }
    assert steps["rest"] <= steps["small"] * 1.1 + 50, ("the read grew with other projects' ended openings", steps)
    assert steps["history"] <= steps["small"] * 1.1 + 50, ("the read grew with ended openings", steps)
    assert steps["shown"] > steps["small"], steps


def test_a_plan_check_reads_the_records_through_their_indexes_by_project(tmp_path, monkeypatch):
    """Caught: a plan check scanned a table of the controller's records whole, so its cost grew with every project's
    sessions however few its own were."""
    store = tmp_path / "store"
    controller = FailedOpenings(tmp_path)
    driver = controller.driver
    _held(controller.history, PROJECT, store, "asked")
    controller.failed(PROJECT, store, "row")
    remote = ProjectRemoteRuns(CountedOwner((tmp_path,)))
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
    following outlived the session, as when its opening failed."""
    from feedbax.contracts.jobs import RemoteOpening, RemoteOpeningRow
    from feedbax.web.services import remote_runs as module

    def opening(status: JobStatus) -> RemoteOpening:
        return RemoteOpening.model_construct(rows=[RemoteOpeningRow.model_construct(status=status)])

    owner = CountedOwner((tmp_path,))
    owner.document = owner.document.model_copy(update={"openings": [opening(JobStatus.STARTING)]})
    remote = ProjectRemoteRuns(owner)
    reviewed = SimpleNamespace(project_id=PROJECT, store_path=tmp_path / "store", plan=SimpleNamespace(runs=()))
    monkeypatch.setattr(module, "recorded_live_sessions", lambda root, at_ms: (object(),))
    monkeypatch.setattr(module, "remote_facts", lambda state, held=(), failed=(): {})
    remote.plan_facts(reviewed)
    wait_until(lambda: remote.followed_version == 0 or None)
    remote.plan_facts(reviewed)
    assert owner.asked == 2, "one state, then one follow, and nothing for the second check"
    owner.document = owner.document.model_copy(update={"openings": [opening(JobStatus.FAILED)]})
    owner.move()
    wait_until(lambda: not owner.followers or None)
    assert remote.followed_version is None


def test_an_idle_project_asks_nothing_and_showing_the_machines_follows_once(tmp_path):
    """Caught: a project backend asked the home backend on a schedule, or a shown view asked once per change."""
    owner = CountedOwner((tmp_path,))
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


def test_a_held_record_ends_when_dismissed_or_when_a_later_result_of_its_request_stands_at_the_next_read(tmp_path):
    """Caught: a dismissed attempt, or a failed one whose request then had a result in the Store, made here or
    collected, still read as held, so Resume was offered for it and the project's held records grew without end; or
    an attempt admitted over the result that still stands, a Run Again, was no longer held for a Resume."""
    store = tmp_path / "store"
    history = _records(tmp_path, store, asked=2, others=0, closed=0).history
    result = ImmutableArtifactBlobProvider(store)
    made = result.store_object(b"a result made here")
    over = interrupted("over")
    history.record_custody(
        uuid4(), over | {"project": PROJECT, "data": over["data"] | predecessor_data(made)}, store=store, sha256="0" * 64,
    )
    assert [held.attempt["id"] for held in recorded_held(tmp_path, PROJECT, store)] == ["asked-0", "asked-1", "over"]
    history.dismiss("asked-0")
    assert [held.attempt["id"] for held in recorded_held(tmp_path, PROJECT, store)] == ["asked-1", "over"]
    history.end_resulted(PROJECT, store)
    assert [held.attempt["id"] for held in recorded_held(tmp_path, PROJECT, store)] == ["asked-1", "over"]
    assert result.compare_and_swap_ref(run_ref_name(REQUEST), expected=None, replacement=run_value(made))
    assert [held.attempt["id"] for held in recorded_held(tmp_path, PROJECT, store)] == ["asked-1", "over"]
    history.end_resulted(PROJECT, store)
    assert [held.attempt["id"] for held in recorded_held(tmp_path, PROJECT, store)] == ["over"]


def test_a_failed_openings_row_ends_when_dismissed_or_approved_again(tmp_path):
    """Caught: a row whose opening failed stayed failed after Dismiss, or after a later opening of the same row was
    approved, and every read of the openings kept reading it."""
    store = tmp_path / "store"
    controller = FailedOpenings(tmp_path)
    first = controller.failed(PROJECT, store, "a")
    with controller.driver.connection() as db:
        db.execute("UPDATE session_delegations SET request=json_set(request, '$.run_keys', json(?)) WHERE session=?", (
            json.dumps([{"variant": "main", "step": "train", "row": row} for row in ("a", "b")]), str(first),
        ))
        db.execute("UPDATE session_delegations SET request=json_set(request, '$.request_ids', json(?)) WHERE session=?", (
            json.dumps([REQUEST, REQUEST]), str(first),
        ))

    def shown() -> list[tuple[UUID, str]]:
        return [
            (opening.request.id, row.key.row)
            for opening in recorded_failed_openings(tmp_path, PROJECT, store) for row in opening.rows
        ]

    assert shown() == [(first, "a"), (first, "b")]
    again = controller.failed(PROJECT, store, "a")
    assert shown() == [(first, "b"), (again, "a")]
    assert controller.openings.dismiss(PROJECT, store, RunKey("main", "train", "b")) == (REQUEST,)
    assert controller.openings.dismiss(PROJECT, store, RunKey("main", "train", "b")) == ()
    assert shown() == [(again, "a")]
    assert controller.openings.dismiss(PROJECT, store, RunKey("main", "train", "a")) == (REQUEST,)
    assert shown() == []


def test_a_window_reads_the_machines_only_while_it_shows_them(tmp_path):
    """Caught: Activity of this Mac asked the home backend though no window showed the machines, which kept the home
    backend running beside every open window; or showing them did not ask it."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from feedbax.contracts.jobs import StudioCursor, StudioJobSnapshot
    from feedbax.web.api import jobs

    owner = CountedOwner((tmp_path,))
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


@pytest.mark.parametrize("machines", [True, False])
def test_an_earlier_job_that_a_machine_continues_arrives_without_resume_where_the_machines_are_shown(tmp_path, machines):
    """Caught: a job read after the first answer offers Resume again though the window, which shows the machines, was
    told that a machine continues it; or a window that shows only this Mac asks the home backend for that."""
    import asyncio
    from contextlib import nullcontext

    from fastapi import FastAPI

    from feedbax.contracts.jobs import RemoteOpening, RemoteOpeningRow, StudioActivityJob
    from feedbax.feeds import Journal
    from feedbax.web.api import jobs
    from feedbax.web.services.job_activity import EarlierRows
    from tests.support.event_stream import frames_until, opened_at

    def stopped(name: str) -> StudioActivityJob:
        return StudioActivityJob(
            job_id=name, project_id=PROJECT, request_id=name, kind="train", run_key=name, stage_id="train",
            scenario_id="default", label=name, coordinates={}, status=JobStatus.STOPPED, submitted_at_ms=0,
            ended_at_ms=1, allowed_actions=["resume"], can_resume=True, seen=True,
        )

    owner = CountedOwner((tmp_path,))
    owner.document = owner.document.model_copy(update={"openings": [RemoteOpening.model_construct(
        session_id=uuid4(), project=PROJECT, store=str(tmp_path), profile="pod", continues="continued",
        rows=[RemoteOpeningRow.model_construct(status=JobStatus.STARTING, job_id="after", request_id="continued")],
    )]})
    app = FastAPI()
    app.include_router(jobs.router)
    app.state.remote_runs = ProjectRemoteRuns(owner)
    app.state.project_uses = SimpleNamespace(held=lambda folders: nullcontext())
    app.state.journal = Journal("here", 8)
    query = opened_at(app) + f"&project={PROJECT}" + ("&machines=true" if machines else "")
    app.state.journal.append((), {"jobs:earlier": EarlierRows((stopped("continued"), stopped("ended")), {})})
    frames = asyncio.run(frames_until(
        app, query, lambda frames: any(frame.event == "earlier_jobs" for frame in frames),
    ))
    (sent,) = (frame.data for frame in frames if frame.event == "earlier_jobs")
    resumes = {job["job_id"]: job["allowed_actions"] for job in sent["jobs"]}
    assert resumes == {"continued": [] if machines else ["resume"], "ended": ["resume"]}
    assert (owner.asked > 0) == machines


def test_records_of_an_earlier_release_are_brought_up_to_date_by_the_home_backend_asked_once(tmp_path):
    """Caught: a plan check over records an earlier release wrote failed on the columns they lack, or upgraded them
    itself on every check, rather than asking the home backend, which brings them up to date when it starts."""
    store = tmp_path / "store"
    controller = FailedOpenings(tmp_path)
    failed = controller.failed(PROJECT, store, "row")
    as_release(tmp_path / "sessions.sqlite3", 2)

    class Starting(CountedOwner):
        def state(self, after: int | None = None, wait: float = 0):
            VenueHistory(controller.driver)
            return super().state(after, wait)

    owner = Starting((tmp_path,))
    remote = ProjectRemoteRuns(owner)
    reviewed = SimpleNamespace(project_id=PROJECT, store_path=store, plan=SimpleNamespace(runs=()))
    remote.plan_facts(reviewed)
    remote.plan_facts(reviewed)
    assert owner.asked == 1
    (shown,) = recorded_failed_openings(tmp_path, PROJECT, store)
    assert shown.request.id == failed and [row.status for row in shown.rows] == [JobStatus.FAILED]


def _old_records(root: Path, version: int):
    """The controller records at ``root`` as release ``version`` wrote them, holding: an open session, a closing one
    and an approved opening (live), a closed session and a failed opening still marked closing (not live), and four
    attempts' custody rows in one Store: a success of this request (the Store's), a success that is not (held), an
    interrupted attempt and a running one. Returns what the current records read from the same rows before they were
    rewritten, the Store, the id of the interrupted attempt, and each attempt's `ended` after an upgrade."""
    controller = Controller(root)
    controller.record("open"), controller.record("closing"), controller.opening()
    controller.record("closed"), controller.opening(failure="No machine of this kind is free.")
    store = root.parent / "store"
    history = VenueHistory(controller.driver)
    session = uuid4()
    for attempt, state, outcome in (
        ("collected", "succeeded", None), ("changed", "succeeded", {"error": "result_changed_here"}),
        ("interrupted", "interrupted", None), ("running", "running", None),
    ):
        history.record_custody(
            session, interrupted(attempt) | {"state": state, "outcome": outcome}, store=store, sha256="0" * 64,
        )
    current = recorded_live_sessions(root, now_ms())
    database = root / "sessions.sqlite3"
    as_release(database, version)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE session_openings SET close_reason='The opening failed.' WHERE failure IS NOT NULL")
        if version == 2:
            db.execute("UPDATE session_custody SET ended=1 WHERE attempt='interrupted'")
    ended = {"collected": 1, "changed": 0, "interrupted": int(version == 2), "running": 0}
    return current, store, ended


@pytest.mark.parametrize("version", [1, 2])
def test_an_earlier_release_records_with_live_sessions_are_read_by_the_installer_without_writing(tmp_path, version):
    """Caught: the installer's question over the records an earlier release wrote missed a live session (a closing one,
    an approved opening, a failed opening still marked closing) or wrote to them beside the running Service."""
    current, _, _ = _old_records(tmp_path / "controller", version)
    assert sorted(live.phase for live in current) == ["approved", "closing", "open"]
    database = tmp_path / "controller" / "sessions.sqlite3"
    recorded = database.read_bytes()
    assert staged_live_sessions(tmp_path / "controller", now_ms()) == current
    assert database.read_bytes() == recorded


@pytest.mark.parametrize("version", [1, 2])
def test_an_earlier_release_records_with_live_sessions_are_upgraded_by_the_home_backend(tmp_path, version):
    """Caught: the home backend's upgrade of the records an earlier release wrote lost or invented a live session,
    left a failed opening closing, or ended a held attempt (version 1: ended the wrong custody rows)."""
    root = tmp_path / "controller"
    current, store, ended = _old_records(root, version)
    Controller(root)
    database = root / "sessions.sqlite3"
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == RECORDS_VERSION
        assert dict(db.execute("SELECT attempt, ended FROM session_custody")) == ended
        assert db.execute("SELECT count(*) FROM session_openings WHERE close_reason IS NOT NULL").fetchone()[0] == 0
    assert recorded_live_sessions(root, now_ms()) == current
    held = {item.attempt["id"] for item in recorded_held(root, PROJECT, store)}
    assert held == {attempt for attempt in ("changed", "interrupted") if not ended[attempt]}


@pytest.fixture
def in_process_main(monkeypatch):
    """`feedbax.desktop.__main__.main` called in this process: its environment and umask changes are undone."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    umask = os.umask(0)
    os.umask(umask)
    yield
    os.umask(umask)


def _main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["feedbax.desktop", *argv])
    desktop_main()


def test_live_sessions_are_asked_at_a_home_without_a_release_and_the_other_release_actions_are_refused(
    tmp_path, monkeypatch, capsys, in_process_main,
):
    """Caught: `--home` refused `live-sessions` (a rehearsal over a copy's home could not ask the installer's question),
    wrote to the records it read, or accepted `paths` or `retire-host`, which need a release."""
    root = AppPaths.resolve(instance_root=tmp_path).runpod_controller
    current, _, _ = _old_records(root, 1)
    database = root / "sessions.sqlite3"
    recorded = database.read_bytes()
    _main(monkeypatch, "--home", str(tmp_path), "live-sessions")
    assert sorted(json.loads(capsys.readouterr().out)["sessions"]) == sorted(str(live.request.id) for live in current)
    assert database.read_bytes() == recorded
    for action in ("paths", "retire-host"):
        with pytest.raises(SystemExit) as refused:
            _main(monkeypatch, "--home", str(tmp_path), action)
        assert refused.value.code == 2
