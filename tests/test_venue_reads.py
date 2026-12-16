"""A poll of a machine's Host keeps each job's latest frame and the last lines of its log, read through the Host's
`job_frame` and `job_log`, one read for each job that changed; Studio's log read answers a machine's job from what is
kept, waiting for a poll to keep more."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
from types import SimpleNamespace
import sqlite3
from pathlib import Path
from threading import Condition, Event
from typing import Any, cast

from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedbax.host import logs
from feedbax.orchestration import venue_history
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_history import VenueHistory
from feedbax.web.api import jobs
from feedbax.web.app import create_app
from feedbax.web.services.remote_runs import StudioRemoteRuns
from tests.support.hang import HANG_SECONDS

SESSION = "6d1c2b8e-0000-4000-8000-000000000001"
TRAIN, EVALUATE, OLD = "train", "evaluate", "old"
FRAME = {"job_id": TRAIN, "completed_updates": 4, "trajectory": {"effector": [[0.0, 1.0]]}}


class _Driver:
    def __init__(self, root: Path) -> None:
        self.root = root

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.root / "sessions.sqlite3")) as db, db:
            yield db


class _VenueHost:
    """A machine's Host: scripted events and job states, logs read from real delivery files."""

    def __init__(self, deliveries: Path) -> None:
        self.deliveries = deliveries
        self.position = 0
        self.notices: list[dict] = []
        self.states = {TRAIN: "running", EVALUATE: "running", OLD: "succeeded"}
        self.reads: list[tuple[str, str]] = []

    def print(self, job: str, text: bytes) -> None:
        file = self.deliveries / job / "1" / logs.FILE
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("ab") as stream:
            stream.write(text)

    def notice(self, job: str, kind: str) -> None:
        self.position += 1
        self.notices.append({
            "cursor": self.position, "job_id": job, "project": "p", "requests": [job], "kind": kind, "data": {}, "time": 0,
        })

    def ping(self):
        return {"stream_id": "stream"}

    def events(self, before, *, limit, wait):
        page = [event for event in self.notices if event["cursor"] > before["position"]]
        return {"cursor": {"instance": "stream", "position": self.position}, "events": page}

    def jobs_snapshot(self, *, include_launch, job_ids=None):
        self.reads.append(("rows", tuple(job_ids) if job_ids is not None else None))
        return {
            "cursor": {"instance": "stream", "position": self.position},
            "jobs": [{"id": job, "state": state} for job, state in self.states.items() if job_ids is None or job in job_ids],
        }

    def job_frame(self, job_id):
        self.reads.append(("frame", job_id))
        return FRAME if job_id == TRAIN else None

    def job_log(self, job_id, *, start=None, limit=logs.LIMIT, wait=0):
        self.reads.append(("log", job_id))
        return logs.read(self.deliveries / job_id, start, limit)


def _session(tmp_path: Path) -> tuple[SessionJobs, _VenueHost]:
    host = _VenueHost(tmp_path / "deliveries")
    session = SessionJobs.__new__(SessionJobs)
    session.session_id = SESSION
    session.host = cast(Any, host)
    session.history = VenueHistory(cast(Any, _Driver(tmp_path)))
    return session, host


def _kept(session: SessionJobs, job: str) -> logs.LogPart:
    part = session.history.log(job)
    assert part is not None
    return part


def test_a_poll_keeps_the_frame_and_the_log_of_each_job_that_changed_with_one_read_each(tmp_path):
    session, host = _session(tmp_path)
    host.print(TRAIN, b"epoch 1\n")
    host.print(EVALUATE, "évaluation\n".encode())
    host.print(OLD, b"long ago\n")
    host.notice(TRAIN, "frame")
    host.notice(TRAIN, "progress")

    session.poll()
    assert sorted(host.reads) == [("frame", TRAIN), ("log", EVALUATE), ("log", TRAIN), ("rows", None)]
    assert session.history.frame(TRAIN) == FRAME
    assert session.history.frame(EVALUATE) is None
    assert _kept(session, TRAIN)["text"] == "epoch 1\n"
    assert _kept(session, EVALUATE)["text"] == "évaluation\n"
    assert session.history.log(OLD) is None

    # The Train prints and the Evaluate ends: each log is read on from where it was kept, and no frame is read.
    host.reads.clear()
    host.print(TRAIN, b"epoch 2\n")
    host.print(EVALUATE, b"done\n")
    host.states[EVALUATE] = "succeeded"
    host.notice(EVALUATE, "terminal")
    session.poll()
    assert sorted(host.reads) == [("log", EVALUATE), ("log", TRAIN), ("rows", (EVALUATE,))]
    assert session.history.log(TRAIN) == {"text": "epoch 1\nepoch 2\n", "start": 0, "end": 16}
    assert _kept(session, EVALUATE)["text"] == "évaluation\ndone\n"

    # The Train ends, and once its notice is kept, an ended job with no notice is not read again.
    host.states[TRAIN] = "succeeded"
    host.notice(TRAIN, "terminal")
    session.poll()
    host.reads.clear()
    session.poll()
    assert host.reads == []


class _Waits(Condition):
    """The poll's condition, telling the test when a read has begun to wait on it."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting = Event()

    def wait(self, timeout=None):
        self.waiting.set()
        return super().wait(timeout)


class _Machines:
    """Studio's remote runs, as far as the log read asks them."""

    def __init__(self, history: VenueHistory) -> None:
        self.history = history

    def venue_log(self, job_id, *, start, limit, wait):
        return self.history.log(job_id, start, limit, wait)

    def venue_run_events(self, job_id):
        return StudioRemoteRuns.venue_run_events(cast(Any, SimpleNamespace(_history={None: self.history})), job_id)


def test_a_machines_job_is_read_from_its_kept_log_and_a_waiting_read_returns_when_a_poll_keeps_more(
    tmp_path, monkeypatch,
):
    waits = _Waits()
    monkeypatch.setattr(venue_history, "_recorded", waits)
    session, host = _session(tmp_path)
    host.states = {TRAIN: "running"}
    host.print(TRAIN, b"epoch 1\n")
    session.poll()
    app = FastAPI()
    app.include_router(jobs.router)
    app.state.remote_runs = _Machines(session.history)
    app.state.job_service = SimpleNamespace(host=SimpleNamespace(jobs=lambda **_: []))
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        assert client.get(f"/api/jobs/{TRAIN}/log").json() == {"text": "epoch 1\n", "start": 0, "end": 8}
        waiting = pool.submit(client.get, f"/api/jobs/{TRAIN}/log", params={"start": 8, "wait": 10})
        assert waits.waiting.wait(HANG_SECONDS)
        host.print(TRAIN, b"epoch 2\n")
        session.poll()
        assert waiting.result(HANG_SECONDS).json() == {"text": "epoch 2\n", "start": 8, "end": 16}

        # More printed between polls than one read returns: the kept log is the machine's last lines, not a lagging part.
        lines = b"".join(b"line %06d\n" % n for n in range(20_000))
        host.print(TRAIN, lines)
        session.poll()
        tail = client.get(f"/api/jobs/{TRAIN}/log").json()
        assert tail["end"] == 16 + len(lines) and tail["text"].endswith("line 019999\n")
        assert tail["text"].startswith("line ") and len(tail["text"].encode()) == tail["end"] - tail["start"]


def test_a_machines_run_keeps_its_events_by_its_id_once_the_machine_closed_and_an_unknown_run_is_refused(
    tmp_path, inline_host,
):
    """Caught: the events of a run collected from a machine answered only while that machine is listed, mixed with
    another run's, or empty for an id that names no run."""
    session, host = _session(tmp_path)
    for job, kind in ((TRAIN, "queued"), (EVALUATE, "queued"), (TRAIN, "assigned"), (TRAIN, "terminal")):
        host.notice(job, kind)
    session.poll()
    app = create_app(projects_dir=tmp_path / "projects", host=inline_host)
    with TestClient(app) as client:
        app.state.remote_runs = _Machines(VenueHistory(session.history.driver))
        events = client.get(f"/api/jobs/{TRAIN}/events")
        assert events.status_code == 200, events.text
        shown = events.json()["events"]
        assert [(event["job_id"], event["kind"], event["venue"]["stream_id"]) for event in shown] == [
            (TRAIN, kind, "stream") for kind in ("queued", "assigned", "terminal")
        ]
        unknown = client.get("/api/jobs/unknown/events")
        assert (unknown.status_code, unknown.json()["refusals"]) == (422, [{"code": "job_missing", "job": "unknown"}])


def test_log_events_mirrored_before_logs_were_kept_become_each_jobs_kept_log(tmp_path):
    with closing(sqlite3.connect(tmp_path / "sessions.sqlite3")) as db, db:
        db.execute("CREATE TABLE session_events(session TEXT NOT NULL, cursor INTEGER NOT NULL, event TEXT NOT NULL, PRIMARY KEY(session, cursor))")
        rows = [(3, TRAIN, "log", "second"), (1, TRAIN, "log", "first"), (2, TRAIN, "progress", None), (4, EVALUATE, "log", "only")]
        db.executemany("INSERT INTO session_events VALUES (?, ?, ?)", (
            (SESSION, cursor, json.dumps({"cursor": cursor, "job_id": job, "kind": kind, "data": {"line": line}}))
            for cursor, job, kind, line in rows
        ))
    history = VenueHistory(cast(Any, _Driver(tmp_path)))
    assert history.log(TRAIN) == {"text": "first\nsecond\n", "start": 0, "end": 13}
    assert history.log(EVALUATE) == {"text": "only\n", "start": 0, "end": 5}
    with closing(sqlite3.connect(tmp_path / "sessions.sqlite3")) as db:
        kinds = [json.loads(event)["kind"] for (event,) in db.execute("SELECT event FROM session_events")]
    assert kinds == ["progress"]


class _MacHost:
    """This Mac's Host as the frame read asks it: each job's own frame and the attempt it continues."""

    def __init__(self, continues: dict[str, str | None], frames: dict[str, dict]) -> None:
        self.continues, self.frames = continues, frames

    def job_frame(self, job_id):
        return self.frames.get(job_id)

    def jobs(self, *, job_id):
        return [{"id": job_id, "continues": self.continues[job_id]}] if job_id in self.continues else []


def _frame_read(host: _MacHost, machine_frames: dict[str, dict], job: str) -> dict | None:
    app = FastAPI()
    app.include_router(jobs.router)
    app.state.job_service = SimpleNamespace(host=host)
    app.state.remote_runs = SimpleNamespace(venue_frame=machine_frames.get)
    with TestClient(app) as client:
        return client.get(f"/api/jobs/{job}/frame").json()["frame"]


def test_a_resume_here_of_a_machines_attempt_shows_that_attempts_last_frame_until_its_own_first_update():
    # `machine` ran on a machine and has no row here; `first` and `second` are Resumes made here, one after the other.
    host = _MacHost({"first": "machine", "second": "first", "alone": None}, {})
    on_machine = {"machine": {"job_id": "machine", "completed_updates": 12, "trajectory": {}}}
    assert _frame_read(host, on_machine, "first") == on_machine["machine"]
    assert _frame_read(host, on_machine, "second") == on_machine["machine"]

    # Its own frame, once it has one, is shown instead, and a job of this Mac that continues nothing asks no machine.
    own = {"job_id": "first", "completed_updates": 16, "trajectory": {}}
    assert _frame_read(_MacHost(host.continues, {"first": own}), on_machine, "first") == own
    assert _frame_read(host, on_machine, "alone") is None

    # A job a machine ran, with no row here, is answered as last observed there.
    assert _frame_read(host, on_machine, "machine") == on_machine["machine"]
    assert _frame_read(host, on_machine, "unknown") is None
