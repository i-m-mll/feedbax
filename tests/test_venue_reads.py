"""A poll of a machine's Host keeps each job's latest frame and the last lines of its log, read through the Host's
`job_frame` and `job_log`, one read for each job that changed."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
import sqlite3
from pathlib import Path
from typing import Any, cast

from feedbax.host import logs
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_history import VenueHistory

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
            "cursor": self.position, "job_id": job, "project": "p", "request": job, "kind": kind, "data": {}, "time": 0,
        })

    def ping(self):
        return {"stream_id": "stream"}

    def events(self, before, *, limit, wait):
        page = [event for event in self.notices if event["cursor"] > before["position"]]
        return {"cursor": {"instance": "stream", "position": self.position}, "events": page}

    def jobs_snapshot(self, *, include_launch):
        return {
            "cursor": {"instance": "stream", "position": self.position},
            "jobs": [{"id": job, "state": state} for job, state in self.states.items()],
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
    assert sorted(host.reads) == [("frame", TRAIN), ("log", EVALUATE), ("log", TRAIN)]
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
    assert sorted(host.reads) == [("log", EVALUATE), ("log", TRAIN)]
    assert session.history.log(TRAIN) == {"text": "epoch 1\nepoch 2\n", "start": 0, "end": 16}
    assert _kept(session, EVALUATE)["text"] == "évaluation\ndone\n"
    assert session.history.log_tails(SESSION) == {TRAIN: ["epoch 1", "epoch 2"], EVALUATE: ["évaluation", "done"]}

    # An ended job with no notice is not read again.
    host.reads.clear()
    host.states[TRAIN] = "succeeded"
    session.poll()
    assert host.reads == []


def test_a_job_that_printed_more_than_one_read_since_the_last_poll_keeps_its_last_lines(tmp_path):
    session, host = _session(tmp_path)
    host.states = {TRAIN: "running"}
    host.print(TRAIN, b"first\n")
    session.poll()
    lines = b"".join(b"line %06d\n" % n for n in range(20_000))
    host.print(TRAIN, lines)
    session.poll()
    kept = _kept(session, TRAIN)
    size = len(b"first\n") + len(lines)
    assert kept["end"] == size
    assert kept["text"].endswith("line 019999\n") and kept["text"].startswith("line ")
    assert size - logs.LIMIT <= kept["start"] and len(kept["text"].encode()) == size - kept["start"]
