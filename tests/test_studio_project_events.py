"""The Studio event stream: the backend's journal after a window's cursor, of jobs, plan steps and folders."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepAddress
from feedbax.contracts.refusal import HostDisconnected
from feedbax.contracts.studio_project import StudioProjectDocumentsChanged, StudioProjectReadAgain
from feedbax.feeds import Cursor, Journal
from feedbax.jobs import ActivityEntry
from feedbax.web.api import jobs
from feedbax.web.services.job_activity import HostEvent
from feedbax.web.services.plan_step_events import PlanStepEvents
from tests.support.event_stream import frames_of, frames_until


_HOST = Cursor("host", 0)
"""The Host stream the journal's job events came from."""


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch):
    """A connection's wait on the journal ends soon after the test disconnects."""
    monkeypatch.setattr(jobs, "_JOURNAL_WAIT", 0.05)


def _job_event(journal: Journal, position: int, *, kind: str = "log", project: str = "training-project") -> Cursor:
    """Append one Host event at Host ``position`` to the journal, and return the journal's cursor after it."""
    event = {
        "cursor": position, "job_id": "job", "project": project, "request": "request", "kind": kind,
        "data": {"line": f"update {position}"}, "time": 0.0,
    }
    return journal.append(("job:job",), {"job:job": HostEvent(_HOST, ActivityEntry(event, None))})


def _id(cursor: Cursor) -> str:
    return f"{cursor.instance}:{cursor.position}"


def _documents(journal: Journal, project_id: str, revision: int) -> Cursor:
    """Append a change of one document of folder ``project_id``, to ``revision``; the journal's cursor after it."""
    name = f"folder:{project_id}"
    return journal.append((name,), {name: StudioProjectDocumentsChanged(
        project_id=project_id, before=f"{revision - 1:064x}", revision=f"{revision:064x}",
        presentation_revision=f"{0:064x}", files=[{"kind": "document", "id": "model"}],
    )})


class _Rechecks:
    """The project plan service, as far as the event stream asks it to check steps again."""

    def __init__(self) -> None:
        self.calls = []

    def recheck(self, project_id, requests, *, readers):
        self.calls.append((project_id, dict(requests), readers))


def _app(journal: Journal, plans=None):
    app = FastAPI()
    app.include_router(jobs.router)
    app.state.journal = journal
    app.state.remote_runs = None
    app.state.project_plan = plans if plans is not None else _Rechecks()
    return app


def _jobs_from(frames):
    return [(frame.event, frame.id) for frame in frames if frame.id is not None]


def test_a_stream_sends_each_append_after_its_cursor_once():
    """Caught: a window misses or repeats an event after the cursor it opened at; a frame's id is not the backend's
    cursor a reconnect resumes from; an append for another project or folder moves no cursor, so a reconnect starts
    further back than it needs; or a folder's change reaches a window of another folder, or none."""
    journal = Journal("backend", 64)
    before = _job_event(journal, 7)
    opened = _job_event(journal, 9)
    first = _documents(journal, "first", 1)
    _documents(journal, "unwatched", 1)
    unreadable = journal.append(("folder:second",), {"folder:second": StudioProjectReadAgain(project_id="second")})
    later = [_job_event(journal, 10), _job_event(journal, 11, project="other")]
    frames = asyncio.run(frames_until(
        _app(journal),
        f"after={_id(before)}&project=training-project&folder=first&folder=missing&folder=second&folder=first",
        lambda frames: ("heartbeat", _id(later[-1])) in _jobs_from(frames),
    ))
    assert [(frame.event, frame.id) for frame in frames if frame.id is not None] == [
        ("message", _id(opened)),
        ("documents", _id(first)),
        ("project_read_again", _id(unreadable)),
        ("message", _id(later[0])),
        ("heartbeat", _id(later[1])),
    ]
    documents, read_again = (frame.data for frame in frames if frame.event in ("documents", "project_read_again"))
    assert (documents["project_id"], documents["revision"]) == ("first", f"{1:064x}")
    assert read_again == {"project_id": "second"}


def test_a_cursor_the_journal_cannot_answer_ends_the_stream_with_read_again():
    """Caught: a window that opens with no cursor, one of an earlier backend process, or one given out before the
    journal forgot (the Host's database was replaced) is sent events from 0 or from a place that no longer exists,
    instead of being told once to read again and opening at that read's cursor."""
    journal = Journal("backend", 64)
    held = _job_event(journal, 1)
    client = TestClient(_app(journal))
    for query in ("", f"?after={_id(Cursor('earlier', held.position))}"):
        response = client.get(f"/api/events{query}")
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert [(frame.event, frame.data) for frame in frames_of(response.text)] == [
            ("read_again", {"cursor": {"instance": "backend", "position": held.position}}),
        ]
    journal.forget()
    response = client.get("/api/events", headers={"Last-Event-ID": _id(held)})
    assert [(frame.event, frame.data) for frame in frames_of(response.text)] == [
        ("read_again", {"cursor": {"instance": "backend", "position": journal.cursor.position}}),
    ]
    assert client.get("/api/events", params={"folder": "../outside"}).status_code == 422


def test_an_open_stream_is_told_to_read_again_when_the_journal_forgets():
    """Caught: a window following the stream when the Host's database is replaced keeps the jobs of the old one."""
    journal = Journal("backend", 64)
    opened = _job_event(journal, 1)

    def until(frames):
        if [frame.event for frame in frames] == ["heartbeat"]:
            journal.forget()
        return any(frame.event == "read_again" for frame in frames)

    frames = asyncio.run(frames_until(_app(journal), f"after={_id(opened)}&project=training-project", until))
    assert [frame.event for frame in frames] == ["heartbeat", "read_again"]


def test_plan_changes_follow_subscribed_jobs():
    """Caught: a window is not told to read its plan again for a job event that can change it, or is told for one
    that cannot, or that belongs to another project."""
    journal = Journal("backend", 64)
    opened = journal.cursor
    _job_event(journal, 1, kind="terminal")
    _job_event(journal, 2, kind="terminal", project="other")
    last = _job_event(journal, 3, kind="log")
    frames = asyncio.run(frames_until(
        _app(journal), f"after={_id(opened)}&folder=training-project&project=training-project",
        lambda frames: ("heartbeat", _id(last)) in _jobs_from(frames),
    ))
    assert [frame.data for frame in frames if frame.event == "project_plan_changed"] == [
        {"project_id": "training-project"},
    ]


def test_a_running_jobs_reports_check_its_steps_again_and_tell_no_window_to_read_its_plan():
    """Caught: a job's progress, phase or publication makes a window read its whole plan again, or does not check
    again the steps it changes: those that hold its request, and for a publication the steps that read them."""
    journal = Journal("backend", 64)
    plans = _Rechecks()
    opened = journal.cursor
    _job_event(journal, 2, kind="progress")
    _job_event(journal, 3, kind="progress")
    _job_event(journal, 4, kind="phase")
    _job_event(journal, 5, kind="publication")
    last = _job_event(journal, 6, project="other", kind="progress")
    frames = asyncio.run(frames_until(
        _app(journal, plans), f"after={_id(opened)}&folder=training-project&project=training-project",
        # The stream checks steps again after it has sent the events that ask it to.
        lambda frames: ("heartbeat", _id(last)) in _jobs_from(frames) and len(plans.calls) >= 2,
    ))
    assert not [frame for frame in frames if frame.event == "project_plan_changed"]
    assert plans.calls == [
        ("training-project", {"request": Cursor("host", 4)}, False),
        ("training-project", {"request": Cursor("host", 5)}, True),
    ]


def test_a_published_step_reaches_the_windows_of_its_folder_with_an_id():
    """Caught: a step compiled or checked in a folder does not reach its window, reaches another folder's window, or
    carries no cursor, so that a reconnect sends it again or never."""
    journal = Journal("backend", 64)
    step_events = PlanStepEvents(journal)
    opened = journal.cursor

    def failed(project):
        return StudioPlanCheckFailed(
            project_id=project, revision="0" * 64, check=1,
            steps=[StudioPlanStepAddress(variant="default", step_id="train")], refusals=[HostDisconnected()],
        )

    step_events.publish(failed("other"))
    step_events.publish(failed("training-project"))
    sent = journal.cursor
    frames = asyncio.run(frames_until(
        _app(journal), f"after={_id(opened)}&folder=training-project",
        lambda frames: any(frame.event == "plan_check_failed" for frame in frames),
    ))
    (frame,) = [frame for frame in frames if frame.event == "plan_check_failed"]
    assert (frame.id, frame.data) == (_id(sent), failed("training-project").model_dump(mode="json"))
