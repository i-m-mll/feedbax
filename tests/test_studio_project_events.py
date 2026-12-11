"""The Studio event stream: the backend's journal after a window's cursor, and project-folder observations."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepAddress
from feedbax.contracts.studio_project import StudioProjectRevision
from feedbax.feeds import Cursor, Journal
from feedbax.jobs import ActivityEntry
from feedbax.web.api import jobs
from feedbax.web.services.job_activity import HostEvent
from feedbax.web.services.plan_step_events import PlanStepEvents
from feedbax.contracts.refusal import ProjectMissing, Refused
from feedbax.web.services.project_folder import ProjectFolderInvalid
from tests.support.event_stream import frames_of, frames_until
from tests.support.hang import HANG_SECONDS


_HOST = Cursor("host", 0)
"""The Host stream the journal's job events came from."""


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch):
    """A connection's wait on the journal ends soon after the test disconnects."""
    monkeypatch.setattr(jobs, "_JOURNAL_WAIT", 0.05)
    monkeypatch.setattr(jobs, "_FOLDER_OBSERVATION_INTERVAL", 0.01)


def _job_event(journal: Journal, position: int, *, kind: str = "log", project: str = "training-project") -> Cursor:
    """Append one Host event at Host ``position`` to the journal, and return the journal's cursor after it."""
    event = {
        "cursor": position, "job_id": "job", "project": project, "request": "request", "kind": kind,
        "data": {"line": f"update {position}"}, "time": 0.0,
    }
    return journal.append(("job:job",), {"job:job": HostEvent(_HOST, ActivityEntry(event, None))})


def _id(cursor: Cursor) -> str:
    return f"{cursor.instance}:{cursor.position}"


class _FolderObservations:
    def __init__(self, folders: dict[str, StudioProjectRevision], journal: Journal) -> None:
        self.revisions = folders
        self.fingerprints = dict.fromkeys(folders, 0)
        self.step_events = PlanStepEvents(journal)

    def fingerprint(self, project_id):
        if project_id not in self.revisions:
            raise Refused(ProjectMissing(project=project_id))
        return self.fingerprints[project_id]

    def revision(self, project_id):
        return self.revisions[project_id]

    def write(self, project_id, **changes):
        self.fingerprints[project_id] += 1
        self.revisions[project_id] = self.revisions[project_id].model_copy(update=changes)


def _revision(project_id, revision=1, presentation_revision=2):
    return StudioProjectRevision(
        project_id=project_id,
        revision=f"{revision:064x}",
        presentation_revision=f"{presentation_revision:064x}",
    )


class _Rechecks:
    """The project plan service, as far as the event stream asks it to check steps again."""

    def __init__(self) -> None:
        self.calls = []

    def recheck(self, project_id, requests, *, readers):
        self.calls.append((project_id, dict(requests), readers))


def _app(journal: Journal, folders=None, plans=None):
    app = FastAPI()
    app.include_router(jobs.router)
    app.state.journal = journal
    app.state.remote_runs = None
    app.state.project_plan = plans if plans is not None else _Rechecks()
    if folders is not None:
        app.state.project_folders = folders
    return app


def _jobs_from(frames):
    return [(frame.event, frame.id) for frame in frames if frame.id is not None]


def test_a_stream_sends_each_append_after_its_cursor_once_and_folder_revisions_without_an_id():
    """Caught: a window misses or repeats an event after the cursor it opened at; a frame's id is not the backend's
    cursor a reconnect resumes from; an append for another project moves no cursor, so a reconnect starts further
    back than it needs; or a folder observation carries an id, or an edit to a folder is not observed."""
    journal = Journal("backend", 64)
    before = _job_event(journal, 7)
    opened = _job_event(journal, 9)
    first = _revision("first")
    second = _revision("second")
    folders = _FolderObservations({"first": first, "second": second}, journal)
    later = []

    def until(frames):
        revisions = [frame for frame in frames if frame.event == "project_revision"]
        if len(revisions) == 2 and not later:
            folders.write("first", revision=f"{3:064x}")
            folders.write("second", presentation_revision=f"{4:064x}")
            later.extend([_job_event(journal, 10), _job_event(journal, 11, project="other")])
        return len(revisions) == 4 and later and ("heartbeat", _id(later[-1])) in _jobs_from(frames)

    frames = asyncio.run(frames_until(
        _app(journal, folders),
        f"after={_id(before)}&project=training-project&folder=first&folder=missing&folder=second&folder=first",
        until,
    ))
    assert [(frame.event, frame.id, frame.data.get("cursor")) for frame in frames if frame.id is not None] == [
        ("message", _id(opened), 9),
        ("message", _id(later[0]), 10),
        ("heartbeat", _id(later[1]), {"instance": "backend", "position": later[1].position}),
    ]
    revisions = [frame for frame in frames if frame.event == "project_revision"]
    assert all(frame.id is None for frame in revisions)
    assert sorted(json.dumps(frame.data, sort_keys=True) for frame in revisions) == sorted(
        json.dumps(revision.model_dump(mode="json"), sort_keys=True)
        for revision in (first, second, folders.revisions["first"], folders.revisions["second"])
    )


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
    folders = _FolderObservations({name: _revision(name) for name in ("training-project", "other")}, journal)
    opened = journal.cursor
    _job_event(journal, 1, kind="terminal")
    _job_event(journal, 2, kind="terminal", project="other")
    last = _job_event(journal, 3, kind="log")

    def until(frames):
        notices = [frame for frame in frames if frame.event == "project_plan_changed"]
        return len(notices) >= 2 and ("message", _id(last)) in _jobs_from(frames)

    frames = asyncio.run(frames_until(
        _app(journal, folders), f"after={_id(opened)}&folder=training-project&project=training-project", until,
    ))
    # One for the terminal event, and one as the folder is first observed.
    assert [frame.data for frame in frames if frame.event == "project_plan_changed"] == [
        {"project_id": "training-project"},
    ] * 2


def test_a_running_jobs_reports_check_its_steps_again_and_tell_no_window_to_read_its_plan():
    """Caught: a job's progress, phase or publication makes a window read its whole plan again, or does not check
    again the steps it changes: those that hold its request, and for a publication the steps that read them."""
    journal = Journal("backend", 64)
    folders = _FolderObservations({name: _revision(name) for name in ("training-project", "other")}, journal)
    plans = _Rechecks()
    opened = journal.cursor
    _job_event(journal, 2, kind="progress")
    _job_event(journal, 3, kind="progress")
    _job_event(journal, 4, kind="phase")
    _job_event(journal, 5, kind="publication")
    last = _job_event(journal, 6, project="other", kind="progress")
    frames = asyncio.run(frames_until(
        _app(journal, folders, plans), f"after={_id(opened)}&folder=training-project&project=training-project",
        lambda frames: ("heartbeat", _id(last)) in _jobs_from(frames) and "folders_ready" in [
            frame.event for frame in frames
        ],
    ))
    # The one notice is the folder's, as it is first observed.
    assert [frame.data for frame in frames if frame.event == "project_plan_changed"] == [
        {"project_id": "training-project"},
    ]
    assert plans.calls == [
        ("training-project", {"request": Cursor("host", 4)}, False),
        ("training-project", {"request": Cursor("host", 5)}, True),
    ]


def test_a_published_step_reaches_the_windows_of_its_folder_with_an_id():
    """Caught: a step compiled or checked in a folder does not reach its window, reaches another folder's window, or
    carries no cursor, so that a reconnect sends it again or never."""
    journal = Journal("backend", 64)
    folders = _FolderObservations({"training-project": _revision("training-project")}, journal)
    opened = journal.cursor

    def failed(project):
        return StudioPlanCheckFailed(
            project_id=project, revision="0" * 64, check=1,
            steps=[StudioPlanStepAddress(variant="default", step_id="train")], code="unavailable",
        )

    folders.step_events.publish(failed("other"))
    folders.step_events.publish(failed("training-project"))
    sent = journal.cursor
    frames = asyncio.run(frames_until(
        _app(journal, folders), f"after={_id(opened)}&folder=training-project",
        lambda frames: any(frame.event == "plan_check_failed" for frame in frames),
    ))
    (frame,) = [frame for frame in frames if frame.event == "plan_check_failed"]
    assert (frame.id, frame.data) == (_id(sent), failed("training-project").model_dump(mode="json"))


def test_a_folder_that_can_no_longer_be_read_has_its_window_read_its_plan_again():
    """Caught: a watched folder whose files stop parsing is dropped from the observation without a word, so its window
    keeps showing the last revision and never reads the plan whose refusal says why."""
    class Breaking(_FolderObservations):
        broken = False
        observed = 0

        def fingerprint(self, project_id):
            if project_id == "edited":
                self.observed += 1
                self.write("edited", revision=f"{self.observed:064x}")
            elif self.broken:
                raise ProjectFolderInvalid("steps/train.json is not JSON")
            return super().fingerprint(project_id)

    # Another folder, edited at every observation, keeps frames arriving whether or not the broken one is reported.
    journal = Journal("backend", 64)
    folders = Breaking({"first": _revision("first"), "edited": _revision("edited")}, journal)

    def told(frames):
        return [frame.data for frame in frames if frame.event == "project_plan_changed"].count({"project_id": "first"})

    def until(frames):
        folders.broken = any(frame.event == "project_revision" for frame in frames)
        return told(frames) > 1 or folders.observed > 20

    frames = asyncio.run(frames_until(
        _app(journal, folders), f"after={_id(journal.cursor)}&folder=first&folder=edited", until,
    ))
    # One notice as the folder is first observed, and one when it can no longer be read.
    assert told(frames) == 2


def test_disconnecting_during_a_folder_notice_stops_the_observation():
    """Caught: a connection whose window has gone keeps observing its folders."""
    journal = Journal("backend", 64)
    folders = _FolderObservations({"first": _revision("first")}, journal)
    app = _app(journal, folders)

    async def run():
        received_notice = asyncio.Event()

        async def receive():
            await received_notice.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message.get("body", b"").startswith(b"event: project_revision\n"):
                received_notice.set()
                await asyncio.Future()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "method": "GET",
            "path": "/api/events",
            "query_string": f"after={_id(journal.cursor)}&folder=first".encode(),
            "headers": [],
            "http_version": "1.1",
            "scheme": "http",
            "server": ("testserver", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=HANG_SECONDS)
        assert received_notice.is_set()

    asyncio.run(run())
