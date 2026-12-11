"""Project-folder observations on the Studio event stream."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from threading import Event

from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedbax.contracts.jobs import StudioJobEvent, StudioJobEventHistory, StudioPlanCheckFailed, StudioPlanStepAddress
from feedbax.contracts.studio_project import StudioProjectRevision
from feedbax.feeds import Cursor
from feedbax.host import HostError
from feedbax.web.api import jobs
from feedbax.web.services.job_activity import FollowerStopped
from feedbax.web.services.plan_step_events import PlanStepEvents
from feedbax.web.services.project_folder import ProjectFolderInvalid, ProjectFolderNotFound
from tests.support.event_stream import frames_of, frames_until
from tests.support.hang import HANG_SECONDS


_HOST = "host"
"""The instance of the Host stream these job logs stand for."""


def _job_page(
    head: int, cursor: int, *event_ids: int, kind: str = "log", project: str = "training-project",
) -> tuple[Cursor, StudioJobEventHistory]:
    return Cursor(_HOST, head), StudioJobEventHistory(
        cursor=cursor,
        oldest_cursor=0,
        events=[
            StudioJobEvent(
                cursor=event_id,
                job_id="job",
                project_id=project,
                request_id="request",
                kind=kind,
                data={"line": f"update {event_id}"},
            )
            for event_id in event_ids
        ],
    )


class _JobEvents:
    """The Host's job log as a connection reads it: ``pages`` in turn, each a page or an error raised in its place.

    Past the last page the log ends the connection, or with ``idle`` holds each long poll open, with no new event,
    until the test closes the log.
    """

    def __init__(self, *pages: tuple[int, StudioJobEventHistory] | Exception, on_poll=None, idle=False) -> None:
        self.pages = deque(pages)
        self.on_poll = on_poll
        self.idle = idle
        self.closed = Event()
        self.calls = []

    def cursor(self):
        return Cursor(_HOST, 0)

    def events(self, *, after, projects, wait, machine):
        self.calls.append((after.position, projects, wait, machine))
        if self.on_poll is not None:
            self.on_poll(len(self.calls))
        if not self.pages:
            if not self.idle:
                raise FollowerStopped("Stream ended")
            assert self.closed.wait(HANG_SECONDS)
            return after, StudioJobEventHistory(cursor=after.position, oldest_cursor=0, events=[])
        page = self.pages.popleft()
        if isinstance(page, Exception):
            raise page
        return page

    def closing(self, until):
        """``until``, which also closes the log once it accepts, so that no long poll outlives the connection."""

        def accepted(frames):
            if until(frames):
                self.closed.set()
                return True
            return False

        return accepted


class _FolderObservations:
    def __init__(self, folders: dict[str, StudioProjectRevision]) -> None:
        self.revisions = folders
        self.fingerprints = dict.fromkeys(folders, 0)
        self.step_events = PlanStepEvents()

    def fingerprint(self, project_id):
        if project_id not in self.revisions:
            raise ProjectFolderNotFound(project_id)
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


def _app(job_events, folders=None, plans=None):
    app = FastAPI()
    app.include_router(jobs.router)
    app.state.job_service = job_events
    app.state.job_activity = job_events
    app.state.remote_runs = None
    app.state.project_plan = plans if plans is not None else _Rechecks()
    if folders is not None:
        app.state.project_folders = folders
    return app


def _jobs_from(frames):
    return [(frame.event, frame.id) for frame in frames if frame.id is not None]


def test_folder_revisions_do_not_advance_the_job_cursor(monkeypatch):
    """Caught: a folder observation carries an event id, which would move the job cursor a reconnect resumes from;
    or an edit to a folder is not observed."""
    monkeypatch.setattr(jobs, "_FOLDER_OBSERVATION_INTERVAL", 0.01)
    first = _revision("first")
    second = _revision("second")
    folders = _FolderObservations({"first": first, "second": second})
    job_events = _JobEvents(
        _job_page(12, 10, 10), _job_page(13, 13, 12, 13), _job_page(14, 14, 14), _job_page(14, 14), idle=True,
    )

    def until(frames):
        revisions = [frame for frame in frames if frame.event == "project_revision"]
        if len(revisions) == 2:
            folders.write("first", revision=f"{3:064x}")
            folders.write("second", presentation_revision=f"{4:064x}")
        return len(revisions) == 4 and ("heartbeat", "14") in _jobs_from(frames)

    frames = asyncio.run(frames_until(
        _app(job_events, folders),
        "after=3&project=training-project&machine=true&folder=first&folder=missing&folder=second&folder=first",
        job_events.closing(until), headers=[(b"last-event-id", b"9")],
    ))
    assert _jobs_from(frames)[:6] == [
        ("message", "10"), ("message", "12"), ("replay_complete", "12"), ("message", "13"), ("message", "14"),
        ("heartbeat", "14"),
    ]
    revisions = [frame for frame in frames if frame.event == "project_revision"]
    assert all(frame.id is None for frame in revisions)
    assert sorted(json.dumps(frame.data, sort_keys=True) for frame in revisions) == sorted(
        json.dumps(revision.model_dump(mode="json"), sort_keys=True)
        for revision in (first, second, folders.revisions["first"], folders.revisions["second"])
    )
    assert [after for after, *_ in job_events.calls][:4] == [9, 10, 13, 14]
    assert all(projects == ("training-project",) and machine for _, projects, _, machine in job_events.calls)


def test_a_folder_that_can_no_longer_be_read_has_its_window_read_its_plan_again(monkeypatch):
    """Caught: a watched folder whose files stop parsing is dropped from the observation without a word, so its window
    keeps showing the last revision and never reads the plan whose refusal says why."""
    monkeypatch.setattr(jobs, "_FOLDER_OBSERVATION_INTERVAL", 0.01)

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
    folders = Breaking({"first": _revision("first"), "edited": _revision("edited")})
    job_events = _JobEvents(idle=True)

    def until(frames):
        folders.broken = any(frame.event == "project_revision" for frame in frames)
        return any(frame.event == "project_plan_changed" for frame in frames) or folders.observed > 20

    frames = asyncio.run(frames_until(_app(job_events, folders), "folder=first&folder=edited", job_events.closing(until)))
    assert [frame.data for frame in frames if frame.event == "project_plan_changed"] == [{"project_id": "first"}]


def test_unsubscribed_job_stream_keeps_its_wait_and_rejects_path_queries():
    job_events = _JobEvents(_job_page(2, 2, 2))
    client = TestClient(_app(job_events))
    response = client.get("/api/events?after=1")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert [frame.event for frame in frames_of(response.text)] == ["message", "replay_complete"]
    assert job_events.calls == [(1, (), 0, False), (2, (), 5, False)]

    response = client.get("/api/events", params={"folder": "../outside"})
    assert response.status_code == 422
    assert len(job_events.calls) == 2


def test_plan_changes_follow_subscribed_jobs_and_resync_after_replay():
    """Caught: a window is not told to read its plan again once the jobs it missed have replayed, or is told for a job
    event that cannot change its plan or that belongs to another project."""
    folders = _FolderObservations({name: _revision(name) for name in ("training-project", "other")})
    resynced = Event()

    def hold_live_events(call_count):
        if call_count == 2:
            assert resynced.wait(HANG_SECONDS)

    job_events = _JobEvents(
        _job_page(1, 1, 1, kind="terminal"),
        _job_page(3, 3, 2, 3, kind="terminal"),
        _job_page(4, 4, 4, project="other", kind="terminal"),
        _job_page(5, 5, 5, kind="log"),
        _job_page(5, 5),
        on_poll=hold_live_events, idle=True,
    )

    def until(frames):
        if any(frame.event == "project_plan_changed" for frame in frames):
            resynced.set()
        return ("heartbeat", "5") in _jobs_from(frames)

    frames = asyncio.run(frames_until(
        _app(job_events, folders), "folder=training-project&project=training-project", job_events.closing(until),
    ))
    notices = [frame.data for frame in frames if frame.event == "project_plan_changed"]
    assert notices == [{"project_id": "training-project"}] * 2
    first_notice = next(index for index, frame in enumerate(frames) if frame.event == "project_plan_changed")
    assert frames[first_notice - 1].event in {"replay_complete", "project_revision", "folders_ready"}


def test_a_running_jobs_reports_check_its_steps_again_and_tell_no_window_to_read_its_plan():
    """Caught: a job's progress, phase or publication makes every window read its whole plan again, or does not check
    again the steps it changes: those that hold its request, and for a publication the steps that read them."""
    folders = _FolderObservations({name: _revision(name) for name in ("training-project", "other")})
    plans = _Rechecks()
    job_events = _JobEvents(
        _job_page(1, 1),
        _job_page(3, 3, 2, 3, kind="progress"),
        _job_page(4, 4, 4, kind="phase"),
        _job_page(5, 5, 5, kind="publication"),
        _job_page(6, 6, 6, project="other", kind="progress"),
        _job_page(6, 6),
        idle=True,
    )
    frames = asyncio.run(frames_until(
        _app(job_events, folders, plans), "folder=training-project&project=training-project",
        job_events.closing(lambda frames: ("heartbeat", "6") in _jobs_from(frames)),
    ))
    notices = [frame.data for frame in frames if frame.event == "project_plan_changed"]
    assert notices == [{"project_id": "training-project"}]
    assert plans.calls == [
        ("training-project", {"request": Cursor(_HOST, 3)}, False),
        ("training-project", {"request": Cursor(_HOST, 4)}, False),
        ("training-project", {"request": Cursor(_HOST, 5)}, True),
    ]


def test_plan_events_do_not_wait_for_the_hosts_job_log():
    """Caught: a window receives no step's status while the Host is down or still loading its jobs, or receives one
    twice; or job events arrive out of order once the Host has loaded."""
    folders = _FolderObservations({"training-project": _revision("training-project")})
    loaded = Event()

    def load_late(call_count):
        if call_count == 2:
            assert loaded.wait(HANG_SECONDS)

    job_events = _JobEvents(
        HostError("unavailable", "The Host is not running."),
        _job_page(2, 2, 1, 2),
        _job_page(3, 3, 3),
        _job_page(3, 3),
        on_poll=load_late, idle=True,
    )
    failed = StudioPlanCheckFailed(
        project_id="training-project", revision="0" * 64, check=1,
        steps=[StudioPlanStepAddress(variant="default", step_id="train")], code="unavailable",
    )

    def until(frames):
        kinds = [frame.event for frame in frames]
        if kinds.count("folders_ready") == 1 and "plan_check_failed" not in kinds:
            folders.step_events.publish(failed)
        if "plan_check_failed" in kinds:
            loaded.set()
        return ("heartbeat", "3") in _jobs_from(frames)

    frames = asyncio.run(frames_until(
        _app(job_events, folders), "machine=true&project=training-project&folder=training-project",
        job_events.closing(until),
    ))
    kinds = [frame.event for frame in frames]
    assert kinds.count("folders_ready") == 1
    assert [frame.data for frame in frames if frame.event == "plan_check_failed"] == [failed.model_dump(mode="json")]
    assert kinds.index("plan_check_failed") < kinds.index("replay_complete")
    assert _jobs_from(frames)[:5] == [
        ("message", "1"), ("message", "2"), ("replay_complete", "2"), ("message", "3"), ("heartbeat", "3"),
    ]


def test_a_stopped_job_follower_does_not_end_a_windows_plan_events(monkeypatch):
    """Caught: Activity's follower stopping (reloading after a failure) closes every window's whole event connection,
    so no window hears that its plan changed; or job events do not resume once the follower is back."""
    monkeypatch.setattr(jobs, "_JOB_RETRY_INTERVAL", 0.01)
    folders = _FolderObservations({"training-project": _revision("training-project")})
    job_events = _JobEvents(
        FollowerStopped("Studio is reloading host jobs."), _job_page(1, 1, 1), _job_page(1, 1), idle=True,
    )

    def until(frames):
        return "folders_ready" in [frame.event for frame in frames] and ("heartbeat", "1") in _jobs_from(frames)

    frames = asyncio.run(frames_until(
        _app(job_events, folders), "project=training-project&folder=training-project", job_events.closing(until),
    ))
    assert _jobs_from(frames)[:2] == [("message", "1"), ("replay_complete", "1")]


def test_disconnecting_during_a_folder_notice_stops_the_observation():
    """Caught: a connection that names only folders reads the Host's jobs, which starts the Host."""
    folders = _FolderObservations({"first": _revision("first")})
    job_events = _JobEvents(_job_page(0, 0))
    app = _app(job_events, folders)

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
            "query_string": b"folder=first",
            "headers": [],
            "http_version": "1.1",
            "scheme": "http",
            "server": ("testserver", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=HANG_SECONDS)
        assert received_notice.is_set()

    asyncio.run(run())
    assert job_events.calls == []
