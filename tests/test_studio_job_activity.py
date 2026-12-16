"""Studio job reads answer from held state while the host is busy."""

from __future__ import annotations

import os
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

from fastapi.testclient import TestClient

from feedbax.contracts.refusal import HostDisconnected, Refused
from feedbax.host.records import AdmissionItem
from feedbax.contracts.jobs import StudioActivityJob
from feedbax.feeds import Changed, Cursor, Journal, ReadAgain
from feedbax.host.store import Store
from feedbax.jobs import ActivityEntry, ActivityPage, ActivitySnapshot, HostRows
from feedbax.job_status import host_cursor, recorded_view, wire_cursor
from feedbax.web.app import create_app
from feedbax.web.services.job_activity import JobActivity
from tests.support.hang import HANG_SECONDS
import pytest

from tests.support.host import HELD_UNTIL_STOPPED, run_job, stream_start, wait_until
from tests.support.host_rows import job_rows


class _ReplacedJobs:
    """Studio's reads of a Host database at a path, which can be replaced by a new one; each job is an Activity row."""

    def __init__(self, path, *jobs: str):
        self.path = path
        self.lock = threading.Lock()
        self.replaced = Event()
        self.replace(*jobs)

    def replace(self, *jobs: str) -> None:
        with self.lock:
            self.path.unlink(missing_ok=True)
            store = Store(self.path)
            with store.db:
                for job in jobs:
                    job_rows(store.db).execute("INSERT INTO job_rows(id, project, request, launch, slot, data) VALUES (?, 'p', ?, '{}', 'compute', '{}')",
                        (job, f"train:{job}"),
                    )
                    store.db.execute(
                        "INSERT INTO events(job, project, kind, data, time) VALUES (?, 'p', 'queued', '{}', 0)", (job,),
                    )
            store.db.close()
        self.replaced.set()

    def _read(self, read):
        with self.lock:
            store = Store(self.path)
            try:
                return read(store)
            finally:
                store.db.close()

    @staticmethod
    def _row(job: str) -> StudioActivityJob:
        return StudioActivityJob.model_construct(job_id=job, project_id="p")

    def activity_snapshot(self) -> ActivitySnapshot:
        return self._read(lambda store: ActivitySnapshot(
            Cursor(store.instance, store.head()),
            tuple(self._row(row[0]) for row in store.db.execute("SELECT id FROM jobs")),
            HostRows((), seen=(), current={}, retained={}, view=recorded_view),
        ))

    def activity_page(self, *, after, projects=(), wait) -> ActivityPage | ReadAgain:
        self.replaced.clear()
        page = self._read(lambda store: store.events(wire_cursor(after), [], 256))
        if "read_again" in page:
            return ReadAgain(host_cursor(page["cursor"]))
        if not page["events"]:
            self.replaced.wait(wait)
        return ActivityPage(
            host_cursor(page["cursor"]), frozenset(event["request"] for event in page["events"]),
            tuple(ActivityEntry(event, self._row(event["job_id"])) for event in page["events"]),
        )


def test_the_follower_reads_again_when_the_host_database_is_replaced(tmp_path):
    """Caught: after the Host's database is replaced by one with as many events, Studio's held jobs stay those of the
    old one, and a window following from a read of the old one is never told to read again."""
    jobs = _ReplacedJobs(tmp_path / "host.sqlite", "a")
    journal = Journal("backend", 64)
    activity = JobActivity(jobs, journal)  # type: ignore[arg-type]
    shown = lambda: [job.job_id for job in activity.snapshot().jobs]
    try:
        assert shown() == ["a"]
        read = activity.snapshot().cursor
        jobs.replace("b")
        assert wait_until(lambda: shown() == ["b"])
        followed = Cursor(read.instance, read.position)
        assert isinstance(journal.changes(followed, 0), ReadAgain)
        again = activity.snapshot().cursor
        assert isinstance(journal.changes(Cursor(again.instance, again.position), 0), Changed)
    finally:
        activity.close()


def _studio_job(name: str, project: str, source: str):
    data = {"run_key": name, "stage_id": "train", "scenario_id": "default", "label": name, "coordinates": {}}
    return replace(run_job(name, source, project=project, request=f"train:{name}"), data=data)


@pytest.mark.real_process("Studio's job reads must not wait on a busy Host while a real worker runs a job.")
def test_job_reads_do_not_wait_on_a_busy_host(local_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(local_host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    project = "busy"
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as studio:
        assert studio.get("/api/jobs", params={"project": project}).json()["jobs"] == []
        client = studio.app.state.job_service.host
        released = Event()
        blocked = Event()
        reads = {name: getattr(client, name) for name in ("jobs", "jobs_snapshot")}

        def busy(read):
            def call(*args, **kwargs):
                blocked.set()
                released.wait()
                return read(*args, **kwargs)
            return call

        for name, read in reads.items():
            monkeypatch.setattr(client, name, busy(read))
        job = _studio_job("held", project, HELD_UNTIL_STOPPED)
        try:
            client.admit("busy-host", [AdmissionItem(job.id, job)], record={})
            assert blocked.wait(HANG_SECONDS)
            with ThreadPoolExecutor(max_workers=1) as pool:
                reading = pool.submit(studio.get, "/api/jobs", params={"project": project})
                try:
                    response = reading.result(timeout=HANG_SECONDS)
                finally:
                    released.set()
        finally:
            released.set()
        assert response.status_code == 200, response.text
        assert response.json()["jobs"] == []

        def started():
            jobs = studio.get("/api/jobs", params={"project": project}).json()["jobs"]
            return jobs if [row["status"] for row in jobs] == ["starting"] else None

        assert [row["job_id"] for row in wait_until(started)] == [job.id]


def _admit(client, token: str, *jobs) -> None:
    client.admit(token, [AdmissionItem(job.id, job) for job in jobs], record={})


@pytest.mark.real_process("Studio's activity times must follow a job that a real worker runs.")
def test_activity_times_follow_the_host_job_lifecycle(local_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(local_host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    job = _studio_job("timed", "timeline", HELD_UNTIL_STOPPED)
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as studio:
        def read():
            response = studio.get("/api/jobs", params={"project": job.project})
            assert response.status_code == 200, response.text
            return response.json()

        def row():
            return next(iter(read()["jobs"]), None)

        _admit(local_host, "timed", job)
        live = wait_until(row)
        assert live["ended_at_ms"] is None
        cursor = read()["cursor"]
        stopped = studio.post("/api/jobs/stop", json={"job_ids": [job.id], "mode": "force"})
        assert stopped.status_code == 202, stopped.text

        def finished():
            shown = row()
            return shown if shown is not None and shown["status"] == "stopped" else None

        terminal = wait_until(finished)
        events = local_host.events(stream_start(local_host), projects=(job.project,))["events"]
        started, ended = (
            int(next(event["time"] for event in events if event["kind"] == kind) * 1000)
            for kind in ("queued", "terminal")
        )
        assert live["submitted_at_ms"] == terminal["submitted_at_ms"] == started
        assert terminal["ended_at_ms"] == ended >= started > 0
        answer = studio.app.state.journal.appends(Cursor(cursor["instance"], cursor["position"]), 0)
        activity = next(
            append.values[name].entry.activity for append in answer.appends for name in append.names
            if append.values[name].entry.event["kind"] == "terminal"
        )
        assert (activity.submitted_at_ms, activity.ended_at_ms) == (started, ended)


@pytest.mark.real_process("Studio must list jobs that real workers run beside an unreadable record of another project.")
def test_an_unreadable_record_is_listed_only_for_its_own_project(local_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(local_host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    sleep = HELD_UNTIL_STOPPED
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as studio:
        client = studio.app.state.job_service.host
        invalid = replace(_studio_job("invalid", "a", sleep), requests={"unknown-kind": "kept"})
        _admit(client, "invalid", invalid, _studio_job("readable", "a", sleep), _studio_job("first", "b", sleep))

        def read(project):
            return studio.get("/api/jobs", params={"project": project}).json()

        def project_a():
            snapshot = read("a")
            return snapshot if snapshot["jobs"] and snapshot["unreadable"] else None

        snapshot = wait_until(project_a)
        assert [job["job_id"] for job in snapshot["jobs"]] == ["readable"]
        (record,) = snapshot["unreadable"]
        assert (record["project_id"], record["job_id"], record["label"]) == ("a", "invalid", "invalid")
        assert "unknown-kind" in record["reason"]
        assert read("b")["unreadable"] == []
        assert [job["job_id"] for job in read("b")["jobs"]] == ["first"]
        assert [entry["job_id"] for entry in studio.get("/api/jobs").json()["unreadable"]] == ["invalid"]

        _admit(client, "second", _studio_job("second", "b", sleep))
        assert wait_until(lambda: {job["job_id"] for job in read("b")["jobs"]} == {"first", "second"})


@pytest.mark.real_process("Studio's follower must recover from one error while a real worker runs a job.")
def test_the_follower_recovers_from_one_unexpected_error(local_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(local_host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as studio:
        assert studio.get("/api/jobs").status_code == 200
        service = studio.app.state.job_service
        page = service.activity_page
        failures = iter([RuntimeError("one bad event")])
        seen = Event()

        def once(**kwargs):
            if (failure := next(failures, None)) is not None:
                raise failure
            # The retry waits until the read has seen the error, which it would otherwise replace within 50 ms.
            assert seen.wait(HANG_SECONDS)
            return page(**kwargs)

        monkeypatch.setattr(service, "activity_page", once)
        _admit(service.host, "wake", _studio_job("after", "p", HELD_UNTIL_STOPPED))

        def failing():
            response = studio.get("/api/jobs")
            return response if response.status_code == 503 else None

        assert wait_until(failing).json()["refusals"][0]["code"] == "job_activity_stopped"
        seen.set()

        def recovered():
            response = studio.get("/api/jobs", params={"project": "p"})
            return response.status_code == 200 and [job["job_id"] for job in response.json()["jobs"]] == ["after"]

        assert wait_until(recovered)


@pytest.mark.real_process("Studio's reads must recover once a quiet Host whose real worker runs a job answers again.")
def test_reads_recover_as_soon_as_a_quiet_host_answers_again(local_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(local_host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as studio:
        service = studio.app.state.job_service
        job = _studio_job("quiet", "p", HELD_UNTIL_STOPPED)
        _admit(service.host, "quiet", job)

        page = service.activity_page
        wait_until(lambda: service.host.jobs(job_id=job.id)[0]["state"] == "running")
        assert studio.get("/api/jobs").status_code == 200
        studio.app.state.job_activity.advance()
        down = Event()
        down.set()

        ended = Event()

        def restarting(**kwargs):
            if down.is_set():
                raise Refused(HostDisconnected())
            if kwargs["wait"]:
                # A follow wait is held until the test ends, as one longer than the hang limit would be.
                ended.wait()
                kwargs["wait"] = 0
            return page(**kwargs)

        monkeypatch.setattr(service, "activity_page", restarting)
        try:
            def failing():
                response = studio.get("/api/jobs")
                return response if response.status_code == 503 else None

            assert wait_until(failing).json()["refusals"][0]["code"] == "host_disconnected"
            down.clear()
            # No event wakes the follower here, so recovery while follow waits are held means its first page was a probe.
            assert wait_until(lambda: studio.get("/api/jobs").status_code == 200)
        finally:
            ended.set()


@pytest.mark.real_process("Studio's follower ends when Studio shuts down, before its real Host process is ended.")
def test_shutdown_ends_the_follower_before_the_host_can_be_restarted(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as studio:
        assert studio.get("/api/jobs").status_code == 200
        follower = next(thread for thread in threading.enumerate() if thread.name == "studio-job-activity")
    assert not follower.is_alive()
    os.kill(private_host.ping()["pid"], signal.SIGTERM)
    wait_until(lambda: not private_host.address.exists())


@pytest.mark.real_process("Studio must read in order the events of jobs that real workers ran.")
def test_a_runs_events_are_its_own_in_order_over_every_page(local_host, tmp_path, monkeypatch):
    """Caught: a run's read loses the events after its first page, repeats one, or includes another job's; or it
    reads a job that is not Studio's; or its cursor is not the backend's, so the page cannot follow from it."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(local_host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as studio:
        client = studio.app.state.job_service.host
        shown, other = _studio_job("shown", "p", "pass"), _studio_job("other", "p", "pass")
        hidden = run_job("hidden", "pass", project="p")
        _admit(client, "read", shown, other, hidden)
        wait_until(lambda: all(client.jobs(job_id=job.id)[0]["outcome"] for job in (shown, other, hidden)))
        expected = [
            event["cursor"] for event in client.events(stream_start(client), projects=("p",))["events"]
            if event["job_id"] == shown.id and event["kind"] != "continued"
        ]
        assert len(expected) > 2
        read = client.job_events
        monkeypatch.setattr(client, "job_events", lambda job, *, after=0: read(job, after=after, limit=1))
        reply = studio.get(f"/api/jobs/{shown.id}/events")
        assert reply.status_code == 200, reply.text
        assert [event["cursor"] for event in reply.json()["events"]] == expected
        assert reply.json()["cursor"]["instance"] == studio.app.state.journal.instance
        assert studio.get(f"/api/jobs/{hidden.id}/events").status_code == 422
