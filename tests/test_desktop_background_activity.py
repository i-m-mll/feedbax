"""Exercise the owner-only Activity path against the real Host and saved Plan."""

from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import asyncio
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from feedbax.desktop.__main__ import Retirement, _register_stop
from feedbax.desktop.release import ServiceRuntime
from feedbax.desktop.transport import ScriptedWindows
from feedbax.desktop.activity import BackgroundActivity, Presence, mount_activity
from feedbax.host import HostClient
from feedbax.host.records import AdmissionItem
from feedbax.web.app import create_app
from tests.support import minimal_worker
from tests.support.desktop_project_open import desktop_clients, ticket_result
from tests.support.host import (
    HELD_UNTIL_STOPPED, admit, held_until_released, job_row, restart, run_job, wait_until,
)
from tests.support.hang import HANG_SECONDS
from tests.support.host import no_guards, resume
from tests.support.desktop_background_activity import _project
from tests.support.application_registry import application_registries

OPERATION = "/_desktop/op/"


def asked(client: TestClient, id: str, *, release: str = "fixture", **request):
    """The answer to the menu bar's operation ``id``, asked as the release ``release``."""
    return client.post(OPERATION + id, json={"release": release, **request})


def _service(release: Path, python: Path = Path(sys.executable)) -> ServiceRuntime:
    """A Service whose runtime is this interpreter, known to the Host by ``release``."""
    return ServiceRuntime(python, Path("uv"), None, release, None)


def _worker_token(host, job: str) -> str:
    """The token of the worker that served `job`, which the Host checked against the worker's acceptance."""
    with closing(sqlite3.connect(host.root / "host.sqlite")) as db:
        return db.execute("SELECT worker_token FROM jobs WHERE id=?", (job,)).fetchone()[0]


@pytest.mark.real_process(
    "Real Trains run under Studio's background Activity: one finishes with a verified receipt and is reported once as"
    " succeeded, and the others are stopped at a checkpoint and by force."
)
def test_background_activity_lifecycle(private_host, tmp_path, monkeypatch):
    host = private_host
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    projects = tmp_path / "projects"
    _project(projects / "reach", batches=160)
    _project(projects / "long", batches=3000)
    release = Path(sys.executable).resolve().parent.parent
    app = create_app(projects_dir=projects)
    transport, control, browser = desktop_clients(app)
    activity = BackgroundActivity(HostClient(host.root, interpreter=None))
    mount_activity(app, Presence("fixture", HostClient(host.root, interpreter=None), activity))
    server = SimpleNamespace(should_exit=False)
    _register_stop(app, server, ScriptedWindows(), Retirement(HostClient(host.root, interpreter=None), _service(release)))
    origin = {"Origin": transport.endpoint.origin}
    initial_host = host.ping()["pid"]
    foreign_hold = tmp_path / "foreign-release"
    foreign = run_job(
        "foreign",
        held_until_released(foreign_hold),
        slot="light",
    )
    admit(host, "foreign", foreign)
    wait_until(lambda: job_row(host, foreign.id, "running"))

    def launch(client: TestClient, project: str) -> str:
        url = f"/api/projects/{project}"
        opened = client.post(f"{url}/op/readProjectOpened", headers=origin, json={})
        assert opened.status_code == 200, opened.text
        result = client.post(f"{url}/train-runs", headers=origin, json={
            "token": project, "revision": opened.json()["snapshot"]["revision"],
            "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
        })
        assert result.status_code == 202, result.text
        (item,) = result.json()["items"]
        assert item["disposition"] == "admitted"
        return item["job_id"]

    def exchange(client: TestClient, payload: dict, *, activity: bool = False) -> None:
        ticket = ticket_result(control.post("/_desktop/ticket", json=payload))
        granted = client.post("/_desktop/exchange", headers={
            **origin, "X-Feedbax-Ticket": ticket["ticket"],
        })
        assert granted.status_code == 204, granted.text
        if activity:
            assert "x-feedbax-project" not in granted.headers
            assert granted.headers["x-feedbax-activity"] == "1"

    def count(expected: int) -> None:
        wait_until(lambda: asked(control, "readActivity", after=None).json()["count"] == expected)

    def notice(after: dict) -> dict:
        """The reply that gives the first notice after ``after``."""
        def noticed():
            reply = asked(control, "readActivity", after=after).json()
            return reply if reply["terminal"] is not None else None
        return wait_until(noticed)

    with closing(activity), TestClient(app):
        wrong_release = asked(control, "readActivity", release="other", after=None)
        assert wrong_release.status_code == 409
        initial_cursor = wait_until(lambda: asked(control, "readActivity", after=None).json()["cursor"])
        count(0)
        assert control.post("/_desktop/ticket", json={"activity": True, "project_id": "reach"}).status_code == 422
        exchange(browser, {"project_id": "reach"})
        denied = browser.post(OPERATION + "readActivity", headers=origin, json={"release": "fixture", "after": None})
        assert denied.status_code == 422 and [item["code"] for item in denied.json()["refusals"]] == ["desktop_unauthorised"]
        assert browser.post(OPERATION + "stopAllRuns", headers=origin, json={"release": "fixture", "mode": "force"}).status_code == 422

        hold = tmp_path / "release"
        gate = run_job("unrelated", held_until_released(hold))
        host.policy(compute=1)
        admit(host, "gate", gate)
        wait_until(lambda: job_row(host, gate.id, "running"))
        completed = launch(browser, "reach")
        count(1)
        browser.close()
        hold.touch()
        wait_until(lambda: job_row(host, completed, "running"))
        count(1)

        requested = asked(control, "openActivity").json()
        assert requested["pid"] is None
        gui = {"pid": 10, "project": "reach", "ready": True}
        intent = asked(control, "reportWindow", **gui).json()["open"]
        assert isinstance(intent, int)
        assert asked(control, "reportWindow", **gui).json()["open"] == intent
        assert asked(control, "acknowledgeActivityOpen", opened=intent).status_code == 200
        assert asked(control, "reportWindow", **gui).json()["open"] is None
        assert asked(control, "reportWindow", **gui).json()["open"] is None
        assert asked(control, "openActivity").json()["pid"] == 10

        reopened = TestClient(browser.app, base_url=transport.endpoint.origin)
        exchange(reopened, {"activity": True}, activity=True)
        assert {path.name for path in projects.iterdir()} == {"reach", "long"}
        jobs = reopened.get("/api/jobs").json()["jobs"]
        assert any(job["job_id"] == completed for job in jobs)
        finished = wait_until(lambda: job_row(host, completed, "succeeded"))
        assert finished["progress"]["completed"] == 160
        terminal = notice(initial_cursor)
        assert terminal["count"] == 0
        assert terminal["terminal"] == {
            "id": completed, "project": finished["project"], "name": "Train", "status": "succeeded",
        }
        assert asked(control, "readActivity", after=terminal["cursor"]).json()["terminal"] is None
        assert asked(control, "readActivity", after=None).json()["terminal"] is None

        stopping = launch(reopened, "long")
        wait_until(lambda: job_row(host, stopping, "running"))
        count(1)
        reply = asked(control, "stopAllRuns", mode="checkpoint")
        assert reply.status_code == 200 and reply.json()["runs"][0]["error"] is None, reply.text
        stopped = wait_until(lambda: job_row(host, stopping, "stopped"))
        assert stopped["checkpoint"]
        count(0)

        def admit_probe(name, source):
            job = replace(
                run_job(name, source, project=stopped["project"], request=f"train:{name}"),
                data=stopped["data"],
            )
            host.admit(name, [AdmissionItem(job.id, job)], record={"target": job.data["target"]})
            return job

        probe = admit_probe("stubborn", HELD_UNTIL_STOPPED)
        wait_until(lambda: job_row(host, probe.id, "running"))
        count(1)
        assert asked(control, "stopAllRuns", mode="force").status_code == 200
        wait_until(lambda: job_row(host, probe.id)["outcome"])
        assert job_row(host, probe.id)["stop_mode"] == "force"

        failed_probe = admit_probe("failed", "raise RuntimeError('failed')")
        wait_until(lambda: job_row(host, failed_probe.id, "failed"))
        observed = notice(terminal["cursor"])
        assert observed["terminal"]["id"] == failed_probe.id
        assert observed["terminal"]["status"] == "failed"

        stubborn = admit_probe("quit-escalation", HELD_UNTIL_STOPPED)
        wait_until(lambda: job_row(host, stubborn.id, "running"))
        count(1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            quitting = executor.submit(control.post, "/_desktop/stop", json={"disposition": "checkpoint"})
            wait_until(lambda: job_row(host, stubborn.id, "stopping"))
            assert not quitting.done()
            assert asked(control, "stopAllRuns", mode="force").status_code == 200
            quit_service = quitting.result(timeout=HANG_SECONDS)
        assert quit_service.status_code == 200 and quit_service.json()["status"] == "ready_to_stop", quit_service.text
        assert server.should_exit and host.ping()["pid"] == initial_host
        assert job_row(host, foreign.id)["state"] == "running"
        foreign_hold.touch()
        assert control.post("/_desktop/stop", json={"disposition": "checkpoint"}).status_code == 409
        reopened.close()


def test_background_observation_does_not_start_an_idle_host(tmp_path, monkeypatch):
    root = tmp_path / "missing-host"
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(root))
    app = create_app(projects_dir=tmp_path / "projects")
    transport, control, _ = desktop_clients(app)
    activity = BackgroundActivity(HostClient(root, interpreter=None))
    mount_activity(app, Presence("fixture", HostClient(root, interpreter=None), activity))
    with closing(activity), TestClient(app):
        assert asked(control, "readActivity", after=None).json() == {
            "after": None, "cursor": None, "count": 0, "terminal": None, "window": None,
        }
        assert asked(control, "stopAllRuns", mode="checkpoint").json() == {"runs": []}
        assert not HostClient(root, interpreter=None).address.exists()


@pytest.mark.real_process(
    "After a Host restart a real Train worker is imported ahead of use and the next Train runs "
    "in it."
)
@pytest.mark.parametrize("desktop_owned", [False, True], ids=["standalone", "desktop-owned"])
def test_warming_rewarms_idle_host_after_restart(private_host, tmp_path, monkeypatch, desktop_owned):
    host = private_host
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("FEEDBAX_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    if desktop_owned:
        monkeypatch.setenv("FEEDBAX_DESKTOP_RELEASE_ROOT", str(Path(sys.executable).resolve().parent.parent))
    else:
        monkeypatch.delenv("FEEDBAX_DESKTOP_RELEASE_ROOT", raising=False)
    projects = tmp_path / "projects"
    _project(projects / "reach", batches=2)
    app = create_app(projects_dir=projects)

    def profiles():
        return set((host.root / "workers").glob("*/profile.json"))

    with TestClient(app) as studio:
        assert studio.post("/api/jobs/warm").status_code == 202
        original = wait_until(profiles)

        restart(host)

        assert studio.post("/api/jobs/warm").status_code == 202
        replacement = wait_until(lambda: profiles() - original)
        assert len(replacement) == 1

        assert studio.post("/api/jobs/warm").status_code == 202
        assert profiles() - original == replacement

        opened = studio.post("/api/projects/reach/op/readProjectOpened", json={})
        assert opened.status_code == 200, opened.text
        submitted = studio.post("/api/projects/reach/train-runs", json={
            "revision": opened.json()["snapshot"]["revision"], "token": "restart-train",
            "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
        })
        assert submitted.status_code == 202, submitted.text
        item, = submitted.json()["items"]
        assert item["disposition"] == "admitted"
        job = item["job_id"]
        wait_until(lambda: job_row(host, job, "succeeded"))
        profile, = replacement
        assert _worker_token(host, job) == profile.parent.name


@pytest.mark.real_process("After a restart the Host must keep one real idle job worker for the next Train.")
@pytest.mark.parametrize("desktop_owned", [False, True], ids=["standalone", "desktop-owned"])
def test_warming_after_restart_keeps_one_idle_worker_for_the_next_train(
    tmp_path, monkeypatch, request, desktop_owned,
):
    host = request.getfixturevalue("local_host")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "intents.jsonl"))
    if desktop_owned:
        monkeypatch.setenv("FEEDBAX_DESKTOP_RELEASE_ROOT", str(Path(sys.executable).resolve().parent.parent))
    else:
        monkeypatch.delenv("FEEDBAX_DESKTOP_RELEASE_ROOT", raising=False)
    minimal_worker.train_with(monkeypatch, tmp_path)
    projects = tmp_path / "projects"
    _project(projects / "reach", batches=2)
    app = create_app(projects_dir=projects)

    def workers():
        return set((host.root / "workers").glob("*/profile.json"))

    with TestClient(app) as studio:
        assert studio.post("/api/jobs/warm").status_code == 202
        original = wait_until(workers)
        restart(host)
        assert studio.post("/api/jobs/warm").status_code == 202
        (replacement,) = wait_until(lambda: workers() - original)
        assert studio.post("/api/jobs/warm").status_code == 202

        opened = studio.post("/api/projects/reach/op/readProjectOpened", json={})
        assert opened.status_code == 200, opened.text
        submitted = studio.post("/api/projects/reach/train-runs", json={
            "revision": opened.json()["snapshot"]["revision"], "token": "restart-train",
            "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
        })
        assert submitted.status_code == 202, submitted.text
        (item,) = submitted.json()["items"]
        job = item["job_id"]
        minimal_worker.release(tmp_path, job)
        wait_until(lambda: job_row(host, job, "succeeded"))
        assert _worker_token(host, job) == replacement.parent.name
        assert workers() - original == {replacement}, "The pool keeps a worker beside the one that served the Train."


@pytest.mark.real_process(
    "An owned Host exits under a running real Train, and the Train resumes from its checkpoint "
    "on a new Host."
)
def test_background_interrupt_retires_owned_host_and_resumes_exact_train(tmp_path, monkeypatch, private_hosts):
    from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
    from feedbax.contracts.refusal import Refused
    from feedbax.host.process import process_group_member_pids
    from feedbax.jobs import JobService
    from tests.support.application_registry import new_application_registry_bundle
    from feedbax.host.method_checkpoint import read_method_checkpoint
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.web.services.project_folder import ProjectFolderService

    root = private_hosts / "host"
    runtime = os.path.realpath(sys.executable)
    release = Path(runtime).parent.parent
    monkeypatch.setenv("FEEDBAX_DESKTOP_RELEASE_ROOT", str(release))
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))
    projects = tmp_path / "projects"
    _project(projects / "reach", batches=1000)
    folders = ProjectFolderService(projects, application_registries())
    app = create_app(projects_dir=projects)
    host = HostClient(root, interpreter=Path(sys.executable))
    owner = host.ping()["pid"]
    plan = folders.read_plan("reach", revision=None)
    try:
        with TestClient(app):
            jobs = app.state.job_service
            (run,) = plan.plan.runs
            (item,) = jobs.admit_plan(folders, plan, run_keys=(run.key,), token="first").items
            attempt = item.job_id

            def checkpointed():
                row = job_row(host, attempt, "running")
                return row if row and row["checkpoint"] else None

            before = wait_until(checkpointed)
            source = PublishedTrainingCheckpoint.model_validate(before["checkpoint"])
            model = read_method_checkpoint(
                source.checkpoint_root, source.pointer, components=new_application_registry_bundle().components,
                model_store=ImmutableArtifactBlobProvider(plan.store_path),
            ).model
            assert model is not None
            model.provider.verify_object(model.replicas[0].arrays)
            before_cursor = host.events(None)["cursor"]
            result = asyncio.run(Retirement(jobs.host, _service(release)).stop("interrupt"))
            assert result["status"] == "ready_to_stop", result
            assert not host.address.exists()
            assert process_group_member_pids(before["worker_pid"]) == ((), None)
            with pytest.raises(Refused) as absent:
                jobs.host.ping()
            assert isinstance(absent.value.__cause__, FileNotFoundError)
            assert not host.address.exists()
        assert host.retire_runtime(runtime, str(release), "interrupt") == {"status": "absent"}
        assert host.ping()["pid"] != owner
        interrupted = job_row(host, attempt, "interrupted")
        assert interrupted is not None and interrupted["checkpoint"] == before["checkpoint"]
        assert interrupted["outcome"]["error"]["code"] == "service_stopped"
        terminal = [
            event for event in host.events(after=before_cursor)["events"]
            if event["job_id"] == attempt and event["kind"] == "terminal"
        ]
        assert len(terminal) == 1
        resumed = resume(JobService(host, new_application_registry_bundle()), plan, attempt, "resume", guards=no_guards)
        assert resumed.continues == attempt
        (successor,) = host.jobs(job_id=resumed.job_id, include_launch=True)
        assert successor["launch"]["payload"]["resume"] == before["checkpoint"]
        done = wait_until(lambda: job_row(host, resumed.job_id, "succeeded"))
        assert done["progress"]["completed"] == 1000
    finally:
        wait_until(lambda: host.retire_runtime(runtime, str(release), "force")["status"] == "absent")


@pytest.mark.real_process("A real service process sent a signal must wait for its runtime's release, then exit successfully.")
def test_service_signal_waits_for_runtime_release_and_exits_successfully(tmp_path):
    marker = tmp_path / "ready"
    completed = tmp_path / "released"
    with subprocess.Popen([sys.executable, "-c", """
import asyncio
import signal
import sys
from pathlib import Path
from feedbax.desktop.__main__ import _serve_until_stopped
from feedbax.desktop.transport import ScriptedWindows

ready, released = map(Path, sys.argv[1:])

class Server:
    started = False

    def __init__(self):
        self.exit = asyncio.Event()

    @property
    def should_exit(self):
        return self.exit.is_set()

    @should_exit.setter
    def should_exit(self, value):
        if value:
            self.exit.set()

    async def serve(self, *, sockets):
        self.started = True
        ready.touch()
        await self.exit.wait()
        assert released.exists()

class Runtime:
    async def stop(self, disposition):
        assert disposition == "interrupt"
        released.touch()
        return {"status": "ready_to_stop"}

async def run():
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    await _serve_until_stopped(Server(), Runtime(), [], stop, windows=ScriptedWindows())

asyncio.run(run())
""", str(marker), str(completed)]) as process:
        try:
            wait_until(marker.exists)
            process.terminate()
            assert process.wait(timeout=HANG_SECONDS) == 0 and completed.exists()
        finally:
            if process.poll() is None:
                process.kill()


def test_retiring_an_idle_owned_host_reports_ready_to_stop_once_it_has_released_its_root(tmp_path, monkeypatch):
    """`retire-host defer` ends an idle Host that owns the release's runtime. The Host releases `host.lock` after it
    has closed its address; the release is held open here until the retiring client has read the root as held."""
    import fcntl
    import threading
    from feedbax import process_state
    from feedbax.host import daemon
    from tests.support.inline_host import inline_host_at

    runtime = Path(os.path.realpath(sys.executable))
    release = runtime.parent.parent
    monkeypatch.setenv("FEEDBAX_DESKTOP_RELEASE_ROOT", str(release))
    read_while_held = threading.Event()
    probe, init = process_state.held, daemon.Host.__init__

    def observed_held(lock: Path) -> bool:
        if probe(lock):
            read_while_held.set()
            return True
        return False

    def held_release(self, *args, **kwargs):
        init(self, *args, **kwargs)
        release_root = self.lock.close

        def close():
            read_while_held.wait(HANG_SECONDS)
            release_root()

        self.lock.close = close

    monkeypatch.setattr(process_state, "held", observed_held)
    monkeypatch.setattr(daemon.Host, "__init__", held_release)

    def held(lock: Path) -> bool:
        with lock.open("a") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    with inline_host_at(tmp_path / "host") as client:
        result = Retirement(HostClient(client.root, interpreter=None), _service(release, runtime)).retire("defer")
        assert result == {"status": "ready_to_stop", "disposition": "defer"}
        assert read_while_held.is_set()
        assert not held(client.root / "host.lock")
