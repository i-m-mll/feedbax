"""A warm worker serves deliveries one after another until a retirement rule ends it."""

from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from feedbax.host import HostClient, Job
from feedbax.host.io import receive
from feedbax.host.launcher import BOOTSTRAP, HOST_FILES
from feedbax.host.protocol import MAX_RPC_BYTES
from tests.support import minimal_worker
from tests.support.hang import HANG_SECONDS
from tests.support.host import admit, inline_job, job_row, wait_until
from tests.support.inline_host import InlineExecutor, inline_host_at
from tests.support.application_registry import application_registries, new_application_registry_bundle


def _run(host, control: Path, name: str, **modes) -> dict:
    job = Job(name, name, {f"request-{name}": "kept"}, minimal_worker.launch(control, **modes))
    minimal_worker.release(control, job.id)
    admit(host, name, job)
    return wait_until(lambda: (row := job_row(host, job.id)) and row["state"] not in ("queued", "assigned", "running") and row)


@pytest.mark.real_process("Each Host bootstrap role must reach ready in a fresh isolated interpreter.")
def test_host_bootstrap_roles_reach_ready_without_project_dependencies(tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"warm_entrypoint": "missing_executor:main", "preload": []}))
    for role in ("launcher", "worker"):
        controller, child = socket.socketpair()
        with controller, child, (tmp_path / "report").open("wb") as report:
            controller.shutdown(socket.SHUT_WR)
            report_fds = (report.fileno(),) if role == "worker" else ()
            descriptors = (child.fileno(), *report_fds)
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-c", BOOTSTRAP, str(HOST_FILES), role,
                 *map(str, descriptors), str(profile)],
                pass_fds=descriptors, capture_output=True, text=True, timeout=HANG_SECONDS,
            )
            assert result.returncode == 0, (role, result.stderr)
            child.close()
            assert receive(controller, MAX_RPC_BYTES)["kind"] == "ready", role


@pytest.mark.real_process("One real worker must serve other projects until it loads project code.")
def test_worker_serves_other_projects_until_it_loads_project_code(local_host, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for project in (first, second):
        project.mkdir()
    (second / "plugin.py").write_text("")
    a = _run(local_host, tmp_path, "a", project_root=first)
    b = _run(local_host, tmp_path, "b", project_root=second)
    loads = _run(local_host, tmp_path, "loads", project_root=second, load=second / "plugin.py")
    same = _run(local_host, tmp_path, "same", project_root=second)
    other = _run(local_host, tmp_path, "other", project_root=first)
    assert [row["state"] for row in (a, b, loads, same, other)] == ["succeeded"] * 5
    assert a["worker_pid"] == b["worker_pid"] == loads["worker_pid"] == same["worker_pid"]
    assert b["delivery"] == same["delivery"] == 1
    assert other["worker_pid"] != a["worker_pid"]


@pytest.mark.real_process("A real worker must retire after a failure, a left thread or a changed source.")
@pytest.mark.parametrize("rule", ["failed", "thread", "source"])
def test_worker_retires_after_a_failure_a_left_thread_or_a_changed_source(local_host, tmp_path, rule):
    module = tmp_path / "loaded.py"
    module.write_text("")
    first = _run(
        local_host, tmp_path, "first", fail=rule == "failed", leave_thread=rule == "thread",
        load=module if rule == "source" else None,
    )
    assert first["state"] == ("failed" if rule == "failed" else "succeeded")
    if rule == "source":
        module.write_text("CHANGED = True\n")
    after = _run(local_host, tmp_path, "after")
    assert after["state"] == "succeeded"
    assert after["worker_pid"] != first["worker_pid"]


def test_a_batch_of_one_profile_keeps_one_worker_per_slot(tmp_path, monkeypatch):
    """Thirty small jobs of one profile on three slots start three workers and close none while a job waits, though
    each worker reports ready only once the Host has seen its delivery end, as a process's report can. Caught: the
    idle trim closed a worker whose delivery had just ended, before it reported ready, so the next job started a cold
    one ([issue:2f0ce7b])."""
    from feedbax.host.daemon import Host
    from tests.support import inline_host

    starts, closed_while_queued = [], []

    class Counting(InlineExecutor):
        def start(self, *args):
            starts.append(args[2])
            return super().start(*args)

    class LateReady:
        def __init__(self, control):
            self.control = control
            self.job: str | None = None

        def __getattr__(self, name):
            return getattr(self.control, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.control.close()

        @contextmanager
        def makefile(self, mode):
            with self.control.makefile(mode) as stream:
                yield SimpleNamespace(readline=lambda limit: self._delivered(stream.readline(limit)))

        def _delivered(self, line):
            if line:
                self.job = json.loads(line)["job_id"]
            return line

        def sendall(self, data):
            if self.job is not None:
                wait_until(lambda: (row := job_row(host, self.job)) and row["outcome"])
            self.control.sendall(data)

    serve = inline_host.serve
    monkeypatch.setattr(inline_host, "serve", lambda profile, control, *args: serve(profile, LateReady(control), *args))
    close = Host._close_control

    def counted(host, worker):
        if worker.connected and host.store.db.execute("SELECT 1 FROM jobs WHERE state='queued'").fetchone():
            closed_while_queued.append(worker.pid)
        close(host, worker)

    monkeypatch.setattr(Host, "_close_control", counted)
    with inline_host_at(tmp_path / "host", executor=Counting) as host:
        host.policy(compute=3)
        jobs = [inline_job(f"small-{index}", "pass") for index in range(30)]
        admit(host, "batch", *jobs)
        rows = [wait_until(lambda job=job: (row := job_row(host, job.id)) and row["outcome"] and row) for job in jobs]
        assert {row["state"] for row in rows} == {"succeeded"}
        assert (len(starts), closed_while_queued) == (3, [])


@pytest.mark.real_process(
    "Real Train workers, one serving its second delivery and one serving the first job of a new Host, write the same"
    " checkpoint arrays."
)
def test_reused_worker_trains_the_same_checkpoints_as_a_fresh_one(private_host, tmp_path, monkeypatch, private_hosts):
    from feedbax.jobs import JobService
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.desktop_background_activity import _project

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    projects = {name: tmp_path / name / "projects" for name in ("earlier", "reused", "fresh")}
    _project(projects["earlier"] / "reach", batches=3)
    for name in ("reused", "fresh"):
        _project(projects[name] / "reach", batches=2)
    registries = new_application_registry_bundle()

    def train(host: HostClient, name: str) -> dict:
        folders = ProjectFolderService(projects[name], application_registries())
        plan = folders.read_plan("reach", revision=None)
        (run,) = plan.plan.runs
        (item,) = JobService(host, registries).admit_plan(folders, plan, run_keys=(run.key,), token=name).items
        return wait_until(lambda: job_row(host, item.job_id, "succeeded"))

    def blobs(name: str) -> set[str]:
        return {path.name for path in (projects[name] / "reach" / "results").glob("**/transactions/*/blobs/*.safetensors")}

    earlier = train(private_host, "earlier")
    reused = train(private_host, "reused")
    fresh_host = HostClient(private_hosts / "fresh", interpreter=Path(sys.executable))
    fresh = train(fresh_host, "fresh")
    assert reused["worker_pid"] == earlier["worker_pid"] and reused["delivery"] == 1
    assert fresh["worker_pid"] != reused["worker_pid"] and [job["id"] for job in fresh_host.jobs()] == [fresh["id"]]
    assert blobs("reused") and blobs("reused") == blobs("fresh")
