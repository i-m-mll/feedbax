"""The Host's protocol, dependencies, completions and recovery, with real command workers.

A test's Host is the product's `Host` in this process (`local_host`), so its workers
are real processes and restarting it is ending this Host object and serving its root with a new one. The tests
marked `real_process` are about a Host process itself.
"""

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import psutil
import pytest

from feedbax.contracts.refusal import Refused
from feedbax.contracts.jobs import DependencyEnded, JobOutcome, StudioActivityJob
from feedbax.host import AdmissionItem, Edge, HostClient, HostDefect, Job, Launch
from tests.support import minimal_worker
from tests.support.application_registry import new_application_registry_bundle
from tests.support.hang import HANG_SECONDS
from tests.support.host import (
    HELD_UNTIL_STOPPED, admit, ended, held_until_released, job_row, restart, run_job, stream_start, until_exists, wait_until,
    wait_until_async,
)
from tests.support.inline_host import inline_host_at, serving_at


def _exited(client: HostClient) -> bool:
    return not serving_at(client.root).running()


def _wait_until_ended(client: HostClient, workers: list[int]) -> None:
    """Wait for the Host to exit and for `workers` to end. A Host whose files are being removed answers no reads, so its
    events are not followed meanwhile, as `wait_until` would."""
    asyncio.run(wait_until_async(lambda: _exited(client) and all(_ended(pid) for pid in workers)))


def _ended(pid: int) -> bool:
    # A worker of a Host in this process is a child of this process, and stays a zombie of it once ended.
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.mark.real_process("A real worker's attempt and the event cursor must survive a restart of its Host.")
def test_host_keeps_attempt_and_cursor_across_daemon_restart(local_host, tmp_path):
    executions = tmp_path / "executions"
    release = tmp_path / "release"
    source = f"""
from pathlib import Path
import time
with open({str(executions)!r}, "a") as stream:
    print("started", file=stream)
print("live", flush=True)
{held_until_released(release)}print("completed", flush=True)
"""
    main = run_job("main", source)
    alias = run_job("alias", source, request=next(iter(main.requests)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(admit, local_host, "same-token", main)
        second = pool.submit(admit, local_host, "same-token", main)
        assert first.result() == second.result()
    attached = admit(local_host, "attach", alias)
    assert attached["items"][0]["job_id"] == main.id
    assert attached["items"][0]["disposition"] == "attached"
    wait_until(lambda: executions.exists() and job_row(local_host, main.id, "running"))
    before = local_host.jobs_snapshot()
    assert before["jobs"][0]["state"] == "running"
    events = local_host.root / "deliveries" / main.id / str(before["jobs"][0]["delivery"]) / "events.jsonl"
    assert events.exists()
    restart(local_host)
    release.touch()
    finished = wait_until(lambda: job_row(local_host, main.id, "succeeded"))
    wait_until(lambda: not events.exists())
    assert finished["worker_pid"] == before["jobs"][0]["worker_pid"]
    assert finished["delivery"] == 1
    assert executions.read_text().splitlines() == ["started"]
    assert admit(local_host, "same-token", main) == first.result()
    assert local_host.submissions(token="same-token") == [first.result()]
    assert admit(local_host, "repeat-job-id", main)["items"][0]["job_id"] == main.id
    assert len(local_host.jobs()) == 1
    tail = local_host.events(before["cursor"], projects=["project"])
    assert sum(event["kind"] == "terminal" for event in tail["events"]) == 1
    assert local_host.job_log(main.id)["text"].splitlines()[-2:] == ["live", "completed"]
    other = local_host.events(before["cursor"], projects=["other"])
    assert other["events"] == []
    assert other["cursor"] == tail["head"]


@pytest.mark.real_process("A real worker's publication must release its dependent with no client asking.")
def test_publication_releases_one_dependent_without_client(local_host, tmp_path):
    release = tmp_path / "release"
    side_effect = tmp_path / "dependent"
    parent = run_job(
        "parent",
        f"""
import os
import time
from pathlib import Path
with open(os.environ["FEEDBAX_HOST_EVENT_LOG"], "a") as stream:
    stream.write('{{"kind":"publication","data":{{"key":"checkpoint:7","checkpoint":{{"step":7}}}}}}\\n')
    stream.flush()
    os.fsync(stream.fileno())
{held_until_released(release)}""",
    )
    dependent = run_job(
        "dependent",
        f"from pathlib import Path; Path({str(side_effect)!r}).touch()",
        edges=(Edge(parent.id, "checkpoint:7"),),
        slot="light",
    )
    blocked = run_job("blocked", "", edges=(Edge(parent.id, "checkpoint:8"),))
    admit(local_host, "dag", blocked, dependent, parent)
    wait_until(side_effect.exists)
    assert job_row(local_host, parent.id)["state"] == "running"
    assert job_row(local_host, parent.id)["checkpoint"] == {"step": 7}
    release.touch()
    wait_until(lambda: job_row(local_host, dependent.id, "succeeded"))
    wait_until(lambda: job_row(local_host, blocked.id, "blocked"))
    wait_until(lambda: job_row(local_host, parent.id, "succeeded"))
    notices = {event["kind"]: event["data"] for event in local_host.job_events(parent.id)["events"]}
    assert notices["publication"] == {"key": "checkpoint:7"}
    assert notices["terminal"] == {"outcome": "succeeded"}


@pytest.mark.real_process("Real job workers publish a key twice, and only the one whose data differs must fail.")
def test_a_key_published_again_fails_the_job_only_when_its_data_differs(local_host):
    def publishing(name, *data):
        lines = "".join(
            json.dumps({"kind": "publication", "data": {"key": "checkpoint:1"} | item}) + "\n" for item in data
        )
        return run_job(name, f"""
import os
with open(os.environ["FEEDBAX_HOST_EVENT_LOG"], "a") as stream:
    stream.write({lines!r})
""")

    same = publishing("same", {"step": 1}, {"step": 1})
    different = publishing("different", {"step": 1}, {"step": 2})
    admit(local_host, "published-again", same, different)
    assert wait_until(lambda: job_row(local_host, same.id, "succeeded"))
    failed = wait_until(lambda: job_row(local_host, different.id, "failed"))
    assert set(failed["outcome"]["error"]) == {"defect"}


@pytest.mark.parametrize("removed", ["cwd", "interpreter"])
def test_a_job_whose_checkout_is_gone_fails_naming_it_and_its_dependents_point_to_it(private_inline_host, tmp_path, removed):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    interpreter = tmp_path / "python-gone"
    job = run_job("queued", "")
    launch = (
        replace(job.launch, cwd=str(checkout)) if removed == "cwd"
        else replace(job.launch, argv=(str(interpreter), "-c", ""), warm_entrypoint=minimal_worker.ENTRYPOINT)
    )
    queued = replace(job, launch=launch)
    dependent = run_job("dependent", "", edges=(Edge(queued.id),))
    shutil.rmtree(checkout) if removed == "cwd" else None
    admit(private_inline_host, "removed", dependent, queued)
    failed = wait_until(lambda: job_row(private_inline_host, queued.id, "failed"))
    assert failed["outcome"]["error"]["code"] == "checkout_removed"
    assert failed["outcome"]["error"]["path"] == (str(checkout) if removed == "cwd" else str(interpreter))
    blocked = wait_until(lambda: job_row(private_inline_host, dependent.id, "blocked"))
    assert blocked["outcome"]["error"]["code"] == "dependency_ended"
    assert blocked["outcome"]["error"]["prerequisite"] == queued.id
    assert JobOutcome.model_validate(blocked["outcome"]).error == DependencyEnded(prerequisite=queued.id)


@pytest.mark.real_process("Real job workers must release a dependent only on the completion of the attempt its edge names.")
@pytest.mark.parametrize("stop_first", [False, True])
def test_completion_edges_are_bound_to_one_attempt(local_host, tmp_path, stop_first):
    """Exercise real daemon scheduling with controlled worker events."""
    deliveries = tmp_path / "deliveries"
    launch = minimal_worker.launch(tmp_path)
    prefix = Job("prefix", "project", {"prefix-request": "kept"}, launch)
    successor = run_job(
        "successor",
        f"from pathlib import Path; Path({str(deliveries)!r}).open('a').write('started\\n')",
        edges=(Edge(prefix.id),),
        slot="light",
    )
    submission = admit(local_host, "phases", successor, prefix)
    wait_until(lambda: job_row(local_host, prefix.id)["checkpoint"] == minimal_worker.CHECKPOINT)
    assert job_row(local_host, successor.id)["state"] == "queued"
    assert not deliveries.exists()
    if stop_first:
        assert local_host.stop([prefix.id], "checkpoint")[0]["state"] == "stopping"
        assert wait_until(lambda: job_row(local_host, prefix.id, "stopped"))["checkpoint"]
        blocked = wait_until(lambda: job_row(local_host, successor.id, "blocked"))
        assert blocked["outcome"]["error"]["code"] == "dependency_ended"
        continued = Job("continued", prefix.project, prefix.requests, launch, continues=prefix.id)
        admit(local_host, "continuation", continued)
        minimal_worker.release(tmp_path, continued.id)
        wait_until(lambda: job_row(local_host, continued.id, "succeeded"))
        assert job_row(local_host, successor.id)["state"] == "blocked"
        assert not deliveries.exists()
    else:
        minimal_worker.release(tmp_path, prefix.id)
        finished = wait_until(lambda: job_row(local_host, successor.id, "succeeded"))
        assert finished["delivery"] == 1
        assert admit(local_host, "phases", successor, prefix) == submission
        assert deliveries.read_text().splitlines() == ["started"]


@pytest.mark.real_process("A real warm worker must report a checkpoint stop and a typed error.")
def test_warm_entrypoint_reports_checkpoint_stop_and_typed_error(local_host, tmp_path):
    local_host.warm(minimal_worker.launch(tmp_path))
    first = Job("first", "project", {"request": "kept"}, minimal_worker.launch(tmp_path))
    admit(local_host, "stop", first)
    wait_until(lambda: job_row(local_host, first.id, "running"))
    assert local_host.stop([first.id], "checkpoint")[0]["state"] == "stopping"
    stopped = wait_until(lambda: job_row(local_host, first.id, "stopped"))
    assert stopped["checkpoint"] == minimal_worker.CHECKPOINT
    continued = Job("continued", "project", {"request": "kept"}, minimal_worker.launch(tmp_path, fail=True), continues=first.id)
    independent = Job("independent", "project", {"request": "kept"}, minimal_worker.launch(tmp_path))
    admit(local_host, "rerun", independent)
    wait_until(lambda: job_row(local_host, independent.id, "running"))
    with pytest.raises(Refused) as refusal:
        admit(local_host, "resume", continued)
    assert refusal.value.refusals[0].code == "attempt_already_running"
    local_host.stop([independent.id], "checkpoint")
    wait_until(lambda: job_row(local_host, independent.id, "stopped"))
    admit(local_host, "resume", continued)
    failed = wait_until(lambda: job_row(local_host, continued.id, "failed"))
    assert failed["continues"] == first.id
    assert set(failed["outcome"]["error"]) == {"defect"}


@pytest.mark.real_process("A Resume must retire only the attempt it continues, with attempts run by real workers.")
def test_studio_resume_retires_only_the_continued_attempt(local_host, monkeypatch, tmp_path):
    from feedbax.contracts.model_origin import ModelProductKey
    from feedbax.job_requests import JobConflict, ResumedRun
    from feedbax.jobs import JobService

    class Resumed:
        """The launch of this worker's continuation, which reads none of a Train's inputs."""

        def model_copy(self, update):
            return self

        def model_dump(self, **_):
            return {}

    monkeypatch.setattr(JobService, "_resumed_train", staticmethod(lambda *args, **kwargs: Resumed()))

    worker = "import os\n" + until_exists('os.environ["FEEDBAX_HOST_STOP_FILE"]') + """
import json
from pathlib import Path

with Path(os.environ["FEEDBAX_HOST_EVENT_LOG"]).open("a") as log:
    log.write(json.dumps({"kind": "result", "data": {
        "outcome": "stopped", "checkpoint": {"step": 4},
    }}) + "\\n")
"""
    job = replace(
        run_job("first", worker, request="train:" + "0" * 64),
        data={"run_key": "run", "stage_id": "train", "scenario_id": "base",
              "label": "Train", "coordinates": {}, "manifest_root": str(tmp_path)},
    )
    run = ResumedRun(
        project=job.project, key=ModelProductKey(variant="base", step="train", row="run"),
        request=next(iter(job.requests)), store=tmp_path, project_root=tmp_path,
        data={key: value for key, value in job.data.items() if key != "manifest_root"},
    )
    admit(local_host, "first", job)
    service = JobService(local_host, new_application_registry_bundle())

    def stop(job_id):
        wait_until(lambda: job_row(local_host, job_id, "running"))
        service.stop([job_id], "checkpoint")
        wait_until(lambda: job_row(local_host, job_id, "stopped"))

    def eligible():
        return {
            row.job_id for row in service.activity_snapshot().rows
            if isinstance(row, StudioActivityJob) and "resume" in row.allowed_actions
        }

    stop(job.id)
    assert eligible() == {job.id}
    cursor = service.activity_snapshot().cursor
    successor = service.resume(run, job.id, "resume", guards=())
    assert successor.continues == job.id
    assert service.resume(run, job.id, "resume", guards=()).job_id == successor.job_id
    assert eligible() == set()
    page = service.activity_page(after=cursor, wait=0)
    assert any(
        entry.event["job_id"] == job.id and isinstance(entry.activity, StudioActivityJob)
        and not entry.activity.can_resume and "resume" not in entry.activity.allowed_actions
        for entry in page.entries
    )

    stop(successor.job_id)
    restart(local_host)
    assert eligible() == {successor.job_id}
    with pytest.raises(JobConflict, match="already has a continuation"):
        service.resume(run, job.id, "retired", guards=())

    newest = service.resume(run, successor.job_id, "current", guards=())
    assert newest.continues == successor.job_id


@pytest.mark.real_process("A real worker that ignores SIGTERM must be killed, and its end told apart from a worker fault.")
def test_force_escalates_and_separates_interruption_from_worker_fault(local_host, tmp_path):
    child_pid = tmp_path / "child-pid"
    ignores_term = run_job(
        "ignores-term",
        f"""
import os
import signal
import sqlite3
import time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(child_pid)!r}).write_text(str(os.getpid()))
{HELD_UNTIL_STOPPED}""",
    )
    admit(local_host, "force", ignores_term)
    wait_until(lambda: child_pid.exists() and child_pid.read_text())
    local_host.stop([ignores_term.id], "force")
    # The worker ignores the stop's SIGTERM and holds until killed, so it ends only by the Host's escalation.
    stopped = wait_until(lambda: job_row(local_host, ignores_term.id, "stopped"))
    assert stopped["stop_mode"] == "force"
    assert not psutil.pid_exists(int(child_pid.read_text()))

    crash = run_job("crash", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
    admit(local_host, "crash", crash)
    outcome = wait_until(lambda: job_row(local_host, crash.id, "interrupted"))["outcome"]
    assert outcome["signal"] == signal.SIGKILL
    assert outcome["error"]["code"] == "worker_interrupted"

    fault = run_job("fault", "import os, signal; os.kill(os.getpid(), signal.SIGABRT)")
    admit(local_host, "fault", fault)
    outcome = wait_until(lambda: job_row(local_host, fault.id, "failed"))["outcome"]
    assert outcome["signal"] == signal.SIGABRT
    assert outcome["error"]["code"] == "worker_signal"


@pytest.mark.real_process("A real worker's terminal that one Host died committing must be committed by the next Host.")
def test_host_that_dies_committing_a_terminal_commits_it_on_the_next_host(local_host, tmp_path, monkeypatch):
    from feedbax.host.store import Store

    job = Job("attempt", "project", {"request": "kept"}, minimal_worker.launch(tmp_path))
    finished = Store.finished
    died = []

    def die_once(self, row, outcome, **settled):
        if row["id"] == job.id and not died:
            died.append(row["id"])
            # The Host ends here, before the terminal is committed, as a Host process killed here would.
            raise asyncio.CancelledError
        return finished(self, row, outcome, **settled)

    monkeypatch.setattr(Store, "finished", die_once)
    admit(local_host, "attempt", job)
    wait_until(lambda: job_row(local_host, job.id, "running"))
    minimal_worker.release(tmp_path, job.id)
    wait_until(lambda: died and _exited(local_host))
    restart(local_host)
    row = wait_until(lambda: (row := job_row(local_host, job.id))["outcome"] is not None and row)
    assert (row["state"], row["delivery"]) == ("succeeded", 1), row
    terminals = [event for event in local_host.events(stream_start(local_host))["events"] if event["kind"] == "terminal"]
    assert [event["job_id"] for event in terminals] == [job.id]


def test_admission_of_cyclic_dependencies_leaves_no_partial_jobs(private_inline_host):
    a = run_job("a", "", edges=(Edge("b"),))
    b = run_job("b", "", edges=(Edge("a"),))
    with pytest.raises(HostDefect):
        admit(private_inline_host, "cycle", a, b)
    assert private_inline_host.jobs() == []
    assert private_inline_host.submissions(token="cycle") == []
    assert private_inline_host.events(stream_start(private_inline_host))["events"] == []


def test_an_operation_that_cannot_read_its_store_answers_with_a_defect_whose_cause_is_logged(private_inline_host, tmp_path, caplog):
    """Caught: the Host closing the connection unanswered and unlogged when an operation met a file error, which a
    client reported as "host socket closed before a complete message" and as a Studio that is not running."""
    blocking = tmp_path / "blocking"
    blocking.write_text("")
    with pytest.raises(HostDefect) as raised:
        private_inline_host.output_facts(project="p", manifest_root=str(blocking / "results"), requests=["train:t"])
    assert any(
        record.exc_info and raised.value.ref in record.getMessage() and str(blocking) in str(record.exc_info[1])
        for record in caplog.records
    )
    assert private_inline_host.ping()["pid"] == os.getpid()


@pytest.mark.real_process("The Host must go on running the other job in a real worker after a defect ends the one it observed.")
def test_a_defect_observing_one_job_ends_that_job_and_the_host_goes_on(local_host, monkeypatch, caplog):
    """[issue:e7a6742]: following one job raises. Caught: the Host exits, and the next client starts another into
    the same job; or the job ends without the ref under which the defect is logged; or the other job is not run."""
    from feedbax.host.daemon import Host

    broken, other = run_job("broken", "pass"), run_job("other", "pass")
    observe = Host._observe

    def failing(self, row, paths, *, recovering):
        if row["id"] == broken.id:
            raise RuntimeError("observing failed")
        observe(self, row, paths, recovering=recovering)

    monkeypatch.setattr(Host, "_observe", failing)
    admit(local_host, "defect", broken, other)
    failed = ended(local_host, broken.id)
    assert failed["state"] == "failed" and set(failed["outcome"]["error"]) == {"defect"}, failed
    assert any(
        record.exc_info and record.getMessage().split()[1] == failed["outcome"]["error"]["defect"]
        and str(record.exc_info[1]) == "observing failed"
        for record in caplog.records
    )
    assert ended(local_host, other.id)["state"] == "succeeded"
    assert local_host.ping()["pid"] == os.getpid()


@pytest.mark.real_process("A job must succeed in a real worker before admission rechecks it against an earlier snapshot.")
def test_admit_rechecks_success_after_service_snapshot(local_host):
    first = run_job("first", "", request="request")
    followup = run_job("followup", "", request=next(iter(first.requests)))
    initial_cursor = local_host.jobs_snapshot()["cursor"]
    admit(local_host, "first", first)
    wait_until(lambda: job_row(local_host, first.id, "succeeded"))
    unrelated = run_job("unrelated", "")
    items = [
        AdmissionItem("unrelated", unrelated),
        AdmissionItem("followup", followup, checked_through=initial_cursor),
    ]
    with pytest.raises(Refused) as changed:
        local_host.admit("followup", items, record={})
    assert changed.value.refusals[0].code == "admission_changed"
    assert job_row(local_host, "unrelated") is None
    assert local_host.submissions(token="followup") == []
    # Explicit rerun is independent of the service's previously observed success.
    admit(local_host, "followup", followup)
    wait_until(lambda: job_row(local_host, followup.id, "succeeded"))


@pytest.mark.real_process("Only a real Host process can outlive the lock it released; shutdown must wait for its exit.")
def test_shutdown_returns_once_the_host_process_has_exited(private_hosts):
    client = HostClient(private_hosts / "host", interpreter=Path(sys.executable))
    pid = client.ping()["pid"]
    assert client.shutdown("force")["status"] == "exited"
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.real_process("A Host process sent SIGTERM exits at once, ending a worker still importing and a client's long poll.")
def test_sigterm_ends_the_host_without_waiting_for_a_warm_or_a_long_poll(tmp_path, private_hosts):
    (tmp_path / "slow_import.py").write_text(HELD_UNTIL_STOPPED + "def main(*args, **kwargs):\n    return 0\n")
    client = HostClient(private_hosts / "host", interpreter=Path(sys.executable))
    pid = client.ping()["pid"]
    client.warm(Launch((sys.executable,), cwd=str(tmp_path), warm_entrypoint="slow_import:main", payload={}))
    profiles = client.root / "workers"
    wait_until(lambda: any(profiles.glob("*/profile.json")))

    def process_exists(process):
        try:
            os.kill(process, 0)
        except ProcessLookupError:
            return False
        return True

    def alive(pattern):
        return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0

    assert wait_until(lambda: alive(str(profiles)))

    def waiting():
        # A reply would mean the Host served the poll to its end before exiting. The poll, a read, is asked again once
        # the Host has ended, and this client starts no Host to answer it.
        with pytest.raises(Refused) as ended:
            HostClient(client.root, interpreter=None).events(stream_start(client), wait=30)
        assert ended.value.refusals[0].code == "host_disconnected"

    def connections():
        return len(psutil.Process(pid).net_connections(kind="unix"))

    idle = connections()
    with ThreadPoolExecutor(1) as pool:
        poll = pool.submit(waiting)
        wait_until(lambda: connections() > idle)
        os.kill(pid, signal.SIGTERM)
        assert wait_until(lambda: not process_exists(pid))
        poll.result(timeout=HANG_SECONDS)
    assert wait_until(lambda: not alive(str(profiles)))


def _started_with_a_live_job(client, tmp_path):
    """Give the Host at `client.root` a warm worker and a running job; return the worker processes it holds."""
    (tmp_path / "idle_import.py").write_text("def main(*args, **kwargs):\n    return 0\n")
    client.warm(Launch((sys.executable,), cwd=str(tmp_path), warm_entrypoint="idle_import:main", payload={}))
    job = run_job("held", HELD_UNTIL_STOPPED)
    admit(client, "held", job)
    worker = wait_until(lambda: job_row(client, job.id, "running"))["worker_pid"]
    pool = wait_until(lambda: [
        process.pid for process in psutil.process_iter(["cmdline"])
        if any(str(client.root / "workers") in part for part in process.info["cmdline"] or ())
        and process.pid != worker
    ])
    return job, [worker, *pool]


@pytest.mark.real_process("Shutdown must end the Host with its live jobs and their real workers.")
def test_shutdown_ends_the_host_with_its_live_jobs_and_workers(tmp_path):
    root = tmp_path / "host"
    with inline_host_at(root, executor=None) as client:
        job, workers = _started_with_a_live_job(client, tmp_path)
        assert client.shutdown("defer") == {"status": "deferred", "jobs": [job.id], "foreign": False}
        assert job_row(client, job.id, "running")
        assert client.shutdown() == {"status": "exited", "jobs": [job.id]}
        _wait_until_ended(client, workers)
    assert HostClient(root, interpreter=None).shutdown() == {"status": "absent"}
    with inline_host_at(root, executor=None) as successor:
        assert job_row(successor, job.id)["outcome"]["error"]["code"] == "service_stopped"


@pytest.mark.parametrize("idle", [False, True], ids=["ended", "idle"])
def test_a_host_leaves_no_connection_it_accepted_waiting_while_it_ends(idle, tmp_path, monkeypatch):
    """A request that arrives as the Host ends is answered or closed before the Host ends its workers, whichever turn of
    its loop it arrives in. Caught: one accepted in the last turn before the Host closed its address was neither, so a
    client read a stopping Host as silent ([issue:ec46572])."""
    import math
    import socket
    from feedbax.host.daemon import Host
    from tests.support.inline_host import InlineExecutor

    async def received(root: Path, turns: int) -> bytes:
        """What a client that connects ``turns`` of the loop's turns before the Host ends has received when the Host,
        its loop blocked, ends its workers."""
        read = []

        async def ends(host) -> bool:
            client.connect(str(host.address))
            client.sendall(b'{"version":2,"op":"ping"}\n')
            for _ in range(turns):
                await asyncio.sleep(0)
            return idle

        def ending(host, abandoned) -> None:
            with contextlib.suppress(BlockingIOError):
                read.append(client.recv(1 << 16, socket.MSG_DONTWAIT))

        monkeypatch.setattr(Host, "_schedule", ends)
        monkeypatch.setattr(Host, "_end_workers", ending)
        with socket.socket(socket.AF_UNIX) as client:
            await Host(root, idle_exit_seconds=math.inf, executor=InlineExecutor()).run()
        assert read, f"a client that connected {turns} turns before the Host ended still waits"
        return read[0]

    answers = [asyncio.run(received(tmp_path / f"host-{turns}", turns)) for turns in range(6)]
    if idle:
        assert all(json.loads(answer)["value"]["pid"] == os.getpid() for answer in answers if answer)
        assert answers[-1], "an idle Host answers what it accepted before it ended"
    else:
        assert not answers[0], "a connection not yet accepted is closed"


def test_a_host_that_holds_its_root_before_binding_its_address_is_waited_for(tmp_path, monkeypatch):
    """A retirement asked of a Host that holds its root and has not bound its address waits for its answer."""
    import math
    from feedbax import process_state
    from feedbax.host.daemon import Host
    from tests.support.inline_host import InlineExecutor

    monkeypatch.delenv("FEEDBAX_DESKTOP_RELEASE_ROOT", raising=False)
    runtime = os.path.realpath(sys.executable)
    release = str(Path(runtime).parent.parent)
    client = HostClient(tmp_path / "host", interpreter=None)

    def retire() -> str:
        return client.retire_runtime(runtime, release, "defer")["status"]

    reads = []
    read = process_state.read
    monkeypatch.setattr(process_state, "read", lambda *args: reads.append(args) or read(*args))

    async def scenario() -> str:
        host = Host(client.root, idle_exit_seconds=math.inf, executor=InlineExecutor())
        asked = asyncio.create_task(asyncio.to_thread(retire))
        await wait_until_async(lambda: len(reads) >= 3)  # the client reads the Host as starting, and waits
        assert not asked.done()
        serving = asyncio.create_task(host.run())
        try:
            return await asked
        finally:
            serving.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await serving

    assert asyncio.run(scenario()) == "released"
    assert retire() == "absent"


class _FakeHost:
    """A Host at `root` that holds its lock and answers each request line by `reply(op)`: a value, or None to close the
    request unanswered."""

    def __init__(self, root: Path, reply):
        import fcntl
        import socket
        from feedbax.host.io import socket_path

        root.mkdir(mode=0o700, exist_ok=True)
        self.lock = (root / "host.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        self.address = socket_path(root.resolve())
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(self.address))
        self.listener.listen()
        self.reply = reply
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            with connection, connection.makefile("rb") as request:
                if (value := self.reply(json.loads(request.readline())["op"])) is not None:
                    connection.sendall(json.dumps({"value": value}).encode() + b"\n")

    def close_address(self) -> None:
        self.address.unlink()
        self.listener.close()

    def release(self) -> None:
        self.lock.close()


def test_shutdown_waits_on_a_stopping_host_until_it_releases_its_root(tmp_path):
    """A Host that closes the shutdown request unanswered and then reports that it is stopping is waited for by its
    state, with no limit, until it has released its root."""
    stopping = threading.Event()
    asked_stopping = threading.Event()

    def reply(op: str):
        if op == "shutdown":
            stopping.set()
            return None
        if stopping.is_set():
            asked_stopping.set()
        return {"pid": 1, "stopping": stopping.is_set()}

    root = tmp_path / "root"
    host = _FakeHost(root, reply)
    client = HostClient(root, interpreter=Path(sys.executable))
    with ThreadPoolExecutor(1) as pool:
        ending = pool.submit(client.shutdown)
        assert asked_stopping.wait(HANG_SECONDS)
        host.close_address()
        assert not ending.done()
        host.release()
        assert ending.result(timeout=HANG_SECONDS) == {"status": "exited", "jobs": []}
    assert client.shutdown() == {"status": "absent"}


def test_shutdown_refuses_a_host_that_runs_on_after_closing_the_request_unanswered(tmp_path):
    root = tmp_path / "root"
    host = _FakeHost(root, lambda op: None if op == "shutdown" else {"pid": 1})
    try:
        with pytest.raises(Refused) as unanswered:
            HostClient(root, interpreter=Path(sys.executable)).shutdown()
    finally:
        host.close_address()
        host.release()
    assert unanswered.value.refusals[0].code == "host_unanswered"


@pytest.mark.real_process("A Host must exit when its real owner process dies and end its real job workers.")
def test_a_host_exits_with_its_owner_and_ends_its_workers(tmp_path, monkeypatch):
    from feedbax.host.io import OWNER_ENV

    owner = subprocess.Popen([sys.executable, "-c", HELD_UNTIL_STOPPED])
    try:
        monkeypatch.setenv(OWNER_ENV, str(owner.pid))
        with inline_host_at(tmp_path / "host", executor=None) as client:
            _, workers = _started_with_a_live_job(client, tmp_path)
            owner.kill()
            assert wait_until(lambda: _exited(client) and all(_ended(pid) for pid in workers))
    finally:
        owner.kill()
        owner.wait()


@pytest.mark.real_process("An ownerless Host must stay while real workers run its jobs, then exit, and its successor must find them.")
def test_an_ownerless_host_stays_while_it_has_jobs_then_exits_and_its_successor_finds_them(tmp_path, monkeypatch):
    import math

    from feedbax.host.daemon import Host
    from feedbax.host.io import OWNER_ENV

    root = tmp_path / "host"
    client = HostClient(root, interpreter=None)
    queued = run_job("queued", "")

    async def main():
        monkeypatch.delenv(OWNER_ENV)
        host = Host(root, idle_exit_seconds=math.inf)
        monkeypatch.setenv(OWNER_ENV, str(os.getpid()))
        ticks = 0
        tick = host._tick

        def counted(**kwargs):
            nonlocal ticks
            ticks += 1
            tick(**kwargs)

        host._tick = counted
        task = asyncio.create_task(host.run())
        workers = []
        try:
            await wait_until_async(host.address.exists)
            await asyncio.to_thread(client.policy, compute=1)
            held, processes = await asyncio.to_thread(_started_with_a_live_job, client, tmp_path)
            workers.extend(processes)
            await asyncio.to_thread(admit, client, "queued", queued)
            host.use.period = 0
            seen = ticks
            await wait_until_async(lambda: ticks >= seen + 3 or task.done())
            assert not task.done()
            await asyncio.to_thread(client.stop, [held.id], "force")
            await asyncio.wait_for(task, HANG_SECONDS)
            await wait_until_async(lambda: all(_ended(pid) for pid in workers))
            return held
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for pid in workers:
                # A group whose leader is a zombie refuses signals on macOS.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pid, signal.SIGKILL)

    held = asyncio.run(main())
    with inline_host_at(root, executor=None) as successor:
        assert job_row(successor, held.id, "stopped")
        assert job_row(successor, queued.id, "succeeded")


@pytest.mark.real_process("Clients that meet a root held by a Host that does not answer must wait, then start one real Host.")
def test_a_client_waits_out_a_host_that_holds_the_root_unanswered_and_then_starts_one(private_hosts, monkeypatch):
    """As when a client arrives while an idle Host is exiting, or while another client's Host is starting: the root is
    held and nothing answers. The clients wait without a limit, and once it is free, one of them starts the next Host."""
    import fcntl

    from feedbax import process_state
    from feedbax.host import client as client_module

    root = private_hosts / "host"
    root.mkdir(mode=0o700)
    launched = []
    launch = client_module.launch_host

    def recorded(*args, **kwargs):
        launched.append(launch(*args, **kwargs))
        return launched[-1]

    monkeypatch.setattr(client_module, "launch_host", recorded)
    probes = []
    probe = process_state.held
    monkeypatch.setattr(process_state, "held", lambda lock: probes.append(lock) or probe(lock))
    clients = [HostClient(root, interpreter=Path(sys.executable)) for _ in range(3)]
    with ThreadPoolExecutor(len(clients)) as pool:
        with (root / "host.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            answers = [pool.submit(client.ping) for client in clients]
            wait_until(lambda: len(probes) >= 10 * len(clients))
            assert not launched and not any(answer.done() for answer in answers)
        pids = {answer.result(timeout=HANG_SECONDS)["pid"] for answer in answers}
    assert len(launched) == 1 and pids == {launched[0].pid}


@pytest.mark.real_process("Clients started together at a root with no Host must start exactly one real Host process.")
@pytest.mark.parametrize("count", [1, 3, 8])
def test_clients_started_together_at_a_root_with_no_host_start_one(private_hosts, monkeypatch, count):
    from feedbax.host import client as client_module

    root = private_hosts / "host"
    launched = []
    launch = client_module.launch_host

    def recorded(*args, **kwargs):
        launched.append(launch(*args, **kwargs))
        return launched[-1]

    monkeypatch.setattr(client_module, "launch_host", recorded)
    clients = [HostClient(root, interpreter=Path(sys.executable)) for _ in range(count)]
    with ThreadPoolExecutor(count) as pool:
        pids = {answer["pid"] for answer in pool.map(lambda client: client.ping(), clients)}
    assert len(launched) == 1 and pids == {launched[0].pid}


@pytest.mark.real_process("A Host whose root is removed must exit and end its real job workers.")
@pytest.mark.parametrize("removal", ["rename", "delete"])
def test_a_host_whose_root_is_removed_exits_with_its_workers(local_host, tmp_path, removal):
    _, workers = _started_with_a_live_job(local_host, tmp_path)
    if removal == "rename":
        # As pytest removes a temporary directory: rename it aside, then delete it.
        local_host.root.rename(tmp_path / "garbage")
    else:
        shutil.rmtree(local_host.root, ignore_errors=True)
    _wait_until_ended(local_host, workers)
    shutil.rmtree(tmp_path / "garbage", ignore_errors=True)


@pytest.mark.real_process("A Host whose database is removed must exit and end its real job workers.")
@pytest.mark.parametrize("database", ["gone", "replaced"])
def test_a_host_whose_database_is_removed_exits_with_its_workers(local_host, tmp_path, database):
    """The Host makes a running job's missing delivery folder again, so a deletion of the root can find a folder it had
    emptied filled, and leave the root without its database. Caught: the Host and its workers ran on there
    ([issue:19c7ae7])."""
    job, workers = _started_with_a_live_job(local_host, tmp_path)
    root = local_host.root
    if database == "gone":
        delivery = root / "deliveries" / job.id
        delivery.rename(tmp_path / "delivery")
        assert wait_until(delivery.exists)
        (root / "host.sqlite").unlink()
    else:
        shutil.copyfile(root / "host.sqlite", root / "copy")
        (root / "copy").rename(root / "host.sqlite")
    _wait_until_ended(local_host, workers)
    assert root.exists()


@pytest.mark.real_process("A Host must keep its running job's real worker until its root, not its workers' folders, is gone.")
def test_a_host_whose_worker_folders_go_before_its_root_lasts_until_the_root_does(local_host, tmp_path):
    """A deletion of the root reaches the folder of a worker that has exited before it reaches the root. Caught: the Host
    ended on the missing folder while its root was still there, so it left the worker of its running job
    ([issue:19c7ae7])."""
    job, (busy, *idle) = _started_with_a_live_job(local_host, tmp_path)
    shutil.rmtree(local_host.root / "workers")
    for pid in idle:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(pid), signal.SIGKILL)
    assert wait_until(lambda: all(_ended(pid) for pid in idle))
    # A job admitted now starts in a later tick than the one that removes the exited workers' folders.
    later = run_job("later", "")
    admit(local_host, "later", later)
    try:
        assert wait_until(lambda: job_row(local_host, later.id, "succeeded"))
        assert job_row(local_host, job.id, "running")
        local_host.root.rename(tmp_path / "garbage")
        _wait_until_ended(local_host, [busy])
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(busy, signal.SIGKILL)


def _run_host(tmp_path, probe, *, accepted=None):
    """Runs a Host in this process and hands `probe` the Host and its task; `accepted` wraps each new connection."""
    from feedbax.host.daemon import Host

    async def main():
        host = Host(tmp_path / "inproc")
        task = None
        if accepted is not None:
            serve = host.serve
            host.serve = lambda reader, writer: accepted(task, serve, reader, writer)
        task = asyncio.create_task(host.run())
        await wait_until_async(host.address.exists)
        try:
            return await probe(host, task)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return asyncio.run(main())


@pytest.mark.parametrize("keyed", [False, True])
def test_a_read_that_cannot_open_the_database_fails_alone(tmp_path, monkeypatch, keyed):
    """Caught: one failed open, as when files run out for a moment, broke every later read of the Host
    ([issue:19c7ae7])."""
    from feedbax.host.store import Store

    async def probe(host, _task):
        with monkeypatch.context() as patched:
            patched.setattr(Store, "reader", Mock(side_effect=sqlite3.OperationalError("unable to open database file")))
            with pytest.raises(sqlite3.OperationalError):
                await host._read(Store.stream_id, keyed=keyed)
        assert await host._read(Store.stream_id, keyed=keyed) == host.store.instance

    _run_host(tmp_path, probe)


def _held(monkeypatch, operation: str, holds) -> tuple["threading.Event", "threading.Event"]:
    """Make the Store's `operation` wait, once `holds` accepts its arguments, until the returned release is set.

    The first returned event is set once a held call has begun.
    """
    import threading

    from feedbax.host.store import Store

    entered, release = threading.Event(), threading.Event()
    original = getattr(Store, operation)

    def held(self, *args, **kwargs):
        if holds(*args, **kwargs):
            entered.set()
            assert release.wait(HANG_SECONDS)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Store, operation, held)
    return entered, release


def _request(host, op: str, **params):
    """One request to `host`, as a client sends it, and its reply."""
    import socket

    from feedbax.host.io import encode
    from feedbax.host.protocol import VERSION

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(HANG_SECONDS)
        sock.connect(str(host.address))
        sock.sendall(encode({"version": VERSION, "op": op, **params}))
        with sock.makefile("rb") as reply:
            return json.loads(reply.readline())


def test_a_slow_store_read_delays_no_other_request(tmp_path, monkeypatch):
    """Caught: every request waiting behind one window's slow plan read, which timed out Studio's Host checks."""
    entered, release = _held(monkeypatch, "jobs_snapshot", lambda **filters: filters.get("project") == "slow")

    async def probe(host, task):
        client = HostClient(host.root, interpreter=None)
        client.prohibit_start()
        await asyncio.to_thread(client.record_put, "key", {"value": 1})
        slow = asyncio.create_task(asyncio.to_thread(client.jobs_snapshot, project="slow"))
        try:
            await asyncio.to_thread(entered.wait, HANG_SECONDS)
            answered = await asyncio.to_thread(lambda: (
                client.ping()["pid"],
                client.events(stream_start(client), wait=0)["events"],
                client.record_get("key"),
                client.jobs_snapshot(project="other")["jobs"],
            ))
            waiting = not slow.done()
        finally:
            release.set()
        return answered, waiting, (await slow)["jobs"]

    assert _run_host(tmp_path, probe) == ((os.getpid(), [], {"value": 1}, []), True, [])


def test_a_read_by_id_waits_behind_no_read_of_a_whole_project(tmp_path, monkeypatch):
    """Caught: a read of three jobs by id waited 105 s for a thread behind four slow reads, and `feedbax status` with
    it."""
    from feedbax.host.daemon import READERS
    from feedbax.host.store import Store

    _, release = _held(monkeypatch, "jobs_snapshot", lambda **filters: filters.get("project") == "slow")
    reading, snapshot = [], Store.jobs_snapshot

    def counted(self, **filters):
        if filters.get("project") == "slow":
            reading.append(None)
        return snapshot(self, **filters)

    monkeypatch.setattr(Store, "jobs_snapshot", counted)

    async def probe(host, task):
        client = HostClient(host.root, interpreter=None)
        client.prohibit_start()
        cursor = await asyncio.to_thread(stream_start, client)
        slow = [asyncio.create_task(asyncio.to_thread(client.jobs_snapshot, project="slow")) for _ in range(READERS + 1)]
        try:
            await wait_until_async(lambda: len(reading) == READERS)
            answered = await asyncio.to_thread(lambda: (
                client.jobs(job_id="absent"), client.jobs_snapshot(job_ids=["absent"])["jobs"],
                client.touched_requests(project="other", after=cursor)["requests"],
                client.events(cursor, wait=0)["events"], client.record_get("absent"),
            ))
            waiting = not any(read.done() for read in slow)
        finally:
            release.set()
        await asyncio.gather(*slow)
        return answered, waiting

    assert _run_host(tmp_path, probe) == (([], [], [], [], None), True)


def test_an_idle_host_closes_its_address_then_answers_the_requests_it_accepted(tmp_path, monkeypatch):
    """Caught: an idle Host aborting a read it had accepted, so its client reported the Host unanswered."""
    from feedbax.host.io import OWNER_ENV

    monkeypatch.delenv(OWNER_ENV, raising=False)
    entered, release = _held(monkeypatch, "jobs_snapshot", lambda **filters: filters.get("project") == "slow")

    async def probe(host, task):
        client = HostClient(host.root, interpreter=None)
        client.prohibit_start()
        slow = asyncio.create_task(asyncio.to_thread(
            client.jobs_snapshot, project="slow", background=True, start_host=False,
        ))
        try:
            await asyncio.to_thread(entered.wait, HANG_SECONDS)
            host.use.period = 0
            await wait_until_async(lambda: not host.address.exists())
            with pytest.raises(Refused) as arriving:
                await asyncio.to_thread(client.ping, start_host=False)
            ending = not task.done()
        finally:
            release.set()
        answered = await slow
        await asyncio.wait_for(task, HANG_SECONDS)
        return arriving.value.refusals[0].code, ending, answered["jobs"]

    assert _run_host(tmp_path, probe) == ("host_disconnected", True, [])


@pytest.mark.parametrize("op", ["read", "write"])
def test_a_request_an_exiting_host_never_accepted_is_asked_again_only_if_a_read(tmp_path, op):
    """Caught: a read sent as an idle Host closed its address reported the Host unanswered, when the Host that
    follows would answer it. A write is never sent twice."""
    import select
    import socket

    from feedbax.host.io import encode

    client = HostClient(tmp_path / "host", interpreter=None)
    exiting = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    exiting.bind(str(client.address))
    exiting.listen()
    following = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    following_address = client.address.with_suffix(".following")
    following.bind(str(following_address))
    following.listen()
    following.settimeout(HANG_SECONDS)
    received = []

    def exit_before_accepting() -> None:
        assert select.select([exiting], [], [], HANG_SECONDS)[0], "the client never connected"
        following_address.rename(client.address)
        exiting.close()

    def follow(requests: int) -> None:
        for _ in range(requests):
            connection, _ = following.accept()
            with connection, connection.makefile("rb") as lines:
                received.append(json.loads(lines.readline())["op"])
                connection.sendall(encode({"value": {"answered_by": "following"}}))

    threads = [
        threading.Thread(target=exit_before_accepting),
        threading.Thread(target=follow, args=(2 if op == "read" else 0,)),
    ]
    for thread in threads:
        thread.start()
    try:
        if op == "read":
            assert client.record_get("key") == {"answered_by": "following"}
            assert received == ["ping", "record_get"]
        else:
            with pytest.raises(Refused) as unanswered:
                client.record_put("key", {"value": 1})
            assert unanswered.value.refusals[0].code == "host_unanswered"
            assert received == []
    finally:
        for thread in threads:
            thread.join(HANG_SECONDS)
        following.close()
        client.address.unlink(missing_ok=True)


def test_a_request_a_stopping_host_refused_is_sent_once_more_to_the_host_after_it(tmp_path):
    """Caught: a write refused because the Host was stopping, which committed nothing, failing when the Host that
    follows would take it."""
    import socket

    from feedbax.contracts.refusal import RuntimeStopping
    from feedbax.host.errors import refused_reply
    from feedbax.host.io import encode

    client = HostClient(tmp_path / "host", interpreter=None)
    stopping = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stopping.bind(str(client.address))
    stopping.listen()
    following = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    following_address = client.address.with_suffix(".following")
    following.bind(str(following_address))
    following.listen()
    received: list[tuple[str, str]] = []

    def serve(server: socket.socket, name: str, replies) -> None:
        server.settimeout(HANG_SECONDS)
        for reply in replies:
            connection, _ = server.accept()
            with connection, connection.makefile("rb") as lines:
                received.append((name, json.loads(lines.readline())["op"]))
                connection.sendall(encode(reply))

    def stop() -> None:
        serve(stopping, "stopping", [
            refused_reply(Refused(RuntimeStopping())), {"value": {"pid": 1, "stopping": True}},
        ])
        following_address.rename(client.address)
        stopping.close()

    threads = [
        threading.Thread(target=stop, daemon=True),
        threading.Thread(
            target=serve, args=(following, "following", [{"value": {"pid": 2}}, {"value": None}]), daemon=True,
        ),
    ]
    for thread in threads:
        thread.start()
    try:
        client.record_put("key", {"value": 1})
        assert received == [
            ("stopping", "record_put"), ("stopping", "ping"), ("following", "ping"), ("following", "record_put"),
        ]
    finally:
        stopping.close()
        following.close()
        for thread in threads:
            thread.join(HANG_SECONDS)
        client.address.unlink(missing_ok=True)


def test_a_slow_admission_delays_only_the_writes_after_it(tmp_path, monkeypatch):
    """Caught: a slow admission holding every client, and `ping` unable to say what the Host is doing."""
    entered, release = _held(monkeypatch, "admit", lambda **message: message["token"] == "slow")

    async def probe(host, task):
        client = HostClient(host.root, interpreter=None)
        client.prohibit_start()
        slow = asyncio.create_task(asyncio.to_thread(_request, host, "admit", token="slow", items=[], record={}))
        try:
            await asyncio.to_thread(entered.wait, HANG_SECONDS)
            ping = await asyncio.to_thread(client.ping)
            read = await asyncio.to_thread(lambda: (client.events(stream_start(client), wait=0)["events"], client.record_get("after")))
            after = asyncio.create_task(asyncio.to_thread(client.record_put, "after", {}))
            await wait_until_async(lambda: len(host.requests) == 2)
            queued = not after.done()
        finally:
            release.set()
        admitted = await slow
        await after
        return ping["writing"]["op"], read, queued, "error" not in admitted, await asyncio.to_thread(
            client.record_get, "after",
        )

    assert _run_host(tmp_path, probe) == ("admit", ([], None), True, True, {})


def test_a_malformed_call_is_a_defect_with_a_ref_and_its_cause_in_the_log(tmp_path, caplog):
    """Caught: a call the protocol does not allow answered as a refusal carrying the exception's own text."""

    async def probe(host, task):
        return await asyncio.to_thread(_request, host, "events", after=None, projects=[], limit=0, wait=0)

    (ref,) = _run_host(tmp_path, probe)["error"].values()
    (logged,) = [record for record in caplog.records if ref in record.getMessage()]
    assert "Invalid event limit" in str(logged.exc_info[1])


def test_a_read_that_writes_fails(tmp_path, monkeypatch):
    from feedbax.host.store import Store

    def submissions(self, **filters):
        self.db.execute("INSERT INTO records VALUES ('written', '{}')")
        return []

    monkeypatch.setattr(Store, "submissions", submissions)

    async def probe(host, task):
        failed = await asyncio.to_thread(_request, host, "submissions", id=None, token=None)
        return set(failed["error"]), await asyncio.to_thread(_request, host, "record_get", key="written")

    assert _run_host(tmp_path, probe) == ({"defect"}, {"value": None})


def test_shutdown_ends_a_connection_accepted_before_its_handler_ran(tmp_path):
    from feedbax.host.protocol import VERSION

    # Shutdown begins between the accept and the first step of the connection's handler.
    def accepted(task, serve, reader, writer):
        task.cancel()
        return serve(reader, writer)

    async def probe(host, task):
        reader, writer = await asyncio.open_unix_connection(str(host.address))
        writer.write(json.dumps(dict(version=VERSION, op="events", after=0, projects=[], limit=1, wait=3)).encode() + b"\n")
        await writer.drain()
        await asyncio.wait({task}, timeout=HANG_SECONDS)
        # A reply would mean the handler served the poll to its end before shutdown finished.
        try:
            answered = await reader.read()
        except ConnectionResetError:
            answered = b""
        writer.close()
        return task.done() and answered == b""

    assert _run_host(tmp_path, probe, accepted=accepted)


def test_shutdown_does_not_wait_for_a_client_that_stopped_reading(tmp_path, monkeypatch):
    import socket

    from feedbax.host import daemon
    from feedbax.host.io import encode
    from feedbax.host.protocol import VERSION

    # The handler's reply limit outlasts the test's wait, so only shutdown itself can end the handler in time.
    monkeypatch.setattr(daemon, "HANG_SECONDS", 10 * HANG_SECONDS)

    async def probe(host, task):
        host.writer.submit(host.store.record_put, "large", {"value": "x" * 4_000_000}).result()
        loop = asyncio.get_running_loop()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.setblocking(False)
            await loop.sock_connect(sock, str(host.address))
            await loop.sock_sendall(sock, encode({"version": VERSION, "op": "record_get", "key": "large"}))
            assert await loop.sock_recv(sock, 1) == b"{"
            task.cancel()
            await asyncio.wait({task}, timeout=HANG_SECONDS)
            return task.done()

    assert _run_host(tmp_path, probe)


def test_shutdown_does_not_wait_for_a_reply_its_handler_already_handed_off(tmp_path, monkeypatch):
    import socket

    from feedbax.host import daemon
    from feedbax.host.io import encode
    from feedbax.host.protocol import VERSION

    monkeypatch.setattr(daemon, "HANG_SECONDS", 0.2)
    returned = asyncio.Event()

    async def accepted(task, serve, reader, writer):
        try:
            await serve(reader, writer)
        finally:
            returned.set()

    async def probe(host, task):
        host.writer.submit(host.store.record_put, "large", {"value": "x" * 4_000_000}).result()
        loop = asyncio.get_running_loop()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.setblocking(False)
            await loop.sock_connect(sock, str(host.address))
            await loop.sock_sendall(sock, encode({"version": VERSION, "op": "record_get", "key": "large"}))
            assert await loop.sock_recv(sock, 1) == b"{"
            # Once the handler has given up its reply its own work is over; the client still holds its socket open.
            await asyncio.wait_for(returned.wait(), HANG_SECONDS)
            task.cancel()
            await asyncio.wait({task}, timeout=HANG_SECONDS)
            return task.done()

    assert _run_host(tmp_path, probe, accepted=accepted)


# Catches: a Host whose worker is exiting failing to end, so that it keeps its root's lock and a Host started next at
# that root finds the root held. macOS refuses to signal a process group whose leader is exiting, before the leader
# can be reaped.
def test_ending_a_worker_that_is_exiting_sends_no_signal(monkeypatch, tmp_path):
    from feedbax.host import executor as executor_module

    executor = executor_module.ProcessExecutor(tmp_path)
    process = subprocess.Popen(["sleep", "30"], start_new_session=True)
    executor.processes[process.pid] = process
    monkeypatch.setattr(executor_module, "verify", lambda worker, token: ("verified", None))
    os.killpg(process.pid, signal.SIGKILL)
    assert wait_until(lambda: executor.signal(process.pid, "token", escalate=True) == (False, None))
    process.wait()
