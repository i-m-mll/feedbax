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

import psutil
import pytest

from feedbax.contracts.jobs import StudioActivityJob
from feedbax.host import AdmissionItem, Edge, HostClient, HostError, Job, Launch
from tests.support import minimal_worker
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.hang import HANG_SECONDS
from tests.support.host import (
    HELD_UNTIL_STOPPED, admit, held_until_released, job_row, restart, run_job, stream_start, until_exists, wait_until,
    wait_until_async,
)
from tests.support.inline_host import inline_host_at, serving_at
from tests.support.host import no_guards
from tests.support.saved_project import save_project


def _exited(client: HostClient) -> bool:
    return not serving_at(client.root).running()


def _ended(pid: int) -> bool:
    # A worker of a Host in this process is a child of this process, and stays a zombie of it once ended.
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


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
    alias = run_job("alias", source, request=main.request)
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
    assert failed["outcome"]["error"]["code"] == "worker_event_protocol"


@pytest.mark.parametrize("stop_first", [False, True])
def test_completion_edges_are_bound_to_one_attempt(local_host, tmp_path, stop_first):
    """Exercise real daemon scheduling with controlled worker events."""
    deliveries = tmp_path / "deliveries"
    launch = minimal_worker.launch(tmp_path)
    prefix = Job("prefix", "project", "prefix-request", launch)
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
        continued = Job("continued", prefix.project, prefix.request, launch, continues=prefix.id)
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


def test_warm_entrypoint_reports_checkpoint_stop_and_typed_error(local_host, tmp_path):
    local_host.warm(minimal_worker.launch(tmp_path))
    first = Job("first", "project", "request", minimal_worker.launch(tmp_path))
    admit(local_host, "stop", first)
    wait_until(lambda: job_row(local_host, first.id, "running"))
    assert local_host.stop([first.id], "checkpoint")[0]["state"] == "stopping"
    stopped = wait_until(lambda: job_row(local_host, first.id, "stopped"))
    assert stopped["checkpoint"] == minimal_worker.CHECKPOINT
    continued = Job("continued", "project", "request", minimal_worker.launch(tmp_path, fail=True), continues=first.id)
    independent = Job("independent", "project", "request", minimal_worker.launch(tmp_path))
    admit(local_host, "rerun", independent)
    wait_until(lambda: job_row(local_host, independent.id, "running"))
    with pytest.raises(HostError) as refusal:
        admit(local_host, "resume", continued)
    assert refusal.value.code == "invalid_resume"
    local_host.stop([independent.id], "checkpoint")
    wait_until(lambda: job_row(local_host, independent.id, "stopped"))
    admit(local_host, "resume", continued)
    failed = wait_until(lambda: job_row(local_host, continued.id, "failed"))
    assert failed["continues"] == first.id
    assert failed["outcome"]["error"]["code"] == "update_failed"


def test_studio_resume_retires_only_the_continued_attempt(local_host, monkeypatch):
    from feedbax.jobs import JobService

    class Resumed:
        """The launch of this worker's continuation, which reads none of a Train's inputs."""

        def model_copy(self, update):
            return self

        def model_dump(self, **_):
            return {}

    monkeypatch.setattr(JobService, "_resumed_train", staticmethod(lambda row, job_id: Resumed()))

    worker = "import os\n" + until_exists('os.environ["FEEDBAX_HOST_STOP_FILE"]') + """
import json
from pathlib import Path

with Path(os.environ["FEEDBAX_HOST_EVENT_LOG"]).open("a") as log:
    log.write(json.dumps({"kind": "result", "data": {
        "outcome": "stopped", "checkpoint": {"step": 4},
    }}) + "\\n")
"""
    job = replace(
        run_job("first", worker, request="train:example"),
        data={"run_key": "run", "stage_id": "train", "scenario_id": "base",
              "label": "Train", "coordinates": {}},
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
    successor = service.resume(job.id, "resume", guards=no_guards)
    assert successor.continues == job.id
    assert service.resume(job.id, "resume", guards=no_guards).job_id == successor.job_id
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
    with pytest.raises(HostError) as refusal:
        service.resume(job.id, "retired", guards=no_guards)
    assert refusal.value.code == "invalid_resume"

    newest = service.resume(successor.job_id, "current", guards=no_guards)
    assert newest.continues == successor.job_id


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


def test_host_that_dies_committing_a_terminal_commits_it_on_the_next_host(local_host, tmp_path, monkeypatch):
    from feedbax.host.store import Store

    job = Job("attempt", "project", "request", minimal_worker.launch(tmp_path))
    finished = Store.finished
    died = []

    def die_once(self, row, outcome):
        if row["id"] == job.id and not died:
            died.append(row["id"])
            # The Host ends here, before the terminal is committed, as a Host process killed here would.
            raise asyncio.CancelledError
        return finished(self, row, outcome)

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


def test_admission_of_cyclic_dependencies_leaves_no_partial_jobs(local_host):
    a = run_job("a", "", edges=(Edge("b"),))
    b = run_job("b", "", edges=(Edge("a"),))
    with pytest.raises(HostError, match="cyclic dependency"):
        admit(local_host, "cycle", a, b)
    assert local_host.jobs() == []
    assert local_host.submissions(token="cycle") == []
    assert local_host.events(stream_start(local_host))["events"] == []


def test_an_operation_that_cannot_read_its_store_answers_with_the_file_error(local_host, tmp_path, caplog):
    """Caught: the Host closing the connection unanswered and unlogged when an operation met a file error, which a
    client reported as "host socket closed before a complete message" and as a Studio that is not running."""
    blocking = tmp_path / "blocking"
    blocking.write_text("")
    with pytest.raises(HostError) as raised:
        local_host.checkpoint_producer(project="p", manifest_root=str(blocking / "results"), request="train:t")
    assert raised.value.code == "io_failed"
    assert str(blocking) in str(raised.value)
    assert any(record.exc_info and record.name == "feedbax.host" for record in caplog.records)
    assert local_host.ping()["pid"] == os.getpid()


def test_admit_rechecks_success_after_service_snapshot(local_host):
    first = run_job("first", "", request="request")
    followup = run_job("followup", "", request=first.request)
    initial_cursor = local_host.jobs_snapshot()["cursor"]
    admit(local_host, "first", first)
    wait_until(lambda: job_row(local_host, first.id, "succeeded"))
    unrelated = run_job("unrelated", "")
    items = [
        AdmissionItem("unrelated", unrelated),
        AdmissionItem("followup", followup, checked_through=initial_cursor),
    ]
    with pytest.raises(HostError) as changed:
        local_host.admit("followup", items, record={})
    assert changed.value.code == "admission_changed"
    assert job_row(local_host, "unrelated") is None
    assert local_host.submissions(token="followup") == []
    # Explicit rerun is independent of the service's previously observed success.
    admit(local_host, "followup", followup)
    wait_until(lambda: job_row(local_host, followup.id, "succeeded"))


@pytest.fixture
def completion_worker(tmp_path):
    (tmp_path / "completion_fixture.py").write_text("""
from hashlib import sha256
import json
import os
from pathlib import Path
import time

def main(args):
    mode, = args
    payload = json.loads(Path(os.environ["FEEDBAX_HOST_INPUT"]).read_text())
    stop = Path(os.environ["FEEDBAX_HOST_STOP_FILE"])
    root = Path(payload["manifest_root"])
    job_id = os.environ["FEEDBAX_HOST_JOB_ID"]
    with Path(os.environ["FEEDBAX_HOST_EVENT_LOG"]).open("a", buffering=1) as events:
        def emit(kind, data):
            print(json.dumps({"kind": kind, "data": data}), file=events)
        def member(label, value):
            relative = f"{job_id}-{label}.json"
            raw = json.dumps(value).encode()
            (root / relative).write_bytes(raw)
            return {"path": relative, "sha256": sha256(raw).hexdigest(), "size_bytes": len(raw)}
        input_member = member("binding", payload)
        digest = input_member["sha256"]
        emit("binding", {"binding_sha256": digest, "resume": payload.get("resume")})
        if mode == "failed":
            emit("result", {"outcome": "failed"})
            return 1
        checkpoint = {"completed_updates": 1, "attempt": job_id}
        emit("publication", {"key": "checkpoint:1", "checkpoint": checkpoint})
""" + until_exists('root / f"release-{job_id}"', "stop", indent="        ") + """        if stop.exists():
            emit("result", {"outcome": "stopped", "checkpoint": checkpoint})
            return 0
        if mode == "missing":
            emit("result", {"outcome": "succeeded"})
            return 0
        checkpoint = {"completed_updates": 2, "attempt": job_id}
        receipt_file = member("receipt", checkpoint)
        checkpoint_file = member("checkpoint", checkpoint)
        receipt = {"manifest_id": job_id, "manifest_sha256": receipt_file["sha256"]}
        completion = {
            "producer_job_id": job_id,
            "request_id": payload["request_id"] if mode != "wrong_request" else "different",
            "binding_sha256": digest,
            "receipt": receipt, "checkpoint": checkpoint,
            "files": [input_member, receipt_file, checkpoint_file],
        }
        emit("result", {
            "outcome": "succeeded", "receipt": receipt, "checkpoint": checkpoint,
            "completion": completion,
        })
        return 0
""")

    def producer(job_id, *, request="same-request", continues=None, resume=None, mode="complete"):
        launch = Launch(
            (sys.executable, mode),
            cwd=str(tmp_path),
            warm_entrypoint="completion_fixture:main",
            payload={
                "manifest_root": str(tmp_path),
                "project_id": "project",
                "request_id": request,
                "resume": resume,
            },
        )
        return Job(job_id, "project", request, launch, continues=continues)

    return producer


def _completion_consumer(tmp_path, anchor, *, gated=True):
    output = tmp_path / "consumed.jsonl"
    source = f"""
import os
from pathlib import Path
bindings = Path(os.environ["FEEDBAX_HOST_COMPLETION_BINDINGS"]).read_text().strip()
with open({str(output)!r}, "a") as stream:
    print(bindings, file=stream)
"""
    edges = (Edge(anchor, authenticated_completion=True),)
    if gated:
        edges = (*edges, Edge("gate"))
    return run_job("consumer", source, edges=edges, slot="light")


def _completion_gate(tmp_path, *, project="project"):
    release = tmp_path / "open-gate"
    return run_job("gate", held_until_released(release), project=project)


def _bound_edge(host, job_id="consumer"):
    row = job_row(host, job_id)
    return next(edge["binding"] for edge in row["edges"] if edge.get("authenticated_completion"))


def _rejections(host) -> list[tuple[str, str, str, str]]:
    """The completion candidates the Host rejected, as (job, anchor, candidate, stage), in the order recorded."""
    with contextlib.closing(sqlite3.connect(host.root / "host.sqlite")) as db:
        return db.execute("SELECT job, anchor, candidate, stage FROM completion_rejections ORDER BY rowid").fetchall()


def test_authenticated_completion_pins_the_explicit_attempt_across_restart(
    local_host,
    tmp_path,
    completion_worker,
):
    original = completion_worker("original")
    consumer = _completion_consumer(tmp_path, original.id)
    gate = _completion_gate(tmp_path)
    submission = admit(local_host, "authenticated-phases", consumer, original, gate)
    with pytest.raises(HostError, match="has no such dependency"):
        local_host.mark_satisfied(consumer.id, Edge(original.id))
    wait_until(lambda: job_row(local_host, original.id)["checkpoint"])
    assert job_row(local_host, consumer.id)["state"] == "queued"

    local_host.stop([original.id], "checkpoint")
    stopped = wait_until(lambda: job_row(local_host, original.id, "stopped"))
    restart(local_host)
    assert job_row(local_host, consumer.id)["state"] == "queued"
    assert _bound_edge(local_host) is None

    rerun = completion_worker("unrelated-rerun")
    admit(local_host, "unrelated", rerun)
    (tmp_path / "release-unrelated-rerun").touch()
    wait_until(lambda: job_row(local_host, rerun.id, "succeeded"))
    assert _bound_edge(local_host) is None

    continued = completion_worker("explicit", continues=original.id, resume=stopped["checkpoint"])
    admit(local_host, "explicit", continued)
    (tmp_path / "release-explicit").touch()
    pinned = wait_until(lambda: _bound_edge(local_host))
    assert pinned["dependency_job_id"] == original.id
    assert pinned["completion"]["producer_job_id"] == continued.id
    assert pinned["completion"]["checkpoint"]["completed_updates"] == 2
    restart(local_host)
    assert _bound_edge(local_host) == pinned
    assert admit(local_host, "authenticated-phases", consumer, original, gate) == submission
    (tmp_path / "open-gate").touch()
    assert wait_until(lambda: job_row(local_host, consumer.id, "succeeded"))["delivery"] == 1
    assert json.loads((tmp_path / "consumed.jsonl").read_text()) == {"bindings": [pinned]}
    events = [event for event in local_host.events(stream_start(local_host))["events"] if event["job_id"] == consumer.id]
    assert [event["data"] for event in events if event["kind"] == "dependency_bound"] == [pinned]


def test_authenticated_completion_rejects_tamper_after_pinning(
    local_host,
    tmp_path,
    completion_worker,
):
    producer = completion_worker("producer")
    consumer = _completion_consumer(tmp_path, producer.id)
    admit(local_host, "tamper", producer, consumer, _completion_gate(tmp_path))
    (tmp_path / "release-producer").touch()
    pinned = wait_until(lambda: _bound_edge(local_host))
    (tmp_path / "producer-checkpoint.json").write_text('{"changed":true}')
    (tmp_path / "open-gate").touch()
    blocked = wait_until(lambda: job_row(local_host, consumer.id, "blocked"))
    assert blocked["outcome"]["error"]["code"] == "dependency_corrupt"
    assert blocked["delivery"] == 0
    assert _bound_edge(local_host) == pinned
    assert not (tmp_path / "consumed.jsonl").exists()


@pytest.mark.parametrize(
    ("first_result", "success_source"),
    [
        ("stopped", "original"),
        ("failed", "original"),
        ("missing-product", "original"),
        ("wrong-input", "original"),
        ("corrupt-success", "original"),
        ("stopped", "first"),
    ],
)
def test_authenticated_completion_resolves_exact_resume_branches(
    local_host, tmp_path, completion_worker, first_result, success_source
):
    original = completion_worker("original")
    consumer = _completion_consumer(tmp_path, original.id)
    gate = _completion_gate(tmp_path)
    submission = admit(local_host, "resume-branches", original, consumer, gate)

    def stop(job):
        wait_until(lambda: job_row(local_host, job.id)["checkpoint"])
        local_host.stop([job.id], "checkpoint")
        return wait_until(lambda: job_row(local_host, job.id, "stopped"))

    original_checkpoint = stop(original)["checkpoint"]
    first_input = original_checkpoint
    if first_result == "wrong-input":
        first_input = original_checkpoint | {"completed_updates": True}
    first = completion_worker(
        "first",
        continues=original.id,
        resume=first_input,
        mode={
            "failed": "failed",
            "missing-product": "missing",
            "corrupt-success": "wrong_request",
        }.get(first_result, "complete"),
    )
    admit(local_host, "first-resume", first)
    if first_result == "stopped":
        first_row = stop(first)
    else:
        (tmp_path / "release-first").touch()
        first_state = "failed" if first_result == "failed" else "succeeded"
        first_row = wait_until(lambda: job_row(local_host, first.id, first_state))
    restart(local_host)
    assert job_row(local_host, consumer.id)["state"] == "queued"
    assert _bound_edge(local_host) is None
    rejection_stage = {"wrong-input": "continuation", "corrupt-success": "completion"}.get(
        first_result
    )

    def check_rejections(dependents):
        assert _rejections(local_host) == (
            [(dependent.id, original.id, first.id, rejection_stage) for dependent in dependents]
            if rejection_stage is not None else []
        )

    check_rejections((consumer,))

    source_checkpoint = (
        original_checkpoint if success_source == original.id else first_row["checkpoint"]
    )
    selected = completion_worker("selected", continues=success_source, resume=source_checkpoint)
    admit(local_host, "successful-resume", selected)
    (tmp_path / "release-selected").touch()
    settled = wait_until(lambda: job_row(local_host, selected.id, "succeeded"))
    pinned = wait_until(lambda: _bound_edge(local_host))
    assert pinned == {
        "dependency_job_id": original.id,
        "completion": settled["outcome"]["completion"],
    }

    # A descendant on a different branch can succeed after the first pin.
    later_source = (
        first.id if first_result == "stopped" and success_source == original.id else original.id
    )
    later_checkpoint = first_row["checkpoint"] if later_source == first.id else original_checkpoint
    later = completion_worker("later", continues=later_source, resume=later_checkpoint)
    admit(local_host, "later-resume", later)
    (tmp_path / "release-later").touch()
    newer = wait_until(lambda: job_row(local_host, later.id, "succeeded"))
    assert newer["outcome"]["receipt"] != pinned["completion"]["receipt"]
    fresh = replace(consumer, id="fresh-consumer", request="fresh-consumer")
    fresh_submission = admit(local_host, "fresh-consumer", fresh)
    assert wait_until(lambda: _bound_edge(local_host, fresh.id)) == pinned
    restart(local_host)
    assert _bound_edge(local_host) == _bound_edge(local_host, fresh.id) == pinned
    assert admit(local_host, "resume-branches", original, consumer, gate) == submission
    assert admit(local_host, "fresh-consumer", fresh) == fresh_submission

    (tmp_path / "open-gate").touch()
    for dependent in (consumer, fresh):
        assert wait_until(lambda: job_row(local_host, dependent.id, "succeeded"))["delivery"] == 1
    restart(local_host)
    deliveries = (tmp_path / "consumed.jsonl").read_text().splitlines()
    assert [json.loads(row) for row in deliveries] == [{"bindings": [pinned]}] * 2
    check_rejections((consumer, fresh))
    assert [
        (event["job_id"], event["data"])
        for event in local_host.events(stream_start(local_host))["events"]
        if event["kind"] == "dependency_bound"
    ] == [(consumer.id, pinned), (fresh.id, pinned)]


def test_authenticated_completion_keeps_a_corrupt_pin_when_a_sibling_succeeds(
    local_host, tmp_path, completion_worker
):
    original = completion_worker("original")
    consumer = _completion_consumer(tmp_path, original.id)
    admit(local_host, "corrupt-pin", original, consumer, _completion_gate(tmp_path))
    wait_until(lambda: job_row(local_host, original.id)["checkpoint"])
    local_host.stop([original.id], "checkpoint")
    checkpoint = wait_until(lambda: job_row(local_host, original.id, "stopped"))["checkpoint"]

    first = completion_worker("first", continues=original.id, resume=checkpoint)
    admit(local_host, "first-resume", first)
    (tmp_path / "release-first").touch()
    pinned = wait_until(lambda: _bound_edge(local_host))
    (tmp_path / "first-checkpoint.json").write_text('{"changed":true}')

    later = completion_worker("later", continues=original.id, resume=checkpoint)
    admit(local_host, "later-resume", later)
    (tmp_path / "release-later").touch()
    succeeded = wait_until(lambda: job_row(local_host, later.id, "succeeded"))
    fresh = replace(consumer, id="fresh-consumer", request="fresh-consumer")
    admit(local_host, "fresh-consumer", fresh)
    healthy = wait_until(lambda: _bound_edge(local_host, fresh.id))
    assert healthy["completion"] == succeeded["outcome"]["completion"]

    restart(local_host)
    assert _bound_edge(local_host) == pinned
    assert _bound_edge(local_host, fresh.id) == healthy
    (tmp_path / "open-gate").touch()
    blocked = wait_until(lambda: job_row(local_host, consumer.id, "blocked"))
    assert blocked["outcome"]["error"]["code"] == "dependency_corrupt"
    assert blocked["delivery"] == 0
    assert wait_until(lambda: job_row(local_host, fresh.id, "succeeded"))["delivery"] == 1
    assert json.loads((tmp_path / "consumed.jsonl").read_text()) == {"bindings": [healthy]}


@pytest.mark.parametrize(
    ("mode", "code"),
    [
        ("failed", "input_unavailable"),
        ("missing", "input_unavailable"),
        ("wrong_request", "dependency_corrupt"),
    ],
)
def test_authenticated_completion_reports_definitive_dependency_errors(
    local_host,
    tmp_path,
    completion_worker,
    mode,
    code,
):
    producer = completion_worker("producer", mode=mode)
    consumer = _completion_consumer(tmp_path, producer.id, gated=False)
    admit(local_host, "definitive", producer, consumer)
    (tmp_path / "release-producer").touch()
    blocked = wait_until(lambda: job_row(local_host, consumer.id, "blocked"))
    assert blocked["outcome"]["error"]["code"] == code
    assert blocked["delivery"] == 0
    assert not (tmp_path / "consumed.jsonl").exists()


@pytest.mark.real_process(
    "A real Train worker's completion is bound to its attempt across two Host restarts and a "
    "Studio resume."
)
def test_real_studio_worker_resume_binds_completion_after_daemon_restart(
    private_host, tmp_path, monkeypatch, request
):
    host = private_host
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.receipt_validity import ResultReplay
    from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
    from feedbax.persistence.completion import read_completion_bindings
    from feedbax.host.job_completion import verify_bound_training_completion
    from feedbax.jobs import JobService
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.method_checkpoint import LATEST_NAME, retain_checkpoint_evidence
    from feedbax.persistence.train_metrics import metric_segments, read_metric_prefix, train_metrics_ref
    from feedbax.persistence.checkpoint_errors import CheckpointCustodyError
    from feedbax.training.method_runtime import TrainingLoop
    from feedbax.host.training_worker import check_train
    from feedbax.persistence.evidence import read_execution_evidence, read_result_evidence, release_checkpoint_evidence, stage_checkpoint_evidence
    from feedbax.web.api import jobs, projects
    from feedbax.web.services.project_folder import ProjectFolderService
    from feedbax.web.services.project_plan import ProjectPlanService
    from feedbax.web.services.backend_journal import backend_journal
    from feedbax.web.services.job_activity import JobActivity
    from feedbax.contracts.project import Project
    from tests.support.document_train_pair import authored_documents, document_project

    # Pause only the original attempt at its first committed update so the
    # actual host can deliver the checkpoint stop before the next update.
    stop_ready = tmp_path / "stop-ready"
    folder = "document-resume"
    project_root = tmp_path / "projects" / folder
    (tmp_path / "gated_training.py").write_text(f"""
import os
import time
from pathlib import Path
from feedbax.training.method_runtime import TrainingLoop
run_block = TrainingLoop.run_block

def pause_first_update(self, state, *, completed, count, limit=None):
    result = run_block(self, state, completed=completed, count=count, limit=limit)
    if completed == 0:
        Path({str(stop_ready)!r}).touch()
{until_exists('os.environ["FEEDBAX_HOST_STOP_FILE"]', indent="        ")}    return result

TrainingLoop.run_block = pause_first_update
""")

    service = JobService(HostClient(host.root, interpreter=None), new_application_registry_bundle())
    monkeypatch.setattr(
        service,
        "_training_worker",
        replace(
            service._training_worker,
            env=service._training_worker.env | {
                "JAX_PLATFORMS": "cpu",
                "PYTHONPATH": os.pathsep.join((str(project_root), str(tmp_path), str(Path(__file__).resolve().parents[1]))),
            },
            preload=(*service._training_worker.preload, "gated_training", "metric_wrapper"),
        ),
    )
    app = FastAPI()
    app.include_router(jobs.router)
    app.include_router(projects.router)
    app.state.job_service = service
    app.state.journal = backend_journal()
    app.state.job_activity = JobActivity(service, app.state.journal)

    def close_studio():
        # As the application lifespan does: the follower's long poll ends with the client.
        service.host.close()
        app.state.job_activity.close()

    request.addfinalizer(close_studio)
    app.state.remote_runs = None
    app.state.project_folders = ProjectFolderService(
        tmp_path / "projects", application_registries(), journal=app.state.journal,
    )
    app.state.project_plan = ProjectPlanService(app.state.project_folders, service)
    client = TestClient(app)
    raw = document_project(authored_documents())
    raw["steps"]["train"]["base"]["inline"]["training_config"]["checkpoints"] = [{"every": 1}]
    save_project(app.state.project_folders.root / folder, Project.model_validate(raw))
    wrapper = project_root / "metric_wrapper.py"
    wrapper_code = """from feedbax.persistence.train_metrics import MetricDelta

import numpy as np

original = MetricDelta.write

def add_metric(self, start, end, metrics, *, replicas):
    return original(self, start, end, {**metrics, "wrapper": np.full((end - start, replicas), 1)}, replicas=replicas)

MetricDelta.write = add_metric
"""
    wrapper.write_text(wrapper_code)
    opened = app.state.project_folders.read_plan(folder, revision=None)
    project = opened.project_id
    revision = opened.revision
    submission = {
        "token": "ordinary-m1",
        "revision": revision,
        "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
    }
    run_path = f"/api/projects/{project}/train-runs"
    submitted = client.post(run_path, json=submission)
    assert submitted.status_code == 202, submitted.text
    producer = submitted.json()["items"][0]["job_id"]

    def in_store(job):
        # Completion edges join jobs of one Store, and a job has a Store when its launch binds a request.
        return replace(job, launch=replace(job.launch, payload={
            "project_id": project, "request_id": job.request, "manifest_root": str(opened.store_path),
            "canonical_request": {"test": "completion probe"},
        }))

    consumer = in_store(run_job(
        "consumer",
        f"""
import json
from pathlib import Path
from {read_completion_bindings.__module__} import {read_completion_bindings.__name__}
from {verify_bound_training_completion.__module__} import {verify_bound_training_completion.__name__}
bindings = read_completion_bindings()["bindings"]
assert len(bindings) == 1
verify_bound_training_completion(Path({str(opened.store_path)!r}), bindings[0]["completion"])
Path({str(tmp_path / "verified.json")!r}).write_text(json.dumps(bindings[0]))
""",
        project=project,
        edges=(Edge(producer, authenticated_completion=True), Edge("gate")),
        slot="light",
    ))
    # Give this probe Studio job metadata so its events reach the public
    # projection. The withheld publication keeps it out of worker delivery.
    visible_consumer = replace(
        in_store(run_job(
            "visible-consumer",
            "raise AssertionError('Withheld publication must prevent delivery')",
            project=project,
            request=f"train:{'0' * 64}",
            edges=(
                Edge(producer, authenticated_completion=True),
                Edge("gate", "withheld"),
            ),
            slot="light",
        )),
        data={key: value for key, value in job_row(host, producer)["data"].items() if key != "target"},
    )
    internal = admit(
        host,
        "real-completion",
        consumer,
        visible_consumer,
        _completion_gate(tmp_path, project=project),
    )
    collision = client.post(run_path, json=submission | {"token": "real-completion"})
    assert collision.status_code == 409, collision.text
    hidden_stop = client.post("/api/jobs/stop", json={"job_ids": [consumer.id], "mode": "force"})
    assert hidden_stop.status_code == 202, hidden_stop.text
    assert hidden_stop.json()[0]["error"]["code"] == "unknown_job"
    assert client.post(f"/api/jobs/{consumer.id}/seen").status_code == 422
    hidden_resume = client.post(
        f"/api/jobs/{consumer.id}/resume", json={"token": "internal-resume"}
    )
    assert hidden_resume.status_code == 422
    wait_until(lambda: stop_ready.exists() or job_row(host, producer)["outcome"])
    assert stop_ready.exists(), job_row(host, producer)
    stopping = client.post("/api/jobs/stop", json={"job_ids": [producer], "mode": "checkpoint"})
    assert stopping.status_code == 202, stopping.text
    wait_until(lambda: job_row(host, producer)["outcome"])
    stopped = job_row(host, producer)
    assert stopped["state"] == "stopped", stopped
    assert stopped["train_entry"]
    checkpoint = stopped["checkpoint"]
    assert checkpoint["completed_updates"] == 1
    producer_root = Path(checkpoint["checkpoint_root"])
    provider = ImmutableArtifactBlobProvider(opened.store_path)
    staged_name = f"execution/checkpoints/{producer}"
    pointer = CheckpointLatestPointer.model_validate(checkpoint["pointer"])
    durable = provider.read_ref(f"checkpoints/{producer}/{pointer.transaction_id}")
    assert durable and provider.read_ref(staged_name) is None
    rejected = provider.store_object(b"not the checkpoint's accepted evidence")
    stage_checkpoint_evidence(provider, producer, rejected)
    with pytest.raises(CheckpointCustodyError):
        retain_checkpoint_evidence(provider, producer_root, pointer, evidence=(rejected,))
    assert provider.read_ref(staged_name) is not None
    release_checkpoint_evidence(provider, producer)
    assert provider.read_ref(f"checkpoints/{producer}/{pointer.transaction_id}") == durable
    from feedbax.persistence.train_job import read_train_job

    stopped_store_entry = read_train_job(provider, producer)
    stopped_prefix = stopped_store_entry.recovery.metrics_prefix
    assert stopped_prefix is not None
    assert job_row(host, consumer.id)["state"] == "queued"
    assert _bound_edge(host) is None
    cursor = host.jobs_snapshot()["cursor"]
    restart(host)
    assert job_row(host, consumer.id)["state"] == "queued"

    mismatched = replace(
        run_job("mismatched-resume", "pass", project=project, request=stopped["request"]),
        continues=producer,
    )
    admit(host, "mismatched-continuation", mismatched)
    wait_until(lambda: job_row(host, mismatched.id, "succeeded"))
    assert job_row(host, consumer.id)["state"] == "queued"
    assert _bound_edge(host) is None

    resumed = client.post(f"/api/jobs/{producer}/resume", json={"token": "ordinary-m1-resumed"})
    assert resumed.status_code == 202, resumed.text
    continuation = resumed.json()
    continued = continuation["job_id"]
    assert continuation["continues"] == producer
    assert continuation["request_id"] == stopped["request"]
    resumed_launch = host.jobs(job_id=continued, include_launch=True)[0]["launch"]
    assert resumed_launch["payload"]["resume"] == checkpoint
    wait_until(lambda: job_row(host, continued)["outcome"])
    finished = job_row(host, continued)
    assert finished["state"] == "succeeded", finished
    assert finished["outcome"]["store_success"]
    store = ImmutableArtifactBlobProvider(Path(resumed_launch["payload"]["manifest_root"]))
    reference = ContentObjectRef.model_validate(finished["outcome"]["store_success"])
    receipt = SuccessView(store).read_receipt(reference)
    trace = read_result_evidence(store, receipt).trace
    history = read_metric_prefix(store, train_metrics_ref(receipt), completed=2, origin=0)
    assert history.chunks[0][0] == stopped_prefix
    assert [segment[("wrapper",)].tolist() for segment in metric_segments(store, history)] == [[1], [1]]
    history_response = client.get(f"/api/jobs/{continued}/training-metrics", params={"project": project, "intervals": 256})
    assert history_response.status_code == 200, history_response.text
    assert history_response.json()["ends"] == [1, 2]
    (previous,) = trace.prefixes
    assert read_execution_evidence(store, previous).trace.computation.completed_steps == 1
    assert trace.computation.completed_steps == 1

    def unexpected_update(*args, **kwargs):
        raise AssertionError("An exact Train check ran a numerical update")

    with monkeypatch.context() as patch:
        patch.setattr(TrainingLoop, "run_block", unexpected_update)
        evidence = check_train(ResultReplay(
            store_root=store.root, request_id=stopped["request"],
            receipt=reference, checks=("code",),
        ))
    assert evidence.code.outcome == "equal", evidence
    from feedbax.validity.admission import observe_files, observe_notice
    from feedbax.validity.source import SourceCatalog

    wrapper.write_text(wrapper_code.replace('replicas), 1)', 'replicas), 2)'))
    project_trace = trace.model_copy(update={
        "sources": tuple(source for source in trace.sources if source.path.scope == "project"),
        "indeterminate": tuple(path for path in trace.indeterminate if path.scope == "project"),
    })
    catalog = SourceCatalog({"project": project_root})
    notice = observe_notice(
        (project_trace,), catalog=catalog, read_object=store.get_object,
        registry={(item.family, item.requested_key): item for item in trace.registry}, environment=trace.environment,
    )
    assert not observe_files((project_trace,), catalog=catalog)
    assert notice is not None and any(
        change.path.path == wrapper.name and "add_metric" in change.functions
        for change in notice.outside_computation if getattr(change, "path", None) is not None
    )
    pinned = wait_until(lambda: _bound_edge(host) or job_row(host, consumer.id, "blocked"))
    assert "completion" in pinned, (pinned, finished["outcome"])
    completion = pinned["completion"]
    assert pinned["dependency_job_id"] == producer
    assert completion["producer_job_id"] == continued
    assert completion["receipt"] == finished["outcome"]["receipt"]
    assert completion["checkpoint"] == finished["checkpoint"]["pointer"]
    assert completion["checkpoint"]["completed_updates"] == 2
    restart(host)
    assert _bound_edge(host) == pinned
    latest = Path(finished["checkpoint"]["checkpoint_root"]) / LATEST_NAME
    latest.write_text("This mutable pointer is outside the pinned completion closure.")
    (tmp_path / "open-gate").touch()
    terminal = wait_until(lambda: job_row(host, consumer.id)["outcome"])
    assert terminal["outcome"] == "succeeded", host.events(stream_start(host))["events"][-10:]
    assert job_row(host, consumer.id)["delivery"] == 1
    assert json.loads((tmp_path / "verified.json").read_text()) == pinned
    raw = host.events(after=cursor, projects=(project,))
    assert [
        event["data"]
        for event in raw["events"]
        if event["job_id"] == consumer.id and event["kind"] == "dependency_bound"
    ] == [pinned]
    assert [
        (candidate, stage) for job, _, candidate, stage in _rejections(host) if job == visible_consumer.id
    ] == [(mismatched.id, "continuation")]
    public = {job: client.get(f"/api/jobs/{job}/events") for job in (continued, visible_consumer.id, consumer.id)}
    assert public[consumer.id].status_code == 422, public[consumer.id].text
    assert public[visible_consumer.id].json()["events"]
    listed = client.get("/api/jobs", params={"project": project})
    assert listed.status_code == 200, listed.text
    (shown,) = [job for job in listed.json()["jobs"] if job["job_id"] == continued]
    assert shown["status"] == "succeeded" and not shown["can_resume"]
    assert shown["progress"]["completed"] == shown["progress"]["total"] == 2
    assert not any(
        event["kind"] == "dependency_bound"
        or {"completion", "completion_error"} & event["data"].keys()
        for job in (continued, visible_consumer.id) for event in public[job].json()["events"]
    ), "Detailed history exposed host-only completion evidence."

    async def observe_folder():
        from httpx import ASGITransport, AsyncClient

        notices = []
        changed = asyncio.Event()
        opened = client.get("/api/jobs", params={"project": project}).json()["cursor"]

        async def receive():
            await changed.wait()
            return {"type": "http.disconnect"}

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as http:

            async def send(message):
                if message["type"] != "http.response.body" or changed.is_set():
                    return
                body = message.get("body", b"").decode()
                if body.startswith("event: project_revision\n"):
                    assert "id:" not in body
                    notice = json.loads(body.split("data: ", 1)[1])
                    notices.append(notice["revision"])
                    if len(notices) == 1:
                        edit = await http.post(
                            f"/api/projects/{folder}/files",
                            json={
                                "revision": revision,
                                "files": [{
                                    "kind": "step",
                                    "id": "observe",
                                    "step": {"label": "Step", "kind": "train", "base": {"inline": {}}},
                                }],
                            },
                        )
                        assert edit.status_code == 201, edit.text
                        assert edit.json()["snapshot"]["revision"] != revision
                if len(notices) == 2:
                    changed.set()

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "method": "GET",
                "path": "/api/events",
                "query_string": f"machine=true&project={project}&folder={folder}".encode(),
                "headers": [(b"last-event-id", f"{opened['instance']}:{opened['position']}".encode())],
                "http_version": "1.1",
                "scheme": "http",
                "server": ("testserver", 80),
            }
            await asyncio.wait_for(app(scope, receive, send), timeout=HANG_SECONDS)
        return notices

    notices = asyncio.run(observe_folder())
    current = client.get(f"/api/projects/{folder}").json()
    assert notices == [revision, current["revision"]]


def test_resumed_consumer_inherits_its_pinned_completion(local_host, tmp_path, completion_worker):
    producer = completion_worker("producer")
    consumer = _completion_consumer(tmp_path, producer.id)
    admit(local_host, "dependencies", producer, consumer, _completion_gate(tmp_path))
    (tmp_path / "release-producer").touch()
    pinned = wait_until(lambda: _bound_edge(local_host))
    assert local_host.stop([consumer.id], "checkpoint")[0]["state"] == "stopped"
    assert job_row(local_host, consumer.id)["delivery"] == 0

    newer = completion_worker("new-producer")
    admit(local_host, "newer", newer)
    (tmp_path / "release-new-producer").touch()
    wait_until(lambda: job_row(local_host, newer.id, "succeeded"))
    resumed = Job(
        "resumed-consumer",
        consumer.project,
        consumer.request,
        consumer.launch,
        slot=consumer.slot,
        continues=consumer.id,
    )
    admit(local_host, "resume-consumer", resumed)
    wait_until(lambda: job_row(local_host, resumed.id, "succeeded"))
    assert json.loads((tmp_path / "consumed.jsonl").read_text()) == {"bindings": [pinned]}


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
        # A reply would mean the Host served the poll to its end before exiting.
        with pytest.raises(HostError) as ended:
            HostClient(client.root, interpreter=Path(sys.executable)).events(stream_start(client), wait=30)
        assert ended.value.code == "disconnected"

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


def test_shutdown_ends_the_host_with_its_live_jobs_and_workers(tmp_path, monkeypatch):
    from feedbax.host import client as client_module

    running = client_module._running
    # The Host runs in this process, so the client sees it exit by its release of the root.
    monkeypatch.setattr(client_module, "_running", lambda pid: pid != os.getpid() and running(pid))
    root = tmp_path / "host"
    with inline_host_at(root, executor=None) as client:
        job, workers = _started_with_a_live_job(client, tmp_path)
        assert client.shutdown("defer") == {"status": "deferred", "jobs": [job.id], "foreign": False}
        assert job_row(client, job.id, "running")
        assert client.shutdown() == {"status": "exited", "jobs": [job.id]}
        assert _exited(client)
    assert wait_until(lambda: all(_ended(pid) for pid in workers))
    assert HostClient(root, interpreter=None).shutdown() == {"status": "absent"}
    with inline_host_at(root, executor=None) as successor:
        assert job_row(successor, job.id)["outcome"]["error"]["code"] == "service_stopped"


def test_a_host_that_holds_its_root_before_binding_its_address_is_not_absent(tmp_path, monkeypatch):
    import math
    from feedbax.host.daemon import Host
    from tests.support.inline_host import InlineExecutor

    monkeypatch.delenv("FEEDBAX_DESKTOP_RELEASE_ROOT", raising=False)
    runtime = os.path.realpath(sys.executable)
    release = str(Path(runtime).parent.parent)
    client = HostClient(tmp_path / "host", interpreter=None)

    def retire() -> str:
        return client.retire_runtime(runtime, release, "defer")["status"]

    async def scenario() -> tuple[str, str]:
        host = Host(client.root, idle_exit_seconds=math.inf, executor=InlineExecutor())
        unbound = await asyncio.to_thread(retire)
        serving = asyncio.create_task(host.run())
        try:
            answered = await asyncio.to_thread(wait_until, lambda: (status := retire()) != "unanswered" and status)
        finally:
            serving.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await serving
        return unbound, answered

    assert asyncio.run(scenario()) == ("unanswered", "released")
    assert retire() == "absent"


def test_shutdown_raises_for_a_host_that_does_not_answer(tmp_path):
    import socket

    client = HostClient(tmp_path / "root", interpreter=Path(sys.executable))
    assert client.shutdown() == {"status": "absent"}
    # A process listening at the Host's address that closes each connection unanswered.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(client.address))
        try:
            listener.listen()
            with ThreadPoolExecutor(1) as pool:
                pool.submit(lambda: listener.accept()[0].close())
                with pytest.raises(HostError) as unanswered:
                    HostClient(client.root, interpreter=Path(sys.executable)).shutdown()
        finally:
            client.address.unlink()
    assert unanswered.value.code == "disconnected"


def test_shutdown_of_a_host_already_exiting_waits_for_it_to_exit(tmp_path):
    """A Host ended by a signal while a shutdown request is in flight, as when a test ends its own Host."""
    import fcntl
    import socket
    import threading

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    client = HostClient(root, interpreter=Path(sys.executable))
    released = threading.Event()
    with (root / "host.lock").open("a") as lock, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        fcntl.flock(lock, fcntl.LOCK_EX)
        listener.bind(str(client.address))
        try:
            listener.listen()
            with ThreadPoolExecutor(1) as pool:
                ending = pool.submit(lambda: (client.shutdown(), released.is_set()))
                connection, _ = listener.accept()
                with connection, connection.makefile("rb") as request:
                    assert json.loads(request.readline())["op"] == "shutdown"
                client.address.unlink()
                released.set()
                fcntl.flock(lock, fcntl.LOCK_UN)
                assert ending.result(timeout=HANG_SECONDS) == ({"status": "exited", "jobs": []}, True)
        finally:
            client.address.unlink(missing_ok=True)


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
            host.idle_exit_seconds = 0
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


@pytest.mark.real_process("A client whose first Host process exits finding the root held starts a second that answers.")
def test_a_client_starts_a_host_after_one_that_held_the_root_exits_unanswered(private_hosts, monkeypatch):
    """As when a client arrives while an idle Host is exiting: its first start finds the root held."""
    import fcntl

    from feedbax.host import client as client_module

    root = private_hosts / "host"
    root.mkdir(mode=0o700)
    launched = []
    launch = client_module.launch_host

    def recorded(*args, **kwargs):
        launched.append(launch(*args, **kwargs))
        return launched[-1]

    monkeypatch.setattr(client_module, "launch_host", recorded)
    client = HostClient(root, interpreter=Path(sys.executable))
    with ThreadPoolExecutor(1) as pool:
        with (root / "host.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            answer = pool.submit(client.ping)
            wait_until(lambda: launched and launched[0].poll() is not None)
        assert answer.result(timeout=HANG_SECONDS)["pid"] == launched[-1].pid
    assert len(launched) == 2


@pytest.mark.parametrize("removal", ["rename", "delete"])
def test_a_host_whose_root_is_removed_exits_with_its_workers(local_host, tmp_path, removal):
    _, workers = _started_with_a_live_job(local_host, tmp_path)
    if removal == "rename":
        # As pytest removes a temporary directory: rename it aside, then delete it.
        local_host.root.rename(tmp_path / "garbage")
    else:
        shutil.rmtree(local_host.root, ignore_errors=True)
    assert wait_until(lambda: _exited(local_host) and all(_ended(pid) for pid in workers))
    shutil.rmtree(tmp_path / "garbage", ignore_errors=True)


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


def test_a_read_that_writes_fails(tmp_path, monkeypatch):
    from feedbax.host.store import Store

    def submissions(self, **filters):
        self.db.execute("INSERT INTO records VALUES ('written', '{}')")
        return []

    monkeypatch.setattr(Store, "submissions", submissions)

    async def probe(host, task):
        failed = await asyncio.to_thread(_request, host, "submissions", id=None, token=None)
        return failed["error"]["code"], await asyncio.to_thread(_request, host, "record_get", key="written")

    assert _run_host(tmp_path, probe) == ("host_failed", {"value": None})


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
