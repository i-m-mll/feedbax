"""The owner's operations, each applied in a state the owner reaches, on a project shaped like the owner's, followed
by the five checks of `tests.support.journey.check`: what is listed opens, and every value is what one run of the
project with everything kept makes. A row that fails on develop is an expected failure naming its issue; the lane
that fixes the issue turns the row on.

The file runs in 60 s warm at 4 workers, in-process ([issue:dad0e56] comment 4422c3f4, point 8). A run that hangs
dumps every thread's stack after 150 s ([issue:5f999b6])."""

from __future__ import annotations


from contextlib import ExitStack
import faulthandler
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, cast

import pytest
from _pytest.faulthandler import fault_handler_stderr_fd_key
from fastapi.testclient import TestClient

from feedbax.contracts import request_identity
from feedbax.dataset import Dataset
from feedbax.host import HostClient, light_worker, logs, operation_runtime
from feedbax.persistence import artifact_custody
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_format import STORE_FORMAT, StoreFormatError
from tests.support.host import wait_until
from tests.support.inline_host import InlineExecutor, deliveries_held, inline_host_at
from tests.support.journey import FORCE, STEPS, Journey, authored, check, code_installed, copy_folder, job_rows, made, project_id
from tests.support.store_format import store_document
from tests.support.journey_rows import (
    _resp, FRESH, OPERATIONS, PEEK, PEEK_AGAIN, READER, ROW, _element_reader, _step_label_readers, _unpeek,
    state_group,
)

pytest_plugins = ["tests.support.journey_rows"]
pytestmark = pytest.mark.workers

HANG_SECONDS = 150
STEP_DIGEST = re.compile(rb"members-[0-9a-f]{64}")
"""The identity Plan compares a step label's values by, which nothing stores."""


@pytest.fixture(autouse=True)
def _dump_stacks_on_hang(request):
    """Into the process's stderr as pytest held it before capturing, as the captured stderr of a test that never ends
    is never shown."""
    faulthandler.dump_traceback_later(HANG_SECONDS, file=request.config.stash[fault_handler_stderr_fd_key])
    yield
    faulthandler.cancel_dump_traceback_later()

ROWS: list[tuple[tuple[str, ...], str]] = [
    ((), "run"),
    ((), "again row"),
    ((), "again train"),
    ((), "again resp"),
    ((), "edit figure"),
    ((), "add reader"),
    ((), "run deep reader"),
    ((), "add element reader"),
    ((), "add subject"),
    ((), "set in trials on a based Model"),
    ((), "rename value"),
    ((), "add select figure"),
    ((), "add identity select"),
    ((), "stop keeping and keep"),
    ((), "keep field"),
    ((), "release"),
    ((), "release kept field"),
    ((), "collect"),
    ((), "retire"),
    ((), "restart Host"),
    ((), "new Host home"),
    (("again row",), "collect"),
    (("again train",), "collect"),
    (("again row",), "new Host home"),
    (("again row",), "release kept field"),
    (("again row",), "add reader"),
    (("release",), "again resp"),
    (("release",), "new Host home"),
    (("release kept field",), "again row"),
    (("release kept field",), "new Host home"),
    (("release kept field",), "collect"),
    (("release kept field",), "open figure"),
    ((), "read figure mean"),
    (("release kept field",), "add reader"),
    (("release",), "read figure mean"),
    (("new Host home",), "again row"),
    (("new Host home",), "again train"),
    (("new Host home",), "edit figure"),
    (("new Host home",), "release kept field"),
    (("new Host home",), "retire"),
    (("collect",), "new Host home"),
    (("retire",), "new Host home"),
    ((FRESH,), "run"),
    ((FRESH, "run until"), "resume"),
    ((FRESH, "run until", "restart Host"), "resume"),
    ((FRESH, "run until", "new Host home"), "resume"),
    ((FRESH, "run until"), "collect"),
    ((FRESH, "run until", "add reader of the held checkpoint"), "add reader of the held checkpoint"),
    ((FRESH, "run until", "run Evaluate of the held checkpoint"), "add reader of the held checkpoint"),
    ((FRESH,), "add synthesized train"),
    (("again synthesize",), "run"),
    (("again resp, waiting",), "release"),
    (("again resp, waiting",), "restart Host without deliveries"),
    ((FRESH, "run until", "add Evaluate of the held checkpoint, waiting", "collect"), "retire train"),
    (("again row", "edit resp"), "run"),
    (("edit code", "run"), "add reader"),
    ((), "again until"),
    (("again row fails",), "status"),
]

EXPECTED_FAILURES: dict[tuple[tuple[str, ...], str], str] = {
}
"""Each row that fails on develop, with its issue."""


def _row(state: tuple[str, ...], operation: str):
    marks = state_group(state)
    if (state, operation) in EXPECTED_FAILURES:
        marks.append(pytest.mark.xfail(strict=True, reason=EXPECTED_FAILURES[state, operation]))
    return pytest.param(state, operation, marks=marks, id=" > ".join((*state, operation)))


@pytest.mark.parametrize(("state", "operation"), [_row(*row) for row in ROWS])
def test_an_operation_in_a_state_leaves_every_result_readable_and_equal_to_the_reference(
    workspace, reference, state, operation,
):
    journey = workspace(state)
    OPERATIONS[operation](journey)
    journey.deliver()
    check(journey, reference)


def _contents(journey: Journey) -> dict[tuple[str, str, str], str]:
    """The content digest of each output of every row and element, by its address."""
    stored = {key: output.product.recorded.sha256 for key, (output,) in made(journey.store).items()}
    steps = [*STEPS, "spread", "deep", "mapped", "listed", "swept", "swept_read", "scalar", "report"]
    listed = journey.succeeds("result", "outputs", *steps)["results"]
    return {
        (result["address"], output["role"], output["name"]): stored[result["request_id"], output["role"], output["name"]]
        for result in listed for output in result["outputs"]
    }


def test_nothing_stored_holds_a_value_made_from_a_request_id(journey_code, tmp_path, monkeypatch):
    """The project run under three rules for request ids makes the same bytes for every output and the same row ids,
    among them stacks of stacks whose members number their step labels differently from their reader. Caught: an output
    or a row id is made from a request id, so that a change of the rule rewrites it; or a step label is numbered in an
    order that a request id decides."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    code_installed(monkeypatch)

    def run(name: str) -> tuple[set[str], set[str], dict[tuple[str, str, str], str]]:
        with ExitStack() as stack:
            journey = Journey(tmp_path / name, kept=True, stack=stack, edits=[_element_reader, _step_label_readers])
            journey.save()
            journey.serve("host")
            rows = {item["run_key"] for item in journey.run()["items"]}
            requests = {key[0] for key in made(journey.store)}
            files = [path.read_bytes() for path in (journey.folder / "results").rglob("*") if path.is_file()]
            assert any(b'"value_id":4' in data for data in files), "no request states four step labels"
            digests = {found for data in (*files, *(row.encode() for row in rows)) for found in STEP_DIGEST.findall(data)}
            assert not digests
            return requests, rows, _contents(journey)

    requests, rows, expected = run("today")
    assert len(expected) > 50
    for salt in ("one", "two"):
        with monkeypatch.context() as patch:
            patch.setattr(request_identity, "_IDENTITY", f"feedbax.identity.request.{salt}")
            salted, salted_rows, actual = run(salt)
        assert salted.isdisjoint(requests)
        assert actual == expected
        assert salted_rows == rows


def test_an_output_holding_a_step_number_its_request_does_not_give_is_refused(journey, monkeypatch):
    """Caught: an operation writes a step label no request numbers, which every reader then names wrongly."""
    run_operation = operation_runtime.run_operation

    def mislabelled(*args, **kwargs):
        def relabelled(data):
            coords = data.descriptor.coords
            source = coords["source"].model_copy(update={"inline_values": (7,)})
            descriptor = data.descriptor.model_copy(update={"coords": coords | {"source": source}})
            return Dataset.bind(
                descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
                load_tensor=data.data,
            )

        return {name: relabelled(data) for name, data in run_operation(*args, **kwargs).items()}

    monkeypatch.setattr(light_worker, "run_operation", mislabelled)
    submission = journey.succeeds("run", ".", "resp", "--start-long", "--again")
    failed = [job for job in journey.settled(submission["project_id"]) if job["state"] == "failed"]
    assert failed
    assert all("'source' holds 7, which its request does not number" in json.dumps(job["outcome"]) for job in failed)


def _attempts(journey: Journey, request: str) -> dict[str, tuple[int, bool]]:
    """Each attempt of ``request`` in the Store: when it was accepted, in order, and whether it made the force."""
    view = SuccessView(journey.store)
    found = {}
    for attempt, ref in view.attempt_refs().items():
        receipt = view.read_receipt(ref)
        if receipt.request.id == request:
            found[attempt] = any(item.name == FORCE for item in receipt.products.get("states", ()))
    return found


def _bound(journey: Journey, reader: str, producer: str) -> set[str]:
    """The attempts of ``producer`` whose receipts the result of ``reader`` names as holding what it read."""
    view = SuccessView(journey.store)
    receipt = view.read_receipt(authored(view, reader))
    return {
        view.read_receipt(member.selection.receipt).attempt
        for members in receipt.inputs.values() for member in members
        if member.selection is not None and view.read_receipt(member.selection.receipt).request.id == producer
    }


def _keep_force(definition: dict) -> None:
    definition["steps"]["conditions"].setdefault("keep_outputs", {})[FORCE] = True


@pytest.mark.parametrize("kept", [False, True])
def test_a_reader_added_after_a_run_again_binds_the_newest_attempt(journey, reference, kept):
    """71d83ec0's Run Again candidate: an Evaluate row makes a field, not kept unless ``kept``, for a reader; with no
    reader of that field, the row runs again (with the reader of its other fields), and the new attempt does not make
    the field unless it is kept; a new reader of the field then binds the newest attempt: one made for it, or the Run
    Again's when that kept the field. Caught: the new reader binds an attempt the Run Again replaced, or the field is
    made again though the newest attempt keeps it."""
    if kept:
        journey.edit(_keep_force)
    journey.edit(PEEK)
    journey.run()
    listed = journey.succeeds("result", "outputs", "conditions")
    (producer,) = {result["request_id"] for result in listed["results"] if result["address"] == ROW}
    first = _attempts(journey, producer)
    journey.edit(_unpeek)
    journey.run(ROW, READER, again=True)
    again = _attempts(journey, producer)
    journey.edit(PEEK_AGAIN)
    journey.run()
    (reader,) = {
        result["request_id"] for result in journey.succeeds("result", "outputs", "peek")["results"]
        if result["address"].endswith("network=mass=nominal--model=default")
    }
    latest = _attempts(journey, producer)
    (replacing,) = again.keys() - first.keys()
    assert any(first.values()) and again[replacing] is kept, (first, again)
    made_for_it = latest.keys() - again.keys()
    assert _bound(journey, reader, producer) == (made_for_it or {replacing}), (first, again, latest)
    assert len(made_for_it) == (not kept), (first, again, latest)
    check(journey, reference)


def _activity(journey: Journey) -> tuple[set[tuple[str, str]], dict, set[str]]:
    """What the original project shows of the Host and its Store: its job list with the live jobs of its Store, the
    plan of a collection that keeps no past result, and the jobs that hold anything in its Store."""
    key = journey.store.store_id
    snapshot = journey.host.jobs_snapshot(project=project_id(journey.folder), live_store_id=key)
    plan = journey.succeeds("store", "gc", ".", "--keep", "none")
    return (
        {(str(job["id"]), str(job["state"])) for job in cast(list[dict[str, Any]], snapshot["jobs"])},
        {name: plan[name] for name in ("due", "waiting", "removes")},
        {binding.job for binding in journey.host.bindings(key, str(journey.store.root))},
    )


def test_a_copy_of_the_project_run_at_the_same_home_shares_nothing_with_it(journey, reference):
    """[issue:a98bd38]: the owner copies the project folder with its Store beside the original and runs in the copy, on
    the same Host. Caught: the copy's jobs show in the original's job list, its stopped Train holds results in the
    original's Store, or the original's collection plan changes."""
    before = _activity(journey)
    copy = journey.copy("copy")
    assert project_id(copy.folder) != project_id(journey.folder)
    assert copy.store.store_id != journey.store.store_id
    copy.run("train_c", again=True, until=1)
    stopped = [job for job in copy.host.jobs(project=project_id(copy.folder)) if job["state"] == "stopped"]
    assert stopped and all(job["checkpoint"] for job in stopped), stopped
    assert _activity(journey) == before
    check(copy, reference)
    check(journey, reference)


class _Watched(InlineExecutor):
    """An inline executor that records each worker it is asked to start and each signal it is asked to send."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def start(self, profile: dict, directory: Path, token: str, control) -> int:
        self.asked.append("start")
        return super().start(profile, directory, token, control)

    def signal(self, worker: int, token: str, *, escalate: bool) -> tuple[bool, str | None]:
        self.asked.append("signal")
        return super().signal(worker, token, escalate=escalate)


def _live(journey: Journey) -> tuple[dict[str, str]] | None:
    """The live jobs of the journey's Host by state, once one has a worker and one waits in the queue."""
    states = {str(job["id"]): str(job["state"]) for job in journey.jobs() if job["outcome"] is None}
    working = {state for state in states.values() if state in ("assigned", "running")}
    return (states,) if working and "queued" in states.values() else None


def test_a_copy_of_the_home_runs_nothing(journey, reference, tmp_path):
    """[issue:e7a6742]: the owner copies a home whose Host has a job with a worker and a queued job to another path,
    without the jobs' delivery folders, and starts the copy's Host while the original's runs. Caught: the copy starts or signals a worker, leaves a job
    that might run (into the original's Store, which its record names), or answers a cursor of the original's Host;
    or the original's jobs do not run to their end."""
    project = project_id(journey.folder)
    copy_root = tmp_path / "copied-home"
    watched = _Watched()
    with deliveries_held():
        journey.succeeds("run", ".", *STEPS, "--again", "--start-long")
        waited = wait_until(lambda: _live(journey))
        assert waited is not None
        (live,) = waited
        copy_folder(journey.host.root, copy_root)
        for job in live:
            shutil.rmtree(copy_root / logs.DELIVERIES / job, ignore_errors=True)
        cursor = journey.host.events(None)["cursor"]
        with inline_host_at(copy_root, executor=lambda: watched) as copy:
            copied = {job["id"]: job for job in job_rows(copy)}
            ended = {job: (copied[job]["state"], (copied[job]["outcome"] or {}).get("error")) for job in live}
            assert all(
                state == "failed" and error is not None and error["code"] == "admitted_elsewhere" for state, error in ended.values()
            ), ended
            assert copy.events(cursor).get("read_again")
        assert watched.asked == [], watched.asked
    jobs = {job["id"]: job for job in journey.settle(project)}
    assert all(jobs[job]["state"] == "succeeded" for job in live), {job: jobs[job]["state"] for job in live}
    check(journey, reference)


def _listing(root: Path) -> dict[str, tuple[int, int, int] | bytes]:
    """Every file under ``root`` with its mode, size and modification time, and ``store.json``'s bytes."""
    found: dict[str, tuple[int, int, int] | bytes] = {"store.json": (root / "store.json").read_bytes()}
    for directory, _, names in os.walk(root):
        for name in names:
            info = os.lstat(path := os.path.join(directory, name))
            found[os.path.relpath(path, root)] = (info.st_mode, info.st_size, info.st_mtime_ns)
    return found


def test_a_copied_home_lists_a_store_below_the_format_as_not_known_and_changes_nothing(journey, tmp_path):
    """[issue:e49168b]: a Store one format below the code, and a copy of the Host's home, whose record names that
    Store's path, is started and its job list read. Caught: the job list changes the Store, records damage in it or
    gives it an id, or shows its results as done or damaged; or the project's own open does not refuse it."""
    journey.stop()
    store = journey.store
    store_document(store, {"format": STORE_FORMAT - 1, "id": store.read_stored_id()})
    artifact_custody._opened.discard(store.root)
    before = _listing(store.root)
    copy_folder(journey.root / "host", journey.root / "host-copy")
    journey.serve("host-copy")
    from feedbax.web.app import create_app

    states = {job["id"]: job["state"] for job in journey.host.jobs()}
    app = create_app(
        projects_dir=tmp_path / "nothing", automatic_run="off", host=HostClient(journey.host.root, interpreter=None),
    )
    with TestClient(app) as client:
        response = client.get("/api/jobs")
    assert response.status_code == 200, response.text
    statuses = {row["job_id"]: row["status"] for row in response.json()["jobs"]}
    assert _listing(store.root) == before
    finished = {job: statuses[job] for job, state in states.items() if state in ("succeeded", "reused")}
    assert finished and set(finished.values()) == {"not_known"}, finished
    artifact_custody._opened.discard(store.root)
    with pytest.raises(StoreFormatError, match=f"format {STORE_FORMAT - 1}"):
        ImmutableArtifactBlobProvider(store.root)
    assert _listing(store.root) == before


def test_an_evaluate_and_a_train_whose_input_bytes_are_gone_end_unreadable(journey):
    """Caught: the worker of an Evaluate of a Train, or of a Train started from its checkpoint, whose Model's bytes
    leave the Store after the job was assigned ends it with an exception's text rather than `output_unreadable`
    naming the Train."""
    from feedbax.persistence.receipt_content import success_content_objects

    view = SuccessView(journey.store)
    (train,) = {
        job["request"] for job in journey.host.jobs()
        if json.JSONDecoder().raw_decode(job["data"]["run_key"])[0][1] == "train"
    }
    (model,) = view.read_receipt(authored(view, train)).products["checkpoint"]
    with deliveries_held():
        submission = journey.succeeds("run", ".", ROW, "train_c", "--again", "--start-long")
        admitted = {item["job_id"] for item in submission["items"] if item["disposition"] == "admitted"}
        assert len(admitted) == 2, submission["items"]
        wait_until(lambda: any(
            job["state"] in ("assigned", "running") for job in journey.host.jobs() if job["id"] in admitted
        ) or None)
        for ref in success_content_objects(journey.store, model):
            journey.store.object_path(ref).unlink(missing_ok=True)
    (jobs,) = wait_until(lambda: journey._settled(submission["project_id"]))
    ended = {
        job["request"].split(":")[0]: (job["state"], job["outcome"]["error"]["code"], job["outcome"]["error"].get("producer"))
        for job in jobs if job["id"] in admitted
    }
    assert ended == {
        "evaluate": ("failed", "output_unreadable", train), "train": ("failed", "output_unreadable", train),
    }, ended


def test_a_resume_continues_the_attempt_with_a_publication_past_a_later_one_without(workspace, reference):
    """A Train stopped by Run Until whose Resume failed before it published anything: Resume continues the stopped
    attempt again, not the failed one, which has nothing to resume."""
    from feedbax.host import training_worker

    def failing(*args, **kwargs):
        raise RuntimeError("Failing on purpose.")

    journey = workspace((FRESH, "run until"))
    (stopped,) = [job for job in journey.jobs() if job["data"]["label"] == "Continued"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training_worker, "_prepare_train", failing)
        journey.succeeds("resume", ".", "train_c")
        failed = {job["id"] for job in journey.settled(journey.jobs()[-1]["project"]) if job["state"] == "failed"}
    assert failed and stopped["id"] not in failed
    journey.failed |= failed
    OPERATIONS["resume"](journey)
    assert journey.jobs()[-1]["continues"] == stopped["id"], "Resume continues the stopped attempt"
    check(journey, reference)


def test_a_train_stopped_before_the_store_converts_resumes_after_it(workspace, reference):
    """O3 of [issue:613d149]: the Host record of a Train stopped before its Store converted to publications still names
    the old entry object, which no ref names after the conversion. Caught: a Resume reads that record and refuses or
    resumes from something other than the newest publication of the stopped attempt."""
    import sqlite3

    from feedbax.contracts.canonical_json import canonical_json_v2_bytes
    from feedbax.persistence.train_job import attempt_checkpoints, publications, read_named_train_job

    journey = workspace((FRESH, "run until"))
    (stopped,) = [job for job in journey.jobs() if job["data"]["label"] == "Continued"]
    newest = read_named_train_job(journey.store, stopped["id"])
    assert newest is not None
    old = journey.store.store_object(canonical_json_v2_bytes({
        "attempt": newest.attempt, "request": newest.request.model_dump(mode="json"),
        "inputs": {name: [member.model_dump(mode="json") for member in members] for name, members in newest.inputs.items()},
        "binding": newest.binding.model_dump(mode="json"),
        "checkpoints": [checkpoint.model_dump(mode="json") for checkpoint in attempt_checkpoints(journey.store, newest)],
    }))
    root = journey.host.root
    journey.stop()
    with sqlite3.connect(root / "host.sqlite") as database:
        database.execute(
            "UPDATE jobs SET train_entry=? WHERE id=?", (json.dumps(old.model_dump(mode="json")), stopped["id"]),
        )
    journey.serve(root.relative_to(journey.root.resolve()).as_posix())
    OPERATIONS["resume"](journey)
    journey.deliver()
    resumed = max(
        (job for job in journey.jobs() if job["data"]["label"] == "Continued"), key=lambda job: job["submitted_at_ms"],
    )
    assert resumed["id"] != stopped["id"] and resumed["state"] == "succeeded", resumed["outcome"]
    first = read_named_train_job(journey.store, resumed["id"])
    assert first is not None
    *_, start = (item for item in publications(journey.store, first.ref) if item.attempt == resumed["id"])
    assert start.previous == newest.ref, "the continuation follows the stopped attempt's newest publication"
    check(journey, reference)



def test_a_refusal_names_each_run_as_status_does_and_run_takes_the_name(journey, monkeypatch):
    """Caught: a refusal names a run by its key, ``step@row [variant]`` with the row's request digest, which neither
    reads as `feedbax status` lists the run nor is taken back by `feedbax run`."""
    from feedbax.contracts.refusal import LongReason
    from feedbax.validity import project_admission

    journey.edit(_resp)
    with monkeypatch.context() as long:
        long.setattr(project_admission, "long_reason", lambda *_, **__: LongReason(cause="other_run", seconds=3))
        code, _, refused = journey.command("run", ".", "analyze")
    assert code == 2, refused
    assert "feedbax run: /runs: Confirm the long runs to start them." in refused.splitlines(), refused
    named = [line.strip().rpartition(": ")[0] for line in refused.splitlines() if line.startswith("  ")]
    _, listed, _ = journey.command("status", ".")
    addresses = {line.partition("\t")[0] for line in listed.splitlines()[1:]}
    assert named and set(named) <= addresses, (named, sorted(addresses))
    assert any(":" in name for name in named), named
    code, submission, err = journey.json("run", ".", "analyze", *named)
    assert code == 0, err
    assert {item["disposition"] for item in submission["items"]} <= {"admitted", "reused"}, submission["items"]
    journey.settle(submission["project_id"])
