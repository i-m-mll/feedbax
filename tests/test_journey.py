"""The owner's operations, each applied in a state the owner reaches, on a project shaped like the owner's, followed
by the five checks of `tests.support.journey.check`: what is listed opens, and every value is what one run of the
project with everything kept makes. A row that fails on develop is an expected failure naming its issue; the lane
that fixes the issue turns the row on.

The file runs in 60 s warm at 4 workers, in-process ([issue:dad0e56] comment 4422c3f4, point 8). A run that hangs
dumps every thread's stack after 150 s ([issue:5f999b6])."""

from __future__ import annotations


from collections.abc import Callable
from contextlib import ExitStack
import faulthandler
import hashlib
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
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.dataset import Dataset
from feedbax.host import HostClient, light_worker, logs, operation_runtime
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.store_format import STORE_FORMAT, store_format
from tests.support.host import wait_until
from tests.support.inline_host import InlineExecutor, deliveries_held, inline_host_at
from tests.support.journey import FORCE, STEPS, Journey, authored, check, code_installed, copy_folder, job_rows, made, project_id
from tests.support.store_format import format_five
from tests.support.journey_rows import (
    BY_MODEL, FRESH, OPERATIONS, PEEK, PEEK_AGAIN, READER, ROW, _by_model_readers, _element_reader, _step_label_readers, _unpeek,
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
    ((FRESH, "run until", "format 5 Store"), "resume converted"),
    ((FRESH, "run until", "add set-aside reader", "retire and side run", "format 5 Store and Host"), "status converted"),
    ((FRESH, "run until", "add set-aside reader", "retire and side run", "format 5 Store and Host"), "retire set aside"),
    (("add summary readers", "format 5 Store"), "run converted"),
    (("format 5 Store", "run converted"), "remake restated"),
    (("again row", "format 5 Store", "run converted"), "add reader"),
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
        data = run_operation(*args, **kwargs)
        coords = data.descriptor.coords
        source = coords["source"].model_copy(update={"inline_values": (7,)})
        descriptor = data.descriptor.model_copy(update={"coords": coords | {"source": source}})
        return Dataset.bind(
            descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
            load_tensor=data.data,
        )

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


def test_a_copied_home_lists_a_store_below_the_format_as_not_known_and_changes_nothing(journey, reference, tmp_path):
    """[issue:e49168b]: the owner's Store is one format below the code, and a copy of the Host's home, whose record
    names that Store's path, is started and its job list read, as a rehearsal of the owner's does. Caught: the job list
    converts the Store, records damage in it or gives it an id, or shows its results as done or damaged; or the
    project's own open no longer converts it."""
    journey.stop()
    store = journey.store
    format_five(store)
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
    journey.serve("host")
    check(journey, reference)
    assert store_format(json.loads((store.root / "store.json").read_bytes())) == STORE_FORMAT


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


def test_a_conversion_reads_each_record_once_and_opens_no_output_but_a_dataset_header(journey, reference, tmp_path):
    """The cost of converting the owner's Store to the new request ids follows the results it converts
    ([issue:dad0e56] comment f646f828). Copies of one format 5 Store differ from it in one size each: one result
    fewer (the Report, which is left); two more attempts of every result, each with JSON outputs of its own; the
    results of another Store, which the conversion leaves as they are; and those results with another attempt each
    whose datasets are not kept, each with a descriptor object as large as an owner's. Each record is parsed once, so
    an attempt adds its receipt and nothing else, and another result its own records; each request the conversion
    changes is decoded once; no output is opened but the header of a dataset of a restated request, and a not-kept
    dataset's descriptor only when its request's step-label values change. Caught: a request decoded again for each
    attempt or for a request left as it is; an output or a descriptor object parsed as a record; a dataset header
    read again for each attempt or for a result left as it is."""
    from feedbax.persistence import request_restatement, step_number_rule

    journey.stop()
    format_five(journey.store)

    def converted(name: str, change: Callable[[Path], None] = lambda root: None) -> dict:
        root = tmp_path / name
        copy_folder(journey.store.root, root)
        change(root)
        done, decoded, opened = [], [], []
        restate, decode = request_restatement.restate_requests, step_number_rule.decode_request
        read = request_restatement.read_container_header
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(request_restatement, "restate_requests", lambda *args: done.append(restate(*args)) or done[-1])
            patch.setattr(step_number_rule, "decode_request", lambda *args: decoded.append(args[0]) or decode(*args))
            patch.setattr(request_restatement, "read_container_header", lambda *args: opened.append(args[0]) or read(*args))
            ImmutableArtifactBlobProvider(root)
        (conversion,) = done
        assert len(set(opened)) == len(opened) == conversion.tally.headers
        return conversion.tally.report() | {"decoded": len(decoded), "left": len(conversion.left)}

    def receipts(root: Path) -> dict[Path, dict]:
        return {
            path: json.loads((root / "artifacts" / "sha256" / digest[:2] / digest).read_bytes())
            for path in (root / "refs" / "attempts").iterdir()
            if (digest := json.loads(path.read_bytes())["receipt"][0])
        }

    def without_report(root: Path) -> None:
        for path, receipt in receipts(root).items():
            if receipt["request"]["id"].startswith("report:"):
                path.unlink()
                (root / "refs" / "runs" / "report" / receipt["request"]["id"]).unlink(missing_ok=True)

    def attempted(root: Path) -> None:
        for path, receipt in receipts(root).items():
            for copy in range(2):
                attempt = hashlib.sha256(f"{receipt['attempt']} {copy}".encode()).hexdigest()[:32]
                figure = canonical_json_v2_bytes({"attempt": attempt, "values": list(range(20_000))})
                digest = hashlib.sha256(figure).hexdigest()
                (folder := root / "artifacts" / "sha256" / digest[:2]).mkdir(exist_ok=True)
                (folder / digest).write_bytes(figure)
                products = {role: [
                    item | {"content": item["content"] | {"sha256": digest, "size": len(figure)}}
                    if item["content"]["media_type"] != DATASET_MEDIA_TYPE else item for item in items
                ] for role, items in receipt["products"].items()}
                data = canonical_json_v2_bytes(receipt | {"attempt": attempt, "products": products})
                digest = hashlib.sha256(data).hexdigest()
                (folder := root / "artifacts" / "sha256" / digest[:2]).mkdir(exist_ok=True)
                (folder / digest).write_bytes(data)
                ref = json.loads(path.read_bytes()) | {"receipt": [digest, len(data)]}
                path.with_name(attempt).write_bytes(canonical_json_v2_bytes(ref))

    def with_other_results(root: Path) -> None:
        other = reference.journey.store.root
        for folder in ("artifacts", "refs/runs", "refs/attempts", "refs/jobs", "refs/checkpoints", "checkpoints",
                       "manifests", "references"):
            for path in sorted((other / folder).rglob("*")) if (other / folder).is_dir() else ():
                target = root / path.relative_to(other)
                if path.is_file() and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)

    def described(root: Path) -> None:
        with_other_results(root)
        other = reference.journey.store.root
        for path in sorted((other / "refs" / "attempts").iterdir()):
            digest = json.loads(path.read_bytes())["receipt"][0]
            receipt = json.loads((other / "artifacts" / "sha256" / digest[:2] / digest).read_bytes())
            attempt = hashlib.sha256(f"{receipt['attempt']} described".encode()).hexdigest()[:32]
            descriptor = canonical_json_v2_bytes({
                "schema_version": "feedbax.array_container.v1", "attempt": attempt,
                "coords": [f"member-{index}" for index in range(30_000)],
            })
            products = {role: [
                item | {"kept": False, "descriptor_object": [hashlib.sha256(descriptor).hexdigest(), len(descriptor)]}
                if item["content"]["media_type"] == DATASET_MEDIA_TYPE else item for item in items
            ] for role, items in receipt["products"].items()}
            if products == receipt["products"]:
                continue
            for data in (descriptor, canonical_json_v2_bytes(receipt | {"attempt": attempt, "products": products})):
                digest = hashlib.sha256(data).hexdigest()
                (folder := root / "artifacts" / "sha256" / digest[:2]).mkdir(exist_ok=True)
                (folder / digest).write_bytes(data)
            ref = json.loads(path.read_bytes()) | {"receipt": [digest, len(data)]}
            (root / "refs" / "attempts" / attempt).write_bytes(canonical_json_v2_bytes(ref))

    base = converted("base")
    fewer = converted("fewer", without_report)
    more = converted("attempts", attempted)
    other = converted("other", with_other_results)
    descriptors = converted("descriptors", described)
    receipt = "feedbax.proof.effective-success.v2"
    assert base["decoded"] and base["datasets_rewritten"], base
    assert fewer["left"] == base["left"] - 1 and sum(fewer["opened"].values()) < sum(base["opened"].values()), (
        fewer, base,
    )
    assert more["opened"] == base["opened"] | {receipt: 3 * base["opened"][receipt]}, (more, base)
    assert {key: more[key] for key in ("decoded", "dataset_headers_read", "datasets_rewritten", "bytes_copied")} == {
        key: base[key] for key in ("decoded", "dataset_headers_read", "datasets_rewritten", "bytes_copied")
    }, (more, base)
    assert {key: other[key] for key in ("decoded", "dataset_headers_read", "datasets_rewritten", "bytes_copied")} == {
        key: base[key] for key in ("decoded", "dataset_headers_read", "datasets_rewritten", "bytes_copied")
    }, (other, base)
    assert other["requests_restated"] == base["requests_restated"], (other, base)
    assert sum(other["opened"].values()) > sum(base["opened"].values()), (other, base)
    added = descriptors["opened"][receipt] - other["opened"][receipt]
    assert added and descriptors["opened"] == other["opened"] | {receipt: other["opened"][receipt] + added}, (
        descriptors, other,
    )
    assert {kind: size for kind, size in descriptors["parsed_bytes"].items() if kind != receipt} == {
        kind: size for kind, size in other["parsed_bytes"].items() if kind != receipt
    }, (descriptors, other)


def test_a_conversion_stopped_part_way_finishes_when_the_store_is_next_opened(journey, reference, tmp_path, monkeypatch):
    """The owner's Store, written in format 5, is opened and the conversion stops after moving some of its run refs.
    Caught: the next open refuses, leaves a result under its old id, or ends with other refs than a conversion that was
    not stopped."""
    from feedbax.persistence.request_restatement import RECORD_REF
    from feedbax.persistence.store_refs import ref_files

    def refs(store: ImmutableArtifactBlobProvider) -> dict[str, dict | None]:
        return {name: store.read_ref(name) for name, _ in ref_files(store) if name != RECORD_REF}

    journey.stop()
    root = journey.store.root
    format_five(journey.store)
    copy_folder(root, tmp_path / "whole")
    whole = refs(ImmutableArtifactBlobProvider(tmp_path / "whole"))
    moved = 0
    swap = ImmutableArtifactBlobProvider.compare_and_swap_ref

    def stopping(self, name, *, expected, replacement):
        nonlocal moved
        if name.startswith("runs/") and replacement is None:
            moved += 1
            if moved == 4:
                raise OSError("stopped")
        return swap(self, name, expected=expected, replacement=replacement)

    artifact_custody._opened.discard(root)
    with monkeypatch.context() as patch:
        patch.setattr(ImmutableArtifactBlobProvider, "compare_and_swap_ref", stopping)
        with pytest.raises(OSError, match="stopped"):
            ImmutableArtifactBlobProvider(root)
    assert store_format(json.loads((root / "store.json").read_bytes())) == STORE_FORMAT - 1
    artifact_custody._opened.discard(root)
    assert refs(ImmutableArtifactBlobProvider(root)) == whole
    journey.serve("host")
    check(journey, reference)


def test_a_conversion_refuses_to_set_aside_a_ref_that_names_a_result_it_restates(journey):
    """A format 5 Store holds a ref that names both the Report's result, which the conversion leaves, and a Train's,
    which it restates. Caught: the conversion sets the ref aside, taking the restated Train out of readers' reach
    with no record of it."""
    from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
    from feedbax.persistence.effective_success import SuccessView

    journey.stop()
    root = journey.store.root
    format_five(journey.store)
    view = SuccessView(journey.store)
    receipts = {view.read_receipt(ref).request.id.partition(":")[0]: ref for ref in view.attempt_refs().values()}
    mixed = StoreClosureRef(roots=(ReceiptRoot(receipt=receipts["report"]), ReceiptRoot(receipt=receipts["train"])))
    assert journey.store.compare_and_swap_ref("packets/mixed", expected=None, replacement=mixed.model_dump(mode="json"))
    artifact_custody._opened.discard(root)
    with pytest.raises(Exception, match="ref packets/mixed, which no request it leaves owns"):
        ImmutableArtifactBlobProvider(root)


def test_a_summary_by_a_step_label_and_its_reader_are_set_aside_and_made_again_equal(journey, reference, monkeypatch):
    """[issue:db0a6e8]: the order of a summary's groups by a step label follows the label's values, so the conversion
    makes it again instead of restating it. Caught: it is restated, or its reader is; the dry run changes the Store,
    lists other results or reasons than the conversion sets aside, or states fewer bytes than it writes; the conversion
    starts without room for them; or the next Run makes another output than a run under format 6 does."""
    from feedbax.persistence import request_restatement
    from feedbax.persistence.request_restatement import read_conversion
    from feedbax.persistence.store_format import StoreFormatError
    from scripts import convert_store

    journey.edit(_by_model_readers)
    journey.run()

    def contents() -> dict[str, list[str]]:
        stored = {key: output.product.recorded.sha256 for key, (output, *_) in made(journey.store).items()}
        return {
            result["address"]: [
                stored[result["request_id"], output["role"], output["name"]] for output in result["outputs"]
            ] for result in journey.succeeds("result", "outputs", *BY_MODEL)["results"]
        }

    expected = contents()
    listed = journey.succeeds("result", "outputs", *BY_MODEL)["results"]
    summary, reader = (
        next(result["request_id"] for result in listed if result["address"].startswith(f"{step}/")) for step in BY_MODEL
    )
    journey.stop()
    root = journey.store.root
    ids = format_five(journey.store).ids
    artifact_custody._opened.discard(root)
    before = _listing(root)
    planned = convert_store.plan(root)
    assert _listing(root) == before
    reasons = {item["request"]: item["reason"] for item in cast(list[dict], planned["set_aside"])}
    assert reasons[ids[summary]] == "its settings name a step label"
    assert reasons[ids[reader]] == f"it reads {ids[summary]}, which is set aside"
    assert {request.partition(":")[0] for request in reasons.keys() - {ids[summary], ids[reader]}} == {"render", "report"}

    needed = cast(int, planned["bytes_needed_free"])
    with monkeypatch.context() as patch:
        usage = shutil.disk_usage(root)
        patch.setattr(request_restatement.shutil, "disk_usage", lambda path: usage._replace(free=needed - 1))
        with pytest.raises(StoreFormatError, match="nothing was changed"):
            ImmutableArtifactBlobProvider(root)
    assert _listing(root) == before

    convert_store.convert(root)
    written = sum(
        path.stat().st_size for path in (root / "artifacts").rglob("*")
        if path.is_file() and os.path.relpath(path, root) not in before
    )
    assert 0 < written <= cast(int, planned["bytes_to_write"]) < needed
    assert read_conversion(journey.store).left == reasons
    journey.serve("host")
    journey.run()
    assert contents() == expected
    check(journey, reference)


def test_a_result_whose_producer_cannot_be_resolved_is_set_aside_with_why(journey):
    """Caught: a conversion that stops at, or restates, a result whose producer's request the Store cannot give, or
    that does not say why it set the result aside."""
    from feedbax.contracts.store_closure import StoreClosureRef
    from feedbax.persistence.request_restatement import read_conversion

    listed = journey.succeeds("result", "outputs", "synthesize", "synth_eval", "synth_read")["results"]
    journey.stop()
    root = journey.store.root
    ids = format_five(journey.store).ids
    synthesize, evaluate, analyze = (ids[result["request_id"]] for result in listed)
    record = journey.store.store_object(canonical_json_v2_bytes({
        "plan": {"attempts": [{"request": synthesize}]}, "retired_at": "2026-12-01T00:00:00Z",
    }))
    journey.store.compare_and_swap_ref(
        f"retired/{record.sha256}", expected=None, replacement=StoreClosureRef(roots=(record,)).model_dump(mode="json"),
    )
    view = SuccessView(journey.store)
    for attempt, ref in view.attempt_refs().items():
        if view.read_receipt(ref).request.id == synthesize:
            (root / "refs" / "attempts" / attempt).unlink()
            journey.store.object_path(ref).unlink()
    (root / "refs" / "runs" / "synthesize" / synthesize).unlink()
    artifact_custody._opened.discard(root)
    done = read_conversion(ImmutableArtifactBlobProvider(root))
    assert done.left[evaluate] == (
        f"it reads {synthesize}, whose request cannot be resolved: no record names its request object; a retirement "
        "removed it at 2026-12-01T00:00:00Z"
    )
    assert done.left[analyze] == f"it reads {evaluate}, which is set aside"
    assert {request.partition(":")[0] for request in done.left.keys() - {evaluate, analyze}} <= {"render", "report"}
