"""The Host holds an Analyze output the Store does not keep until the runs that read it settle."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.project import Project
from feedbax.host import light_worker
from feedbax.host.bindings import forget_superseded
from feedbax.host.protocol import LIVE_STATES
from feedbax.host.held_outputs import HeldOutputs
from feedbax.host.store import Store
from feedbax.persistence import artifact_custody, dataset as dataset_module
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.host import job_row, token, wait_until
from tests.support.inline_host import deliveries_held, inline_host_at, serving_at
from tests.support.saved_project import save_project
from tests.support.held_outputs import LAST, PRODUCER, READER, Session, _definition, _session
from feedbax.contracts.effective_success import NotKeptProduct
from tests.support.refusals import placed
from tests.support.host_rows import job_rows

pytest_plugins = ["tests.support.held_outputs"]


def test_a_failed_reader_holds_the_output_until_it_is_dismissed(inline_host, tmp_path, monkeypatch, reader_fails):
    with _session(tmp_path, inline_host, monkeypatch) as session:
        jobs = session.submit("first")
        producer, reader = session.element(jobs, PRODUCER), session.element(jobs, READER)
        assert (producer["state"], reader["state"]) == ("succeeded", "failed")
        product = session.produced(producer)
        assert session.held(product) and not session.in_store(product)
        shown, _ = session.shown(PRODUCER)
        assert shown["status"] == "succeeded" and "not_kept" not in shown["result"]
        assert shown["result"]["size_bytes"] == product.recorded.size

        response = session.client.post(f"/api/jobs/{reader['id']}/seen")
        assert response.status_code == 200, response.text
        wait_until(lambda: not session.held(product))
        assert not session.in_store(product)
        shown, _ = session.shown(PRODUCER)
        assert shown["status"] == "succeeded" and shown["result"]["not_kept"] is True


def test_a_held_output_whose_bytes_are_gone_fails_its_reader_once_and_is_made_again(
    inline_host, tmp_path, monkeypatch, reader_fails,
):
    """Caught: the reader of a held output whose bytes are gone ends with another code than `output_not_kept`, or the
    Host keeps the hold, so that every Run after it fails the same way."""
    with _session(tmp_path, inline_host, monkeypatch) as session:
        first = session.submit("first")
        producer = session.element(first, PRODUCER)
        assert session.element(first, READER)["state"] == "failed"
        product = session.produced(producer)
        assert session.held(product)
        (inline_host.root / "held" / artifact_custody.content_object_relative_path(product.recorded.sha256)).unlink()

        reader_fails.clear()
        second = session.submit("second", steps=("analyze",))
        reader = session.element(second, READER)
        assert reader["state"] == "failed" and reader["outcome"]["error"]["code"] == "output_not_kept"
        assert not session.holds(producer["request"])

        third = session.submit("third", steps=("analyze",))
        assert session.element(third, READER)["state"] == "succeeded"
        assert session.element(third, PRODUCER)["id"] != producer["id"]


@pytest.fixture
def evaluate_holds(monkeypatch):
    """Each Evaluate makes every output but ``summary`` not kept, as a step marked not kept whose readers will run
    has it made."""
    from feedbax.contracts.outputs import SUMMARY, Custody, custody
    from feedbax.execution.evaluation_fields import EvaluationFields

    original = EvaluationFields.produces

    def produces(self, kept, marked):
        made = original(self, kept, marked)
        return {
            name: value if name == SUMMARY or custody(made, name) is Custody.NOT_MADE else Custody.NOT_KEPT.stored
            for name, value in made.items()
        }

    monkeypatch.setattr(EvaluationFields, "produces", produces)


def _held_states(session: Session, job: dict) -> list[NotKeptProduct]:
    """The Evaluate's outputs not kept, after checking that its receipt names each and the Store keeps none."""
    view = SuccessView(session.store)
    ref = view.attempt_ref(job["id"])
    assert ref is not None
    (summary, *fields) = view.read_receipt(ref).products["states"]
    assert summary.name == "summary" and not isinstance(summary, NotKeptProduct)
    assert all(isinstance(product, NotKeptProduct) for product in fields), fields
    assert not any(session.in_store(product) for product in fields)
    return fields


def _held_paths(host, fields: list[NotKeptProduct]) -> list[Path]:
    return [host.root / "held" / artifact_custody.content_object_relative_path(product.recorded.sha256) for product in fields]


def test_an_evaluates_outputs_not_kept_are_held_apart_while_a_failed_reader_may_run_again(
    inline_host, tmp_path, monkeypatch, evaluate_reader_fails, evaluate_holds,
):
    """Caught: an Evaluate's output not kept is written to the Store, or its receipt misstates its size; the Host
    holds only one of two outputs of the request, or releases them while a failed reader may run again."""
    with _session(tmp_path, inline_host, monkeypatch, producer_kept=True) as session:
        jobs = session.submit("first")
        evaluate = next(job for request, job in jobs.items() if request.startswith("evaluate:"))
        reader = session.element(jobs, PRODUCER)
        assert (evaluate["state"], reader["state"]) == ("succeeded", "failed")
        fields = _held_states(session, evaluate)
        assert len(fields) >= 2
        held = _held_paths(inline_host, fields)
        assert [path.stat().st_size for path in held] == [product.recorded.size for product in fields]

        response = session.client.post(f"/api/jobs/{reader['id']}/seen")
        assert response.status_code == 200, response.text
        wait_until(lambda: not session.holds(evaluate["request"]))
        assert not any(session.in_store(product) for product in fields)


def test_an_evaluates_output_a_window_holds_outlives_its_reader_and_its_reservation_is_reused(
    inline_host, tmp_path, monkeypatch, evaluate_reader_fails, evaluate_holds,
):
    """Caught: a release after the last reader of an Evaluate's held outputs is dismissed deletes them while a window
    shows them; or the Evaluate, reserved for a new reader, runs again although the Host holds what it lacks."""
    considered: list[str] = []
    release = HeldOutputs.release

    def observed(self):
        pending = [request for (request,) in self.db.execute("SELECT request FROM temp.held_pending")]
        try:
            return release(self)
        finally:
            considered.extend(pending)

    monkeypatch.setattr(HeldOutputs, "release", observed)
    with _session(tmp_path, inline_host, monkeypatch, producer_kept=True) as session:
        jobs = session.submit("first")
        evaluate = next(job for request, job in jobs.items() if request.startswith("evaluate:"))
        reader = session.element(jobs, PRODUCER)
        assert (evaluate["state"], reader["state"]) == ("succeeded", "failed")
        fields = _held_states(session, evaluate)
        session.client.app.state.job_service.hold(session.store, [evaluate["request"]])

        response = session.client.post(f"/api/jobs/{reader['id']}/seen")
        assert response.status_code == 200, response.text
        wait_until(lambda: evaluate["request"] in considered)
        assert session.holds(evaluate["request"])

        made = session.succeeded()
        evaluate_reader_fails.clear()
        again = session.submit("again")
        (reserved,) = (job for request, job in again.items() if request == evaluate["request"])
        assert reserved["outcome"] == {"outcome": "reused", "retained_attempt": evaluate["id"]}
        analyses = {job["id"] for request, job in again.items() if request.startswith("analyze:")}
        assert session.element(again, PRODUCER)["id"] in analyses and session.succeeded() - made == analyses
        assert not any(session.in_store(product) for product in fields)


def test_an_evaluates_outputs_not_kept_are_read_from_the_host_and_released_when_the_reader_succeeds(
    inline_host, tmp_path, monkeypatch, evaluate_holds,
):
    """Caught: a reader of an Evaluate's held outputs cannot open them, or the Host keeps them after it succeeds."""
    with _session(tmp_path, inline_host, monkeypatch, producer_kept=True) as session:
        jobs = session.submit("first")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}
        evaluate = next(job for request, job in jobs.items() if request.startswith("evaluate:"))
        _held_states(session, evaluate)
        wait_until(lambda: not session.holds(evaluate["request"]))


def test_a_release_reads_again_only_the_rows_that_hold_or_read_the_output(
    inline_host, tmp_path, monkeypatch, reader_fails,
):
    """Caught: the Host releases a held output without naming it, so the producer's row keeps showing its output held
    until its status is read again for another reason; or the release reads again rows that neither hold nor read the
    output."""
    from feedbax.jobs import PlanJobReader
    from tests.support.checked_runs import requested_train_runs

    reads: list[frozenset[str]] = []
    original = PlanJobReader.read_plan_attempts

    def counted(self, *, requests, **kwargs):
        reads.append(frozenset(requests))
        return original(self, requests=requests, **kwargs)

    def drained() -> bool:
        structures = session.client.app.state.project_plan._structures.values()
        return not any(kept.check is not None and kept.check.draining for kept in structures)

    def shown() -> dict:
        saved = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()
        window = requested_train_runs(session.client, saved["project_id"], saved["revision"])["window_map"]
        (request,) = (
            request for element in window["analysis_elements"] if element["name"] == PRODUCER
            for request in element["requests"]
        )
        return request

    monkeypatch.setattr(PlanJobReader, "read_plan_attempts", counted)
    with _session(tmp_path, inline_host, monkeypatch) as session:
        project = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["project_id"]
        assert session.client.get("/api/jobs", params={"project": project}).status_code == 200
        jobs = session.submit("first")
        producer, reader = session.element(jobs, PRODUCER), session.element(jobs, READER)
        product = session.produced(producer)
        assert session.held(product) and "not_kept" not in shown()["result"]
        baseline = next(request for request in jobs if request.startswith("evaluate:"))
        wait_until(drained)
        reads.clear()

        response = session.client.post(f"/api/jobs/{reader['id']}/seen")
        assert response.status_code == 200, response.text
        wait_until(lambda: reads and drained())
        assert not session.held(product)
        read = frozenset().union(*reads)
        assert producer["request"] in read and baseline not in read, reads
        settled = len(reads)
        assert shown()["result"]["not_kept"] is True and len(reads) == settled, reads


def test_a_released_output_is_not_run_once_its_node_is_kept(inline_host, tmp_path, monkeypatch):
    with _session(tmp_path, inline_host, monkeypatch) as session:
        jobs = session.submit("first")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}
        product = session.produced(session.element(jobs, PRODUCER))
        wait_until(lambda: not session.held(product))
        shown, _ = session.shown(PRODUCER)
        assert shown["status"] == "succeeded" and shown["result"]["not_kept"] is True

        save_project(ProjectFolderService(tmp_path, application_registries()).root / session.project, Project.model_validate(_definition(True)))
        shown, _ = session.shown(PRODUCER)
        assert shown["status"] == "not_run" and shown.get("result") is None
        assert session.shown(READER)[0]["status"] == "succeeded"


def test_a_not_kept_output_that_changes_with_equal_code_is_a_problem_until_a_run_matches(
    inline_host, tmp_path, monkeypatch,
):
    """Each run of the Analyze records its outputs with the attribute ``made``, which the test sets between runs."""
    made = [0]
    original = light_worker.run_operation

    def run_operation(*args, **kwargs):
        return {
            name: result.inherit_coordinates(result, attrs={"made": made[0]})
            for name, result in original(*args, **kwargs).items()
        }

    monkeypatch.setattr(light_worker, "run_operation", run_operation)

    def problems(session: Session) -> list[tuple[str, str | None]]:
        return [(problem["code"], placed(problem, "step")) for problem in session.shown(PRODUCER)[1]]

    with _session(tmp_path, inline_host, monkeypatch) as session:
        assert {job["state"] for job in session.submit("first").values()} == {"succeeded"}
        assert problems(session) == []
        made[0] = 1
        assert {job["state"] for job in session.again("second").values()} == {"succeeded"}
        assert problems(session) == [("not_reproducible", "analyze")]
        assert {job["state"] for job in session.again("third").values()} == {"succeeded"}
        assert problems(session) == []


def test_a_retried_reader_reads_the_held_output_after_a_restart(tmp_path, monkeypatch, reader_fails):
    host_root = (tmp_path / "host").resolve()
    with inline_host_at(host_root) as host, _session(tmp_path, host, monkeypatch) as session:
        first = session.submit("first")
        producer = session.element(first, PRODUCER)
        assert session.element(first, READER)["state"] == "failed"
        product = session.produced(producer)
        assert session.held(product)
        unrecorded = host_root / "held" / artifact_custody.content_object_relative_path("ab" * 32)
        unrecorded.parent.mkdir(parents=True)
        unrecorded.write_bytes(b"left by a Host that ended before recording it")

        reader_fails.clear()
        with deliveries_held():
            response = session.client.post(f"/api/projects/{session.project}/train-runs", json={
                "revision": session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"],
                "token": token("held-second"),
                "run_keys": [{"variant": "default", "step": "analyze", "row": "default"}],
            })
            assert response.status_code == 202, response.text
            submission = response.json()
            executed = [item["job_id"] for item in submission["items"] if item["disposition"] == "admitted"]
            wait_until(lambda: all(job_row(host, job_id)["state"] != "queued" for job_id in executed))
            serving_at(host_root).restart()
            assert not unrecorded.exists() and session.held(product)
        second = session.settle(submission)

        assert session.element(second, READER)["state"] == "succeeded"
        runs = [job for job in host.jobs() if job["request"] == producer["request"] and job["state"] == "succeeded"]
        assert [job["id"] for job in runs] == [producer["id"]]
        wait_until(lambda: not session.held(product))
        assert not session.in_store(product)


def test_an_output_not_kept_is_hashed_only_as_often_as_writing_it(inline_host, tmp_path, monkeypatch):
    """One submission runs the producer and its reader: the Store never holds the output not kept, and nothing holds
    it once the reader succeeds. Its bytes are hashed only as often as writing them once into a Store hashes them."""
    hashed = Counter()
    stream, store_object = artifact_custody._stream_file_descriptor, ImmutableArtifactBlobProvider.store_object

    def counted_stream(*args, **kwargs):
        identity = stream(*args, **kwargs)
        hashed[identity[0]] += 1
        return identity

    def counted_store(self, data, **kwargs):
        ref = store_object(self, data, **kwargs)
        hashed[ref.sha256] += 1
        return ref

    monkeypatch.setattr(artifact_custody, "_stream_file_descriptor", counted_stream)
    monkeypatch.setattr(ImmutableArtifactBlobProvider, "store_object", counted_store)

    with _session(tmp_path, inline_host, monkeypatch, "kept", producer_kept=True) as session:
        jobs = session.submit("kept")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}
        view = SuccessView(session.store)
        ((kept,),) = view.read_receipt(view.attempt_ref(session.element(jobs, PRODUCER)["id"])).products.values()
        written = session.store.get_object(ContentObjectRef((kept.content.sha256, kept.content.size)))
    hashed.clear()
    ImmutableArtifactBlobProvider(tmp_path / "written").store_object(written)
    writing = hashed[kept.content.sha256]
    hashed.clear()

    with _session(tmp_path, inline_host, monkeypatch, "held") as session:
        jobs = session.submit("held")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}
        product = session.produced(session.element(jobs, PRODUCER))
        wait_until(lambda: not session.held(product))
        assert not session.in_store(product)

    assert product.recorded.sha256 == kept.content.sha256
    assert hashed[product.recorded.sha256] == writing


def test_no_worker_encodes_a_dataset_while_the_stores_lock_is_held(inline_host, tmp_path, monkeypatch):
    """Caught: an Analyze or an Evaluate that encodes the datasets it keeps inside the Store's lock, so every other
    writer of the Store waits for the encoding."""
    import traceback

    locked, encodings = [], []
    encode = dataset_module.encode_array_container

    def observed(*args, **kwargs):
        encodings.append(1)
        if getattr(artifact_custody._store_lock_state, "held", {}):
            locked.append("".join(traceback.format_stack(limit=8)))
        return encode(*args, **kwargs)

    monkeypatch.setattr(dataset_module, "encode_array_container", observed)
    with _session(tmp_path, inline_host, monkeypatch, "kept", producer_kept=True) as session:
        jobs = session.submit("kept")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}
    assert encodings and not locked, "\n=====\n".join(locked)


def _reads(reader: dict, producer: dict) -> bool:
    return producer["id"] in {edge["job_id"] for edge in reader["edges"]}


def test_a_new_reader_of_a_released_output_runs_its_producer_first(inline_host, tmp_path, monkeypatch):
    with _session(tmp_path, inline_host, monkeypatch) as session:
        first = session.element(session.submit("first"), PRODUCER)
        product = session.produced(first)
        wait_until(lambda: not session.held(product))

        session.edit(f"/payload/operations/{READER}/params/ddof", 0)
        jobs = session.submit("second")

        producer, reader = session.element(jobs, PRODUCER), session.element(jobs, READER)
        assert (producer["state"], reader["state"]) == ("succeeded", "succeeded") and producer["id"] != first["id"]
        assert _reads(reader, producer)
        assert session.produced(producer).recorded == product.recorded
        wait_until(lambda: not session.held(product))
        assert not session.in_store(product)


def test_a_released_output_is_not_remade_while_its_readers_are_current(inline_host, tmp_path, monkeypatch):
    """With every reader current nothing runs; when the Evaluate it reads runs again to the same states, the reader
    is reused against the released output, which is not made again."""
    with _session(tmp_path, inline_host, monkeypatch) as session:
        first = session.submit("first")
        producer = session.element(first, PRODUCER)
        made = session.succeeded()

        session.submit("current")
        assert session.succeeded() == made

        jobs = session.submit("upstream", again_baseline=True)
        (baseline,) = (job for job in jobs.values() if job["request"].startswith("evaluate:"))
        assert baseline["state"] == "succeeded"
        assert (session.element(jobs, PRODUCER)["state"], session.element(jobs, READER)["state"]) == ("reused", "reused")
        assert session.element(jobs, PRODUCER)["outcome"]["retained_attempt"] == producer["id"]
        assert session.succeeded() == made | {baseline["id"]}


def test_released_outputs_in_a_chain_are_made_again_in_order(inline_host, tmp_path, monkeypatch):
    with _session(tmp_path, inline_host, monkeypatch, chain=True) as session:
        first = session.submit("first")
        released = [session.produced(session.element(first, name)) for name in (PRODUCER, READER)]
        wait_until(lambda: not any(session.held(product) for product in released))

        session.edit(f"/payload/operations/{LAST}/params/ddof", 0)
        jobs = session.submit("second")

        align, summary, spread = (session.element(jobs, name) for name in (PRODUCER, READER, LAST))
        assert {job["state"] for job in (align, summary, spread)} == {"succeeded"}
        assert _reads(summary, align) and _reads(spread, summary)
        assert [session.produced(job).recorded for job in (align, summary)] == [product.recorded for product in released]


def _automatic_run(session: Session, monkeypatch, reader: str, step: str) -> dict[str, dict]:
    """Admit ``step`` as an automatic run, with the run of ``reader`` out of date and every run long to the Host, by
    stubbing those two judgements; return each settled job by its request."""
    from feedbax.host import deferred_reuse
    from feedbax.jobs import JobService

    reusable = JobService._reusable

    def stale_reader(self, candidate, *args, **kwargs):
        return "its input changed" if candidate.request == reader else reusable(self, candidate, *args, **kwargs)

    monkeypatch.setattr(JobService, "_reusable", stale_reader)
    monkeypatch.setattr(deferred_reuse, "is_quick", lambda *args: False)
    return session.settle(session.admit_automatic(f"automatic-{step}", step))


@pytest.mark.parametrize("later", [False, True], ids=["same step", "another step"])
def test_an_automatic_reader_of_a_long_released_output_starts_nothing(inline_host, tmp_path, monkeypatch, later):
    """The released producer is blocked, its reader ends blocked on it, and nothing runs, whether the producer is a
    node of the reader's step or of another step admitted as its prerequisite."""
    producer_name, reader_name, step = (READER, LAST, "later") if later else (PRODUCER, READER, "analyze")
    with _session(tmp_path, inline_host, monkeypatch, later=later) as session:
        first = session.submit("first", steps=("baseline", "analyze", "later") if later else ("baseline", "analyze"))
        product = session.produced(session.element(first, producer_name))
        wait_until(lambda: not session.held(product))
        made = session.succeeded()

        jobs = _automatic_run(session, monkeypatch, session.element(first, reader_name)["request"], step)

        producer, reader = session.element(jobs, producer_name), session.element(jobs, reader_name)
        assert producer["outcome"]["error"]["code"] == "explicit_run_required"
        assert (reader["state"], reader["outcome"]["error"]["code"]) == ("blocked", "dependency_ended")
        assert session.succeeded() == made


def _held_store(tmp_path: Path) -> tuple[Store, HeldOutputs]:
    store = Store(tmp_path / "host.sqlite")
    return store, store.held


def _held(store: Store) -> set[tuple[str, str, str, str]]:
    """The (Store id, request, role, name) of each output the Host holds."""
    return {tuple(row) for row in store.db.execute("SELECT store_id, request, role, name FROM held_outputs")}


def _reading(store: Store, job: str, request: str) -> None:
    """Record that ``job`` reads ``request``, as admission does for a job that has not succeeded; admission also ends
    the reads of the attempts it supersedes (`forget_superseded`)."""
    store.db.execute("INSERT INTO job_reads(job, request) VALUES (?, ?)", (job, request))


@pytest.mark.parametrize(("reader", "later", "dismissed", "needed"), [
    (None, None, False, False),
    ("queued", None, False, True),
    ("running", None, False, True),
    ("failed", None, False, True),
    ("failed", None, True, False),
    ("failed", "succeeded", False, False),
    ("failed", "failed", True, True),
    ("succeeded", None, False, False),
])
def test_a_held_output_is_released_when_no_reader_needs_it(tmp_path, reader, later, dismissed, needed):
    store, held = _held_store(tmp_path)

    def job(job_id: str, request: str, state: str) -> None:
        job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state, ended_at_ms) VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, "p", "store", request, json.dumps({"payload": {}}), "light", "{}", state, None if state in LIVE_STATES else 1),
        )
        if state != "succeeded" and job_id != "producer":
            _reading(store, job_id, "analyze:p")
        forget_superseded(store.db, job_id)

    source = tmp_path / "scratch" / "object"
    source.parent.mkdir()
    source.write_bytes(b"held bytes")
    digest = "cd" * 32
    with store.db:
        job("producer", "analyze:p", "succeeded")
        held.install("store", "analyze:p", "out", "out", "producer", source, digest, len(b"held bytes"))
        if reader is not None:
            job("reader", "analyze:r", reader)
        if later is not None:
            job("again", "analyze:r", later)
    if dismissed:
        store.see(["reader"])

    released = held.release()
    assert (released == []) == needed
    assert _held(store) == ({("store", "analyze:p", "out", "out")} if needed else set())
    assert (held.root / artifact_custody.content_object_relative_path(digest)).exists() == needed
    assert source.exists()


def test_start_up_keeps_only_recorded_held_objects(tmp_path):
    store, held = _held_store(tmp_path)
    source = tmp_path / "object"
    source.write_bytes(b"recorded")
    with store.db:
        held.install("store", "analyze:kept", "out", "out", "job", source, "ef" * 32, len(b"recorded"))
        store.db.execute("INSERT INTO held_outputs VALUES ('store', 'analyze:lost', 'out', 'out', 'job', ?, 1)", ("01" * 32,))
    unrecorded = held.root / artifact_custody.content_object_relative_path("ab" * 32)
    unrecorded.parent.mkdir(parents=True)
    unrecorded.write_bytes(b"unrecorded")

    held.reconcile()

    assert _held(store) == {("store", "analyze:kept", "out", "out")}
    assert not unrecorded.exists()


def test_a_held_object_a_later_run_of_its_output_replaces_is_removed_while_the_new_one_is_held(tmp_path):
    """Caught: the replaced object stays under the held folder until the Host next starts."""
    store, held = _held_store(tmp_path)
    with store.db:
        for job, state in (("first", "succeeded"), ("second", "succeeded"), ("reader", "queued")):
            job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
                (job, "p", "store", "analyze:r" if job == "reader" else "analyze:p", '{"payload": {}}', "light", "{}", state),
            )
        _reading(store, "reader", "analyze:p")
    paths = {}
    for job, data in (("first", b"first run"), ("second", b"second run")):
        source = tmp_path / job
        source.write_bytes(data)
        digest = sha256(data).hexdigest()
        with store.db:
            held.install("store", "analyze:p", "out", "out", job, source, digest, len(data))
        paths[job] = held.root / artifact_custody.content_object_relative_path(digest)

    assert held.release() == []
    assert not paths["first"].exists() and paths["second"].read_bytes() == b"second run"


def test_a_reader_of_a_held_output_starts_before_a_producer_of_one(tmp_path):
    store, held = _held_store(tmp_path)

    def job(job_id: str, request: str, state: str = "queued", payload: dict | None = None) -> None:
        job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, "p", "store", request, json.dumps({"payload": payload or {}}), "light", "{}", state),
        )

    source = tmp_path / "object"
    source.write_bytes(b"held")
    with store.db:
        job("held", "analyze:held", "succeeded")
        held.install("store", "analyze:held", "out", "out", "held", source, "ab" * 32, len(b"held"))
        job("adds", "analyze:adds", payload={"produces": {"out": False}})
        job("other", "analyze:other")
        job("reads", "analyze:reads")
        _reading(store, "reads", "analyze:held")
    store.policy(light=3)
    assert [row["id"] for row in store.ready()] == ["reads", "other", "adds"]
    store.policy(light=1)
    assert [row["id"] for row in store.ready()] == ["reads"]


def test_a_step_whose_outputs_not_kept_the_hosts_volume_cannot_take_is_refused_naming_both_volumes(
    own_host, tmp_path, monkeypatch, reader_fails,
):
    """A failed reader leaves the producer's output held; the next run of the step counts it, and its own outputs not
    kept, on one volume with room for the held output but not for the step's runs too: the producer again, and the
    reader, which made nothing."""
    with _session(tmp_path, own_host, monkeypatch) as session:
        jobs = session.submit("first")
        product = session.produced(session.element(jobs, PRODUCER))
        assert session.held(product) and product.recorded.size > 1000
        _free(monkeypatch, 2 * product.recorded.size - 1)
        response = session.client.post(f"/api/projects/{session.project}/train-runs", json={
            "revision": session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"],
            "token": token("held-refused"), "again": True,
            "run_keys": [{"variant": "default", "step": "analyze", "row": "default"}],
        })
    assert response.status_code == 202, response.text
    items = {item["run_key"].rpartition("/")[2]: item for item in response.json()["items"] if "/elements/" in item["run_key"]}
    assert {name: item["disposition"] for name, item in items.items()} == {PRODUCER: "rejected", READER: "rejected"}
    refusal = items[PRODUCER]["reason"]
    assert (refusal["code"], refusal["at"]["step"], refusal["kept"]) == ("no_space", "analyze", 0), refusal
    assert refusal["held"] > refusal["host"] >= product.recorded.size, refusal


def _free(monkeypatch, free: int) -> None:
    """Every volume has ``free`` bytes free."""
    from collections import namedtuple

    from feedbax import jobs as job_service

    usage = namedtuple("usage", "total used free")(10**12, 10**12 - free, free)
    monkeypatch.setattr(job_service.shutil, "disk_usage", lambda path: usage)


def _dispositions(submission: dict) -> dict[str, tuple[str, str | None]]:
    return {
        item["run_key"].rpartition("/")[2] if "/elements/" in item["run_key"] else "baseline":
        (item["disposition"], item.get("reason"))
        for item in submission["items"] if "/elements/" in item["run_key"] or "baseline" in item["run_key"]
    }


def _aligned_at(session: Session, transition: int) -> None:
    """Align the producer's velocity to the target of ``transition``: a new request with an output of equal size."""
    session.edit(f"/payload/operations/{PRODUCER}/params", {
        "position": "/v1/model/state/plant/effector~1position",
        "velocity": "/v1/model/state/plant/effector~1velocity",
        "target": "/v1/task/output/target_pos", "target_transition": transition,
    })


def test_a_kept_output_whose_request_changed_is_counted_at_its_runs_previous_size(own_host, tmp_path, monkeypatch):
    with _session(tmp_path, own_host, monkeypatch, producer_kept=True) as session:
        jobs = session.submit("first")
        view = SuccessView(session.store)
        ref = view.attempt_ref(session.element(jobs, PRODUCER)["id"])
        assert ref is not None
        ((product,),) = view.read_receipt(ref).products.values()
        size = product.recorded.size
        _aligned_at(session, 1)
        _free(monkeypatch, size - 1)
        disposition, reason = _dispositions(session.admit("changed"))[PRODUCER]
    assert disposition == "rejected" and reason["code"] == "no_space" and reason["kept"] >= size, reason


def test_an_evaluate_and_an_analyze_that_each_fit_but_not_together_are_not_both_admitted(
    own_host, tmp_path, monkeypatch,
):
    """A first changed submission, on volumes with room, measures what the Evaluate and the Analyze each count; the
    second is admitted on a volume one byte short of their sum. The refusal names, of what the two steps keep, the
    Evaluate's fields the Analyze reads, and not its own node's output that its next node reads. Each is placed at the
    submitted row that makes it, and naming them compiles nothing."""
    from feedbax import jobs as job_service
    from feedbax.contracts.project_resolution import StepTemplate, compose_step
    from feedbax.planner.compile_counts import counting

    taken: list[tuple[tuple[Path, int], ...]] = []
    take = job_service._VolumeSpace.take
    monkeypatch.setattr(job_service._VolumeSpace, "take", lambda self, *sizes: taken.append(sizes) or take(self, *sizes))
    naming: list[int] = []
    read_elsewhere = job_service._read_elsewhere

    def counted(*args):
        with counting(compose_step, StepTemplate.resolve) as counts:
            named = read_elsewhere(*args)
        naming.append(sum(count.calls for count in counts.derivations.values()))
        return named

    monkeypatch.setattr(job_service, "_read_elsewhere", counted)
    with _session(tmp_path, own_host, monkeypatch, producer_kept=True) as session:
        session.submit("first")
        _aligned_at(session, 1)
        jobs = session.settle(session.admit("measured", again_baseline=True))
        evaluate, analyze = (sum(size for _, size in sizes) for sizes in taken[-2:])
        assert evaluate > 0 and analyze > 0, taken
        view = SuccessView(session.store)
        aligned = view.read_receipt(view.attempt_ref(session.element(jobs, PRODUCER)["id"]))
        read = {item.selection.member for item in aligned.inputs["states"]} - {"summary"}
        _aligned_at(session, 2)
        _free(monkeypatch, evaluate + analyze - 1)
        submission = session.admit("together", again_baseline=True)
    dispositions = _dispositions(submission)
    assert dispositions["baseline"][0] != "rejected", dispositions
    disposition, refusal = dispositions[PRODUCER]
    assert disposition == "rejected" and refusal["code"] == "no_space", dispositions
    (baseline,) = (json.loads(item["run_key"]) for item in submission["items"] if "baseline" in item["run_key"])
    assert {
        ((output["at"]["variant"], output["at"]["step"], output["at"]["row"]), output["output"])
        for output in refusal["outputs"]
    } == {(tuple(baseline), name) for name in read}, refusal
    assert all(output.get("label") for output in refusal["outputs"]), refusal
    assert naming and not any(naming), naming
