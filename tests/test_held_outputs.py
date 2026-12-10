"""The Host holds an Analyze output the Store does not keep until the runs that read it settle."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import signal

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import NotKeptProduct
from feedbax.contracts.project import Project
from feedbax.contracts.rollout import CannotRun
from feedbax.examples import load_shipped_projects
from feedbax.host import HostClient, light_worker
from feedbax.host.held_outputs import HeldOutputs
from feedbax.host.store import Store
from feedbax.planner.project_plan import RunKey
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import admit_run_selection
from tests.support.checked_runs import whole_train_runs
from tests.support.host import admit, job_row, run_job, token, wait_until
from tests.support.inline_host import deliveries_held, inline_host_at, serving_at
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_project_report_plan import _report_project

PRODUCER, READER, LAST = "align", "summarize", "spread"


def _definition(producer_kept: bool, *, chain: bool = False, later: bool = False, twin: bool = False) -> dict:
    """An Evaluate whose states an Analyze aligns (the producer) and then summarizes (its reader). With ``chain``, the
    summary is not kept either, and a third node reads it; with ``later``, the summary is not kept and a node of
    another step, ``later``, reads it; with ``twin``, a second Analyze `twin` of the same Analysis document reads a
    second Evaluate, `twin-baseline`."""
    definition = _report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = shipped["documents"]["simple-reaches-task"]
    authored = task["payload"]["validation_trials"]
    task["payload"]["validation_trials"] = {"left": authored["trial-1"], "right": authored["trial-2"]}
    task["payload"]["fixed_steps"] = 8
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    definition["documents"] = {
        "point-mass": shipped["documents"]["point-mass"], "task": task,
        "velocity-analysis": definition["documents"]["velocity-analysis"],
    }
    del definition["documents"]["velocity-analysis"]["payload"]["views"]
    if not producer_kept:
        definition["documents"]["velocity-analysis"]["payload"]["operations"][PRODUCER]["keep"] = False
    if chain:
        operations = definition["documents"]["velocity-analysis"]["payload"]["operations"]
        operations[READER]["keep"] = False
        operations[LAST] = {
            "label": "Spread", "operation": "feedbax.summarize",
            "params": {"variable": "mean", "over": ["state_time"], "ddof": 1},
            "inputs": {"dataset": {"element": READER, "product": "summary"}},
        }
    if later:
        analysis = definition["documents"]["velocity-analysis"]
        analysis["payload"]["operations"][READER]["keep"] = False
        definition["documents"]["spread-analysis"] = {
            "label": "Spread analysis", "schema": analysis["schema"],
            "payload": {
                "operations": {LAST: {
                    "label": "Spread", "operation": "feedbax.summarize",
                    "params": {"variable": "mean", "over": ["state_time"], "ddof": 1},
                    "inputs": {"dataset": {"input": "summary"}},
                }},
                "inputs": {"summary": {"kind": "dataset"}},
            },
        }
    definition["steps"] = {
        **({"later": {
            "kind": "analyze", "label": "Later", "base": {"document": "spread-analysis"},
            "inputs": {"summary": {"step": "analyze", "element": READER, "product": "summary"}},
        }} if later else {}),
        "analyze": definition["steps"]["analyze"],
        "baseline": {
            "label": "Baseline",
            "kind": "evaluate",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 17, "trial_policy": "paired", "variation": [],
                "trial_set": {"kind": "every_condition"}, "input_bindings": {"target_pos": "target_pos"},
            }}},
            "inputs": {
                "subject": {"kind": "initial_model", "source": {"document": "point-mass"}},
                "task": {"kind": "task", "source": {"document": "task"}},
            },
        },
    }
    if twin:
        definition["steps"]["twin"] = definition["steps"]["analyze"] | {"label": "Twin", "inputs": {"states": {"step": "twin-baseline"}}}
        baseline = definition["steps"]["baseline"]
        definition["steps"]["twin-baseline"] = baseline | {
            "label": "Twin baseline",
            "base": {"inline": baseline["base"]["inline"] | {"params": baseline["base"]["inline"]["params"] | {"seed": 18}}},
        }
    return definition


@pytest.fixture
def reader_fails(monkeypatch):
    """While the returned set holds ``True``, the reader fails after reading its input."""
    failing = {True}
    original = light_worker.run_operation

    def run_operation(operation, *args, **kwargs):
        result = original(operation, *args, **kwargs)
        if failing and operation.key == "feedbax.summarize":
            raise CannotRun("/inputs/dataset", "Failing on purpose.")
        return result

    monkeypatch.setattr(light_worker, "run_operation", run_operation)
    return failing


@dataclass
class Session:
    host: HostClient
    client: TestClient
    project: str
    store: ImmutableArtifactBlobProvider

    def submit(
        self, name: str, *, again_baseline: bool = False, steps: tuple[str, ...] = ("baseline", "analyze"),
    ) -> dict[str, dict]:
        """Run ``steps``, the Evaluate again if ``again_baseline``, and return each settled job by its request. A run
        reused when it was admitted has no job."""
        return self.settle(self.admit(name, again_baseline=again_baseline, steps=steps))

    def admit(
        self, name: str, *, again_baseline: bool = False, steps: tuple[str, ...] = ("baseline", "analyze"),
    ) -> dict:
        """Admit ``steps``, the Evaluate again if ``again_baseline``, and return the submission."""
        response = self.client.get(f"/api/projects/{self.project}")
        assert response.status_code == 200, response.text
        revision = response.json()["revision"]
        assert not whole_train_runs(self.client, self.project, revision)["window_map"]["problems"]
        keys = [RunKey("default", step, "default") for step in steps]
        state = self.client.app.state
        submission = admit_run_selection(
            state.project_plan.read(self.project, revision=revision, steps={(key.variant, key.step) for key in keys}),
            keys, state.project_folders, state.job_service, token=token(f"{self.project}-{name}"), named=keys,
            again=keys[:1] if again_baseline else (),
        )
        return submission.model_dump(mode="json")

    def edit(self, path: str, value: object) -> None:
        """Change the analysis document at ``path``."""
        revision = self.client.get(f"/api/projects/{self.project}").json()["revision"]
        response = self.client.patch(f"/api/projects/{self.project}", json={
            "revision": revision, "address": {"kind": "document", "id": "velocity-analysis"},
            "patches": [{"op": "replace", "path": path, "value": value}],
        })
        assert response.status_code == 200, response.text

    def succeeded(self) -> set[str]:
        return {job["id"] for job in self.host.jobs() if job["state"] == "succeeded"}

    def settle(self, submission: dict) -> dict[str, dict]:
        host = self.host
        jobs = {}
        for item in submission["items"]:
            if item["job_id"] is None:
                continue
            job = wait_until(lambda: (
                observed if (observed := job_row(host, item["job_id"])) and observed["outcome"] is not None else None
            ))
            jobs[job["request"]] = job
        return jobs

    def element(self, jobs: dict[str, dict], operation: str) -> dict:
        (job,) = (job for job in jobs.values() if job["data"]["label"].endswith(operation.capitalize()))
        return job

    def produced(self, job: dict) -> NotKeptProduct:
        view = SuccessView(self.store)
        ref = view.attempt_ref(job["id"])
        assert ref is not None
        ((product,),) = view.read_receipt(ref).products.values()
        assert isinstance(product, NotKeptProduct)
        return product

    def shown(self, operation: str) -> tuple[dict, list[dict]]:
        """The plan's row of the Analyze element ``operation``, and the plan's Problems."""
        revision = self.client.get(f"/api/projects/{self.project}").json()["revision"]
        window = whole_train_runs(self.client, self.project, revision)["window_map"]
        (request,) = (
            request for element in window["analysis_elements"] if element["name"] == operation
            for request in element["requests"]
        )
        return request, window["problems"]

    def again(self, name: str) -> dict[str, dict]:
        """Run the Analyze again, and return each settled job by its request."""
        response = self.client.post(f"/api/projects/{self.project}/train-runs", json={
            "revision": self.client.get(f"/api/projects/{self.project}").json()["revision"],
            "token": token(f"{self.project}-{name}"),
            "run_keys": [{"variant": "default", "step": "analyze", "row": "default"}], "again": True,
        })
        assert response.status_code == 202, response.text
        return self.settle(response.json())

    def held(self, product: NotKeptProduct) -> bool:
        """Whether the Host holds ``product`` for this session's Store: the shared Host may hold equal bytes for
        another test's."""
        path = self.host.root / "held" / artifact_custody.content_object_relative_path(product.recorded.sha256)
        held = self.host.jobs_snapshot(job_ids=["none"], held_store=self.store.store_id)["held"]
        return path.exists() and product.recorded.size in held["requests"].values()

    def in_store(self, product: NotKeptProduct) -> bool:
        return self.store.object_path(ContentObjectRef((product.recorded.sha256, product.recorded.size))).exists()


@contextmanager
def _session(
    tmp_path: Path, host: HostClient, monkeypatch, project: str = "held", *, producer_kept: bool = False,
    chain: bool = False, later: bool = False, twin: bool = False,
):
    """A Studio over a new project whose producer is not kept, unless ``producer_kept``."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    _save_project(
        ProjectFolderService(tmp_path), project, Project.model_validate(_definition(producer_kept, chain=chain, later=later, twin=twin)),
    )
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        yield Session(host, client, project, ImmutableArtifactBlobProvider(tmp_path / project / "results"))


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


def test_a_released_output_is_not_run_once_its_node_is_kept(inline_host, tmp_path, monkeypatch):
    with _session(tmp_path, inline_host, monkeypatch) as session:
        jobs = session.submit("first")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}
        assert not session.held(session.produced(session.element(jobs, PRODUCER)))
        shown, _ = session.shown(PRODUCER)
        assert shown["status"] == "succeeded" and shown["result"]["not_kept"] is True

        _save_project(ProjectFolderService(tmp_path), session.project, Project.model_validate(_definition(True)))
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
        result = original(*args, **kwargs)
        return result.inherit_coordinates(result, attrs={"made": made[0]})

    monkeypatch.setattr(light_worker, "run_operation", run_operation)

    def problems(session: Session) -> list[tuple[str, str | None]]:
        return [(problem["code"], problem["step"]) for problem in session.shown(PRODUCER)[1]]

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
                "revision": session.client.get(f"/api/projects/{session.project}").json()["revision"],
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
        assert not session.held(product) and not session.in_store(product)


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
        assert not session.held(product) and not session.in_store(product)

    assert product.recorded.sha256 == kept.content.sha256
    assert hashed[product.recorded.sha256] == writing


def _reads(reader: dict, producer: dict) -> bool:
    return producer["id"] in {edge["job_id"] for edge in reader["edges"]}


def test_a_new_reader_of_a_released_output_runs_its_producer_first(inline_host, tmp_path, monkeypatch):
    with _session(tmp_path, inline_host, monkeypatch) as session:
        first = session.element(session.submit("first"), PRODUCER)
        product = session.produced(first)
        assert not session.held(product)

        session.edit(f"/payload/operations/{READER}/params/ddof", 0)
        jobs = session.submit("second")

        producer, reader = session.element(jobs, PRODUCER), session.element(jobs, READER)
        assert (producer["state"], reader["state"]) == ("succeeded", "succeeded") and producer["id"] != first["id"]
        assert _reads(reader, producer)
        assert session.produced(producer).recorded == product.recorded
        assert not session.held(product) and not session.in_store(product)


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
        assert not any(session.held(product) for product in released)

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
    state = session.client.app.state
    revision = session.client.get(f"/api/projects/{session.project}").json()["revision"]
    admission = state.job_service.admit_plan(
        state.project_folders, state.project_plan.read(session.project, revision=revision, steps={("default", step)}).settled,
        run_keys=[RunKey("default", step, "default")], token=token(f"automatic-{step}"), automatic=True,
    )
    return session.settle(admission.model_dump(mode="json"))


@pytest.mark.parametrize("later", [False, True], ids=["same step", "another step"])
def test_an_automatic_reader_of_a_long_released_output_starts_nothing(inline_host, tmp_path, monkeypatch, later):
    """The released producer is blocked, its reader ends blocked on it, and nothing runs, whether the producer is a
    node of the reader's step or of another step admitted as its prerequisite."""
    producer_name, reader_name, step = (READER, LAST, "later") if later else (PRODUCER, READER, "analyze")
    with _session(tmp_path, inline_host, monkeypatch, later=later) as session:
        first = session.submit("first", steps=("baseline", "analyze", "later") if later else ("baseline", "analyze"))
        assert not session.held(session.produced(session.element(first, producer_name)))
        made = session.succeeded()

        jobs = _automatic_run(session, monkeypatch, session.element(first, reader_name)["request"], step)

        producer, reader = session.element(jobs, producer_name), session.element(jobs, reader_name)
        assert producer["outcome"]["error"]["code"] == "explicit_run_required"
        assert (reader["state"], reader["outcome"]["error"]["code"]) == ("blocked", "dependency_ended")
        assert session.succeeded() == made


def _held_store(tmp_path: Path) -> tuple[Store, HeldOutputs]:
    store = Store(tmp_path / "host.sqlite")
    return store, store.held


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
@pytest.mark.parametrize("reads", ["edge", "retained"])
def test_a_held_output_is_released_when_no_reader_needs_it(tmp_path, reader, later, dismissed, needed, reads):
    store, held = _held_store(tmp_path)

    def job(job_id: str, request: str, state: str, payload: dict | None = None) -> None:
        store.db.execute(
            "INSERT INTO jobs(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, "p", "store", request, json.dumps({"payload": payload or {}}), "light", "{}", state),
        )

    source = tmp_path / "scratch" / "object"
    source.parent.mkdir()
    source.write_bytes(b"held bytes")
    digest = "cd" * 32
    with store.db:
        job("producer", "analyze:p", "succeeded")
        held.install("store", "analyze:p", "producer", source, digest, len(b"held bytes"))
        if reader is not None:
            job("reader", "analyze:r", reader, {"retained": {"analyze:p": ["x", 1]}} if reads == "retained" else None)
            if reads == "edge":
                store.db.execute("INSERT INTO edges(job, parent, publication) VALUES ('reader', 'producer', '')")
        if later is not None:
            job("again", "analyze:r", later, {"retained": {"analyze:p": ["x", 1]}})
    if dismissed:
        store.record_put("activity/seen/reader", {"seen": True})

    released = held.release()
    assert (released == []) == needed
    assert held.held().keys() == ({("store", "analyze:p")} if needed else set())
    assert (held.root / artifact_custody.content_object_relative_path(digest)).exists() == needed
    assert source.exists()


def test_start_up_keeps_only_recorded_held_objects(tmp_path):
    store, held = _held_store(tmp_path)
    source = tmp_path / "object"
    source.write_bytes(b"recorded")
    with store.db:
        held.install("store", "analyze:kept", "job", source, "ef" * 32, len(b"recorded"))
        store.db.execute("INSERT INTO held_outputs VALUES ('store', 'analyze:lost', 'job', ?, 1)", ("01" * 32,))
    unrecorded = held.root / artifact_custody.content_object_relative_path("ab" * 32)
    unrecorded.parent.mkdir(parents=True)
    unrecorded.write_bytes(b"unrecorded")

    held.reconcile()

    assert held.held().keys() == {("store", "analyze:kept")}
    assert not unrecorded.exists()


@pytest.mark.real_process("A worker process is killed by SIGKILL, and the Host must delete its scratch.")
def test_a_killed_worker_leaves_no_scratch(private_host):
    job = run_job("killed", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
    admit(private_host, token("killed"), job)
    ended = wait_until(lambda: job_row(private_host, job.id, "interrupted"))
    assert ended["outcome"]["signal"] == signal.SIGKILL
    delivery = private_host.root / "deliveries" / job.id / str(ended["delivery"])
    assert delivery.is_dir() and not (delivery / "scratch").exists()


def test_a_reader_of_a_held_output_starts_before_a_producer_of_one(tmp_path):
    store, held = _held_store(tmp_path)

    def job(job_id: str, request: str, state: str = "queued", payload: dict | None = None) -> None:
        store.db.execute(
            "INSERT INTO jobs(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, "p", "store", request, json.dumps({"payload": payload or {}}), "light", "{}", state),
        )

    source = tmp_path / "object"
    source.write_bytes(b"held")
    with store.db:
        job("held", "analyze:held", "succeeded")
        held.install("store", "analyze:held", "held", source, "ab" * 32, len(b"held"))
        job("adds", "analyze:adds", payload={"keep": False})
        job("other", "analyze:other")
        job("reads", "analyze:reads")
        store.db.execute("INSERT INTO edges(job, parent, publication, satisfied) VALUES ('reads', 'held', '', 1)")
    store.policy(light=3)
    assert [row["id"] for row in store.ready()] == ["reads", "other", "adds"]
    store.policy(light=1)
    assert [row["id"] for row in store.ready()] == ["reads"]


def test_a_step_whose_outputs_not_kept_the_hosts_volume_cannot_take_is_refused_naming_both_volumes(
    inline_host, tmp_path, monkeypatch, reader_fails,
):
    """A failed reader leaves the producer's output held; the next run of the step counts it, and its own outputs not
    kept, on one volume with room for the held output but not for the step's runs too: the producer again, and the
    reader, which made nothing."""
    with _session(tmp_path, inline_host, monkeypatch) as session:
        jobs = session.submit("first")
        product = session.produced(session.element(jobs, PRODUCER))
        assert session.held(product) and product.recorded.size > 1000
        _free(monkeypatch, 2 * product.recorded.size - 1)
        response = session.client.post(f"/api/projects/{session.project}/train-runs", json={
            "revision": session.client.get(f"/api/projects/{session.project}").json()["revision"],
            "token": token("held-refused"), "again": True,
            "run_keys": [{"variant": "default", "step": "analyze", "row": "default"}],
        })
    assert response.status_code == 202, response.text
    items = {item["run_key"].rpartition("/")[2]: item for item in response.json()["items"] if "/elements/" in item["run_key"]}
    assert {name: item["disposition"] for name, item in items.items()} == {PRODUCER: "rejected", READER: "rejected"}
    reason = items[PRODUCER]["reason"]
    assert reason.startswith("cannot_run /keep: The runs would keep 0 B, and the Store's volume has "), reason
    assert "its volume has " in reason and "of it is held for runs that failed" in reason, reason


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


def test_a_kept_output_whose_request_changed_is_counted_at_its_runs_previous_size(inline_host, tmp_path, monkeypatch):
    with _session(tmp_path, inline_host, monkeypatch, producer_kept=True) as session:
        jobs = session.submit("first")
        view = SuccessView(session.store)
        ref = view.attempt_ref(session.element(jobs, PRODUCER)["id"])
        assert ref is not None
        ((product,),) = view.read_receipt(ref).products.values()
        size = product.recorded.size
        _aligned_at(session, 1)
        _free(monkeypatch, size - 1)
        disposition, reason = _dispositions(session.admit("changed"))[PRODUCER]
    assert disposition == "rejected" and reason.startswith("cannot_run /keep: The runs would keep "), reason


def test_an_evaluate_and_an_analyze_that_each_fit_but_not_together_are_not_both_admitted(
    inline_host, tmp_path, monkeypatch,
):
    """A first changed submission, on volumes with room, measures what the Evaluate and the Analyze each count; the
    second is admitted on a volume one byte short of their sum."""
    from feedbax import jobs as job_service

    taken: list[tuple[tuple[Path, int], ...]] = []
    take = job_service._VolumeSpace.take
    monkeypatch.setattr(job_service._VolumeSpace, "take", lambda self, *sizes: taken.append(sizes) or take(self, *sizes))
    with _session(tmp_path, inline_host, monkeypatch, producer_kept=True) as session:
        session.submit("first")
        _aligned_at(session, 1)
        session.settle(session.admit("measured", again_baseline=True))
        evaluate, analyze = (sum(size for _, size in sizes) for sizes in taken[-2:])
        assert evaluate > 0 and analyze > 0, taken
        _aligned_at(session, 2)
        _free(monkeypatch, evaluate + analyze - 1)
        dispositions = _dispositions(session.admit("together", again_baseline=True))
    assert dispositions["baseline"][0] != "rejected", dispositions
    assert dispositions[PRODUCER][0] == "rejected", dispositions
    assert "/keep: The runs would keep " in dispositions[PRODUCER][1], dispositions
