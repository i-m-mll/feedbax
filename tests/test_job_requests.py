"""A job answers each of its requests: its result states an outcome for each, which the Host records apart."""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import Product
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec
from feedbax.dataset import Dataset, Variable
from feedbax.host import light_worker, memory
from feedbax.host.delivery import Delivery, Pinned, delivering
from feedbax.host.io import read_worker_result
from feedbax.host.light_jobs import AdmittedDeclaration, LightDelivery, LightOperation
from feedbax.host.source_roster import SourceRoster
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.evidence import read_result_evidence
from feedbax.persistence.liveness import Days
from feedbax.persistence.retirement import apply_retirement, plan_retirement, select_attempts
from feedbax.persistence.store_check import check_store

from feedbax.contracts.project import Project
from feedbax.host.protocol import LIGHT_ENTRYPOINT
from feedbax.host.store import Store
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.host import job_row, run_rows, token, wait_until
from tests.support.saved_project import save_project
from tests.support.saved_update_series import definition

ANSWERED, REFUSED = "analyze:" + "a" * 64, "analyze:" + "b" * 64
REFUSAL = {"code": "cannot_run", "at": {"path": "/steps/b/source"}, "detail": "No such source."}


def test_a_job_of_two_requests_records_the_answer_of_one_when_the_other_fails(tmp_path):
    """Caught: a job whose one request fails drops the receipt its other request published, or reads as succeeded."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    receipt = store.store_object(b"the receipt of the answered request")
    host = Store(tmp_path / "host.sqlite")
    with host.db:
        host.insert_queued({
            "id": "job", "project": "p", "store_id": store.read_store_id(), "slot": "light", "data": {},
            "requests": {ANSWERED: "kept", REFUSED: "kept"},
            "launch": {"warm_entrypoint": LIGHT_ENTRYPOINT, "payload": {"manifest_root": str(store.root)}},
        }, None)
        host.db.execute("UPDATE jobs SET state='running', delivery=1, bound_inputs_sha256='bound' WHERE id='job'")
        host.ingest(host.get("job"), "terminal", {
            "outcome": "failed", "error": REFUSAL, "bound_inputs_sha256": "bound",
            "requests": {ANSWERED: {"receipt": receipt.model_dump(mode="json")}, REFUSED: {"error": REFUSAL}},
        })
    answers = {
        row["request"]: (row["state"], row["answer"])
        for row in host.jobs(project="p", request=None, job_id=None, include_launch=False)
    }
    assert answers == {
        ANSWERED: ("failed", {"receipt": receipt.model_dump(mode="json")}),
        REFUSED: ("failed", {"error": REFUSAL}),
    }
    assert store.object_path(receipt).read_bytes() == b"the receipt of the answered request"


KILL_AT_RESULT = """
import os
import signal

from feedbax.host.training_worker import _Events

result = _Events.result


def killed(self, outcome):
    if outcome.outcome == "succeeded" and outcome.published is not None:
        os.killpg(os.getpgid(0), signal.SIGKILL)
    return result(self, outcome)


_Events.result = killed
"""


@pytest.mark.real_process(
    "An Evaluate's worker group must die by SIGKILL after its receipt is in the Store and before it reports, and the"
    " Host must see the group gone with no report."
)
def test_an_evaluate_killed_after_publishing_ends_lost_and_the_next_run_reuses_its_receipt(host, tmp_path, monkeypatch):
    """Caught: a result in the Store whose worker died before reporting is computed again by the next Run, or the
    job that made it reads as anything but lost."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    raw = definition("last")
    del raw["steps"]["train"]["base"]["inline"]["training_config"]["checkpoints"]
    jobs = JobService(host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "killed", Project.model_validate(raw))
    plan = folders.read_plan("killed", revision=None)
    runs = {run.kind: run for run in plan.plan.runs}
    run_rows(jobs, folders, plan, (runs["train"].key,))
    (tmp_path / "kill_at_result.py").write_text(KILL_AT_RESULT)
    jobs._evaluation_worker = replace(
        jobs._evaluation_worker,
        env=jobs._evaluation_worker.env | {"PYTHONPATH": os.pathsep.join((str(tmp_path), str(Path.cwd())))},
        preload=(*jobs._evaluation_worker.preload, "kill_at_result"),
    )
    (evaluate,) = jobs.admit_plan(folders, plan, run_keys=(runs["evaluate"].key,), token=token("killed")).items
    assert evaluate.disposition == "admitted"
    lost = wait_until(lambda: job_row(host, evaluate.job_id, "interrupted"))
    assert lost["outcome"]["error"]["code"] == "worker_lost"
    published = SuccessView(ImmutableArtifactBlobProvider(plan.store_path)).read_attempt(evaluate.job_id)
    assert published is not None
    (again,) = jobs.admit_plan(folders, plan, run_keys=(runs["evaluate"].key,), token=token("again")).items
    assert again.disposition == "reused", again
    assert SuccessView(ImmutableArtifactBlobProvider(plan.store_path)).authored(runs["evaluate"].request_id) == published


def _light_job(host: Store, store: ImmutableArtifactBlobProvider, job: str, requests: dict[str, str]) -> None:
    host.insert_queued({
        "id": job, "project": "p", "store_id": store.read_store_id(), "slot": "light", "data": {}, "requests": requests,
        "launch": {"warm_entrypoint": LIGHT_ENTRYPOINT, "payload": {"manifest_root": str(store.root)}},
    }, None)


def test_a_failed_request_blocks_only_its_own_readers(tmp_path):
    """Caught: the reader of a request its job answered blocked because another request of that job failed, or the
    reader of the failed one run, or blocked naming the job instead of the request it waited for."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    receipt = store.store_object(b"the receipt of the answered request")
    host = Store(tmp_path / "host.sqlite")
    with host.db:
        _light_job(host, store, "job", {ANSWERED: "kept", REFUSED: "kept"})
        for reader, request in (("reads-answered", ANSWERED), ("reads-refused", REFUSED)):
            _light_job(host, store, reader, {f"render:{reader}": "kept"})
            host.db.execute("INSERT INTO edges(job, parent, request, publication) VALUES (?, 'job', ?, '')", (reader, request))
        host.db.execute("UPDATE jobs SET state='running', delivery=1, bound_inputs_sha256='bound' WHERE id='job'")
        host.ingest(host.get("job"), "terminal", {
            "outcome": "failed", "error": REFUSAL, "bound_inputs_sha256": "bound",
            "requests": {ANSWERED: {"receipt": receipt.model_dump(mode="json")}, REFUSED: {"error": REFUSAL}},
        })
    answered, refused = (host.get(reader) for reader in ("reads-answered", "reads-refused"))
    assert (answered["state"], answered["unsatisfied_edges"]) == ("queued", 0)
    assert refused["state"] == "blocked"
    assert json.loads(refused["outcome"])["error"] == {"code": "dependency_ended", "prerequisite": REFUSED}


def test_a_job_answers_each_of_several_requests_under_an_attempt_of_its_own(tmp_path):
    """Caught: the requests of one job sharing an attempt, which the Store refuses for a second receipt, or a job of
    one request known by an attempt other than its own id, which every existing receipt names."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    host = Store(tmp_path / "host.sqlite")
    with host.db:
        _light_job(host, store, "one", {ANSWERED: "kept"})
        _light_job(host, store, "two", {ANSWERED.replace("a", "c"): "kept", REFUSED: "kept"})
    assert [row["attempt"] for row in host.requests("one").values()] == ["one"]
    attempts = [row["attempt"] for row in host.requests("two").values()]
    assert len(set(attempts)) == 2 and "two" not in attempts


def _summarize(store: ImmutableArtifactBlobProvider, source: ProductRef, over: list[str]):
    settings = light_worker.operation_application().operations.resolve("feedbax.summarize").value.parameter_model
    params = settings.model_validate({"variable": "speed", "over": over, "ddof": 1}).model_dump(mode="json")
    return store_request(store, encode_request(
        AnalysisRequestSpec(analysis_type="feedbax.summarize", params=params),
        {"dataset": (InputMember(reference=source),)},
    ))


def test_a_job_of_two_kept_requests_publishes_each_and_one_retires_alone(tmp_path, monkeypatch):
    """Caught: a second kept request of a job refused by the Store, its receipt naming the first's attempt or
    evidence, the retirement of one taking the other with it, or the Host reading a receipt from its job's outcome."""
    from feedbax.validity.recording import WorkerRecorder

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    rng = np.random.default_rng(0)
    dataset = Dataset.from_arrays(
        {"speed": Variable(rng.normal(size=(2, 3, 5)), ("replicate", "trial", "time"), units="m/s")},
        coords={"replicate": Variable(np.asarray(["r0", "r1"]), ("replicate",))}, schema_id="tests.speed",
    )
    stored = publish_dataset(store, dataset)
    producer = store_request(store, encode_request(AnalysisRequestSpec(analysis_type="fixture.source"), {}))
    source = SuccessView(store).publish(producer, attempt="source", products={"speed": (Product(
        name="speed", content=stored.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": stored.descriptor_sha256},
    ),)})
    reference = ProductRef(request_id=producer.id, role="speed")
    requests = [_summarize(store, reference, over) for over in (["trial"], ["replicate", "trial"])]
    declaration = AdmittedDeclaration.of(light_worker.operation_application().operations.resolve("feedbax.summarize"))
    delivery = LightDelivery(project_id="p", manifest_root=store.root, operations=tuple(
        LightOperation(request=request, declaration=declaration, produces=dict.fromkeys(declaration.definition.outputs, True))
        for request in requests
    ))
    host = Store(tmp_path / "host.sqlite")
    with host.db:
        _light_job(host, store, "job", {request.id: "kept" for request in requests})
    attempts = {request: row["attempt"] for request, row in host.requests("job").items()}

    files = tmp_path / "delivery"
    files.mkdir()
    (files / "delivery.json").write_text(delivery.model_dump_json())
    bound = json.dumps({"kind": "light", "model": None, "origins": {producer.id: source.ref.model_dump(mode="json")}}).encode()
    (files / "bound.json").write_bytes(bound)
    (files / "events.jsonl").touch()
    (files / "scratch").mkdir()
    delivered = Delivery(
        job_id="job", input=files / "delivery.json", event_log=files / "events.jsonl", stop_file=files / "stop",
        scratch=files / "scratch", log=files / "log", frame=files / "frame.json",
        bound_inputs=Pinned(files / "bound.json", sha256(bound).hexdigest()),
        requests={request: {"custody": "kept", "attempt": attempt} for request, attempt in attempts.items()},
    )
    monkeypatch.setattr(memory, "claim", lambda need, least, **_: memory.Grant(need))
    with SourceRoster(3, "test light source") as roster:
        roster.enable()
        recorder = WorkerRecorder(roster, boot_ns=time.time_ns())
        with recorder.monitor():
            (tmp_path / "project").mkdir()
            recorder.bind_project(tmp_path / "project", environment_root=None)
            with recorder.delivery("job", store.root, files / "scratch"), delivering(delivered):
                assert light_worker.main([]) == 0
    result = read_worker_result(files / "events.jsonl")
    assert result is not None and "receipt" not in result

    with host.db:
        host.db.execute(
            "UPDATE jobs SET state='running', delivery=1, bound_inputs_sha256=? WHERE id='job'", (sha256(bound).hexdigest(),),
        )
        host.ingest(host.get("job"), "terminal", result)
    rows = {row["request"]: row for row in host.jobs(project="p", request=None, job_id="job", include_launch=False)}
    assert {row["state"] for row in rows.values()} == {"succeeded"}
    assert all("receipt" not in row["outcome"] for row in rows.values())
    view = SuccessView(store)
    evidence = {}
    for request, attempt in attempts.items():
        success = view.read_receipt(ContentObjectRef.model_validate(rows[request]["answer"]["receipt"]))
        assert (success.attempt, success.request.id) == (attempt, request)
        assert success.evidence is not None and read_result_evidence(store, success).attempt == attempt
        evidence[request] = success.evidence
    first, second = (attempts[request.id] for request in requests)

    planned = plan_retirement(store, select_attempts(store, attempts=[first], selectors=("test",)))
    assert planned.refusals == ()
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    after = SuccessView(store)
    assert after.read_attempt(first) is None and after.read_attempt(second) is not None
    assert check_store(store, attempt=second).findings == ()
    assert host.get("job") is not None and set(host.requests("job")) == set(attempts)
