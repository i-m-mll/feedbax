"""Normal saved admission owns live products across an interrupted Train delivery."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import signal

import pytest

from feedbax.feeds import Cursor
from feedbax.host.protocol import EVALUATE_ENTRYPOINT, TRAINING_ENTRYPOINT
from feedbax.contracts.computation_validity import EvaluatePrefix
from feedbax.contracts.jobs import StudioSavedEvaluationRead
from feedbax.contracts.live_evaluate import LiveEvaluationObservation, ScoredEvaluationPoint
from feedbax.contracts.project import Project
from feedbax.contracts.refusal import JobMissing, Refused
from feedbax.jobs import JobConflict, JobService
from feedbax.persistence.array_container import ArrayContainerReader
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evidence import read_result_evidence
from feedbax.training.validation_placement import ValidationBudget, ValidationQualification, validation_runtime
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.managed_train_fixture import managed_train_payload
from tests.support.saved_project import save_project
from tests.support.host import job_row, restart, token, wait_until, stream_start
from tests.support.saved_update_series import definition
from tests.support.host import no_guards


@pytest.mark.real_process(
    "A Train worker process killed mid-delivery must leave its live Evaluate's scored prefix to replay after a"
    " Host restart, and the resumed Train must backfill the interrupted checkpoint."
)
def test_live_evaluate_replays_prefix_and_backfills_exact_interrupted_checkpoint(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    raw = definition([{"every": 2}])
    train = raw["steps"]["train"]["base"]["inline"]
    train["training_config"]["n_batches"] = 8
    raw["steps"]["other"] = deepcopy(raw["steps"]["baseline"])
    raw["steps"]["other"]["base"]["inline"]["params"]["seed"] += 1
    project = "delegated-evaluate"
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / project, Project.model_validate(raw))
    plan = folders.read_plan(project, revision=None)
    assert not plan.plan.diagnostics
    rows = {run.key.step: run for run in plan.plan.runs}
    budget = ValidationBudget(durable_point_p95_ms=3, steady_update_ms=20, max_point_ms=10, max_update_fraction=.1)
    jobs = JobService(host, new_application_registry_bundle())
    host.policy(compute=1)
    (tmp_path / "stop_at_publication.py").write_text("""
import os
from pathlib import Path
import threading

from feedbax.host.training_worker import _Events

original = _Events.append

def append(self, kind, data, **kwargs):
    original(self, kind, data, **kwargs)
    if kind == "evaluation_point":
        original(self, kind, data, **kwargs)
    if kind != "publication" or data.get("key") != "checkpoint:6":
        return
    signal = Path(os.environ["CUT_MARKER"])
    signal.touch()
    threading.Event().wait()

_Events.append = append
""")
    jobs._training_worker = replace(
        jobs._training_worker,
        env=jobs._training_worker.env | {
            "PYTHONPATH": f"{tmp_path}:{Path.cwd()}",
            "CUT_MARKER": str(tmp_path / "before-point"),
        },
        preload=(*jobs._training_worker.preload, "stop_at_publication"),
    )
    jobs._live_validation_qualifications = {
        (rows["train"].request_id, rows[step].request_id): ValidationQualification(
            train_request=rows["train"].request_id, evaluate_request=rows[step].request_id,
            runtime=validation_runtime(asdict(jobs._training_worker)), budget=budget,
            evidence="synthetic lifecycle qualification",
        )
        for step in ("baseline", "other")
    }
    run_keys = tuple(rows[step].key for step in ("train", "baseline", "other"))
    admission = jobs.admit_plan(folders, plan, run_keys=run_keys, token=token("joint"))
    assert all(item.disposition == "admitted" for item in admission.items), admission
    attempts = {json.loads(item.run_key)[1]: item.job_id for item in admission.items}
    producer, evaluation, ordinary = (attempts[step] for step in ("train", "baseline", "other"))

    def points(job_id):
        return [
            event["data"] for event in host.events(stream_start(host), projects=(plan.project_id,))["events"]
            if event["job_id"] == job_id and event["kind"] == "evaluation_point"
        ]

    wait_until(lambda: (tmp_path / "before-point").exists())
    prefix = wait_until(lambda: found if len(found := points(evaluation)) == 2 else None)
    assert [point["checkpoint"]["completed_updates"] for point in prefix] == [2, 4]
    service = ProjectPlanService(folders, jobs)

    def saved_attempt(step="baseline"):
        return service.read(project, revision=plan.revision).evaluations[rows[step].key].checkpoint_attempt

    attempt = saved_attempt()
    assert attempt.job_id == evaluation
    assert attempt.placement.location == "live"
    assert attempt.pending.producer_job_id == producer
    assert attempt.pending.next_update == 6
    key = service.read(project, revision=plan.revision).evaluations[rows["baseline"].key].key
    read = StudioSavedEvaluationRead(revision=plan.revision, key=key, job_id=evaluation)
    with monkeypatch.context() as probe:
        verify = ArrayContainerReader.read_tensor
        checked = set()

        def selected_tensor(reader, name):
            assert name in {"update", "condition", "trial"} or name.startswith("objective/")
            checked.add(name)
            return verify(reader, name)

        probe.setattr(ArrayContainerReader, "read_tensor", selected_tensor)
        active_curve = service.evaluation_objective(project, read)
    assert active_curve.receipt is None and active_curve.lineage == [producer]
    assert active_curve.requested == [2, 4, 6, 8] and active_curve.gaps == []
    assert tuple(active_curve.trials) == rows["baseline"].evaluation_trials
    assert [point.checkpoint.completed_updates for point in active_curve.points] == [2, 4]
    assert [point.total for point in active_curve.points] == [point["result"]["total"] for point in prefix]
    assert {"objective/total", "objective/terms/effort", "objective/coverage/effort"} <= checked
    with pytest.raises(Refused) as missing:
        service.evaluation_objective(project, read.model_copy(update={"job_id": ordinary}))
    assert isinstance(missing.value.refusals[0], JobMissing)

    store = ImmutableArtifactBlobProvider(plan.store_path)
    evidence = jobs.read_evaluation_objective_attempt(
        project=plan.project_id, store=plan.store_path, job_id=evaluation, request_id=rows["baseline"].request_id,
    )
    assert isinstance(evidence, LiveEvaluationObservation)
    selected = evidence.points[0]
    point = selected.point
    assert isinstance(point.result, ScoredEvaluationPoint)
    for field in ("model", "task", "model_tree"):
        wrong_member = point.result.member.model_copy(update={field: "f" * 64})
        wrong_point = selected.model_copy(update={"point": point.model_copy(update={
            "result": point.result.model_copy(update={"member": wrong_member}),
        })})
        with monkeypatch.context() as probe:
            probe.setattr(jobs, "read_evaluation_objective_attempt", lambda **_: evidence.model_copy(update={
                "points": (wrong_point, *evidence.points[1:]),
            }))
            with pytest.raises(JobConflict):
                service.evaluation_objective(project, read)
    states = point.result.states
    path = store.object_path(states.object_ref)
    raw_dataset = path.read_bytes()
    header_end = 8 + int.from_bytes(raw_dataset[:8], "little")
    begin, _ = json.loads(raw_dataset[8:header_end])["objective/total"]["data_offsets"]
    offset = header_end + begin
    path.chmod(0o644)
    try:
        path.write_bytes(raw_dataset[:offset] + bytes([raw_dataset[offset] ^ 1]) + raw_dataset[offset + 1:])
        with pytest.raises(JobConflict):
            service.evaluation_objective(project, read)
    finally:
        path.write_bytes(raw_dataset)
        path.chmod(0o444)
    assert [point.model_dump(mode="json") for point in attempt.points] == [
        {
            "job_id": producer,
            "request_id": rows["train"].request_id,
            "completed_updates": point["checkpoint"]["completed_updates"],
            "publication_cursor": point["publication_cursor"],
            "transaction_root_sha256": point["checkpoint"]["transaction_root_sha256"],
            "status": "scored",
        }
        for point in prefix
    ]
    ordinary_attempt = saved_attempt("other")
    assert ordinary_attempt.placement.model_dump(mode="json") == {
        "location": "ordinary", "reason": "driver_occupied",
    }
    assert not ordinary_attempt.points
    last_point_cursor = max(
        event["cursor"] for event in host.events(stream_start(host), projects=(plan.project_id,))["events"]
        if event["job_id"] == evaluation and event["kind"] == "evaluation_point"
    )
    activity = jobs.events(
        after=Cursor(host.ping()["stream_id"], last_point_cursor - 1), projects=(plan.project_id,), wait=0, machine=True,
    )
    assert any(
        event.cursor == last_point_cursor and event.job_id == evaluation
        and event.kind == "activity" and event.activity is not None and not event.data
        for event in activity.events
    )
    assert job_row(host, evaluation)["data"]["placement"] == "live"
    assert job_row(host, ordinary)["data"]["placement_detail"]["reason"] == "driver_occupied"
    assert {item.job_id: item.placement for item in jobs.jobs(project=plan.project_id).jobs}[evaluation] == "live"
    running = job_row(host, producer)
    assert running["request"] == rows["train"].request_id
    os.killpg(running["worker_pid"], signal.SIGKILL)
    interrupted = wait_until(lambda: job_row(host, producer, "interrupted"))
    assert interrupted["checkpoint"]["completed_updates"] == 6
    restart(host)
    assert points(evaluation) == prefix
    assert job_row(host, evaluation, "queued") is not None
    restarted = saved_attempt()
    assert restarted.pending.state == "resumable"
    assert restarted.pending.recovery_update == 6
    assert restarted.pending.next_update == 8
    assert restarted.points == attempt.points
    assert service.evaluation_objective(project, read) == active_curve
    assert jobs.admit_plan(folders, plan, run_keys=run_keys, token=token("joint")) == admission

    resumed = jobs.resume(producer, token("exact-resume"), guards=no_guards)
    wait_until(lambda: job_row(host, resumed.job_id, "succeeded"))
    result = wait_until(lambda: job_row(host, evaluation, "succeeded"))
    wait_until(lambda: job_row(host, ordinary, "succeeded"))
    bound = result["edges"][0]["binding"]
    assert bound["checkpoint_selection"]["lineage"] == [producer, resumed.job_id]
    assert [point["checkpoint"]["completed_updates"] for point in points(evaluation)] == [2, 4, 8]
    assert bound["live_evaluation_points"] == points(evaluation)
    assert points(ordinary) == []

    delegated = [
        event["data"] for event in host.events(stream_start(host), projects=(plan.project_id,))["events"]
        if event["job_id"] == evaluation and event["kind"] == "evaluation_delegated"
    ]
    assert [entry["producer_job_id"] for entry in delegated] == [producer, resumed.job_id]

    live = jobs.read_evaluation_result(store=plan.store_path, job_id=evaluation)
    assert live._manifest().metadata["placement"] == "live"
    retained_curve = service.evaluation_objective(project, read)
    assert retained_curve.receipt == live.receipt
    assert retained_curve.lineage == [producer, resumed.job_id]
    assert retained_curve.points[:2] == active_curve.points
    assert [point.checkpoint.completed_updates for point in retained_curve.points] == [2, 4, 6, 8]
    with live.open_states() as dataset:
        assert dataset.data("update").tolist() == [2, 4, 6, 8]
    (late,) = jobs.admit_plan(
        folders, plan, run_keys=(rows["baseline"].key,), token=token("late"), again=(rows["baseline"].key,),
    ).items
    wait_until(lambda: job_row(host, late.job_id, "succeeded"))
    ordinary_result = jobs.read_evaluation_result(store=plan.store_path, job_id=late.job_id)
    assert job_row(host, late.job_id)["data"]["placement_detail"]["reason"] == "late"
    assert ordinary_result._manifest().metadata["placement"] == "ordinary"
    assert ordinary_result._manifest().artifacts[0].sha256 == live._manifest().artifacts[0].sha256
    assert job_row(host, late.job_id)["request"] == result["request"] == rows["baseline"].request_id
    view = SuccessView(ImmutableArtifactBlobProvider(plan.store_path))
    first, second = view.read_attempt(evaluation), view.read_attempt(late.job_id)
    assert first.receipt.effective == second.receipt.effective
    assert first.receipt.products == second.receipt.products
    assert first.receipt.evaluation_manifest != second.receipt.evaluation_manifest
    assert second.receipt.supersedes == first.ref
    first_evidence = read_result_evidence(store, first.receipt)
    second_evidence = read_result_evidence(store, second.receipt)
    assert first_evidence is not None and second_evidence is not None
    prefix = first_evidence.trace.computation.prefix
    assert isinstance(prefix, EvaluatePrefix)
    assert [output.slot for output in prefix.outputs] == [f"/{update}/block/trial:0-28" for update in (2, 4, 6, 8)]
    assert second_evidence.trace.computation.prefix == prefix
    accepted_points = points(evaluation)
    assert [ref.model_dump(mode="json") for ref in first_evidence.trace.prefixes] == [
        point["result"]["evidence"] for point in accepted_points
    ]
    assert second_evidence.trace.prefixes == ()
    from feedbax.contracts.live_evaluate import BoundLiveEvaluationPoint
    from feedbax.contracts.receipt_validity import ResultReplay
    from feedbax.persistence.content_retention import require_active_root
    from feedbax.persistence.live_evaluate import read_live_evaluation_evidence
    from feedbax.host.evaluate_worker import check_evaluate
    from feedbax.persistence.evidence import StagedEvidenceMissing, read_staged_evidence

    for raw in accepted_points:
        accepted = BoundLiveEvaluationPoint.model_validate(raw)
        assert isinstance(accepted.result, ScoredEvaluationPoint)
        with pytest.raises(StagedEvidenceMissing):
            read_staged_evidence(store, evaluation, accepted.result.evidence, scope=accepted.root_id)
        previous_view = require_active_root(store, accepted.root_id)
        adopted = read_live_evaluation_evidence(store, accepted, active_root=previous_view)
        assert adopted.attempt == evaluation

    checked = check_evaluate(ResultReplay(
        store_root=plan.store_path,
        request_id=rows["baseline"].request_id, receipt=first.ref, checks=("code", "environment"),
    ))
    assert checked.code is not None and checked.code.outcome == "equal"
    assert checked.environment is not None and checked.environment.outcome == "unavailable"


def test_lost_pinned_continuation_does_not_wait_for_a_sibling(tmp_path, monkeypatch):
    from feedbax.persistence.checkpoint_selection import CheckpointSelection
    from feedbax.host.live_evaluate import choose_evaluation
    from feedbax.host.store import Store, dump

    store = Store(tmp_path / "host.sqlite")
    checkpoint = {"completed_updates": 2}
    train = {"spec": managed_train_payload(batches=4)}
    parent_launch = {"payload": train, "warm_entrypoint": TRAINING_ENTRYPOINT}
    resume_launch = parent_launch | {"payload": train | {"resume": checkpoint}}
    selector = {"kind": "update_series", "updates": [4]}
    evaluate_launch = {
        "payload": {"canonical_request": {"checkpoint": {"select": selector}}},
        "warm_entrypoint": EVALUATE_ENTRYPOINT,
    }
    with store.db:
        for job, request, launch, state, parent, pointer in (
            ("parent", "train:request", parent_launch, "interrupted", None, checkpoint),
            ("resumed", "train:request", resume_launch, "failed", "parent", None),
            ("sibling", "train:request", resume_launch, "queued", "parent", None),
            ("evaluate", "evaluate:request", evaluate_launch, "queued", None, None),
        ):
            store.db.execute(
                """INSERT INTO jobs(id,project,request,launch,slot,data,state,continues,checkpoint,delivery)
                   VALUES (?, 'project', ?, ?, 'compute', ?, ?, ?, ?, ?)""",
                (job, request, dump(launch), dump({"placement": "live"} if job == "evaluate" else {}),
                 state, parent, dump(pointer) if pointer else None, int(state != "queued")),
            )
        store.db.execute("INSERT INTO edges(job,parent,publication,authenticated_completion) VALUES ('evaluate','parent','',1)")
        store.db.executemany("INSERT INTO live_evaluations VALUES ('evaluate',?,1)", [("parent",), ("resumed",)])

    assert choose_evaluation(store.db, store.get("sibling")) is None

    def closure(attempt, path):
        return {"kind": "recovery", "product": {"checkpoint": checkpoint}} if attempt["id"] == "parent" else None

    monkeypatch.setattr(store, "_series_closure", closure)
    store.resolve_completions()
    attempt = store.get("evaluate")
    assert attempt["state"] == "interrupted"
    assert json.loads(attempt["outcome"])["error"]["code"] == "input_unavailable"

    with store.db:
        store.db.execute("UPDATE jobs SET checkpoint=? WHERE id='resumed'", (dump(checkpoint),))
    selection = CheckpointSelection((4,), requires_catalog=False, allows_gaps=True)
    assert store._completion_candidate("parent", selection, observe=True).pending is None
    assert store._completion_candidate("parent", selection, tip="resumed", observe=True).pending == {
        "producer_job_id": "resumed",
        "producer_request_id": "train:request",
        "state": "resumable",
        "next_update": 4,
        "recovery_update": 2,
    }


def test_native_evaluate_refuses_a_completed_train_with_an_old_binding(tmp_path):
    from hashlib import sha256
    import sys

    from feedbax.host.protocol import Edge, Job, Launch
    from feedbax.host.records import AdmissionItem
    from feedbax.host.store import Store, dump

    store = Store(tmp_path / "host.sqlite")
    root = tmp_path / "results"
    project = "folder-handle"
    train_request = f"train:{'1' * 64}"
    evaluate_request = f"evaluate:{'2' * 64}"
    train_label = "Reference network"
    old_binding = {
        "project_id": project,
        "request_id": train_request,
        "canonical_request": {"request": ["3" * 64, 100], "documents": []},
    }
    binding_path = root / "checkpoints" / "train" / "binding.json"
    binding_path.parent.mkdir(parents=True)
    raw = json.dumps(old_binding).encode()
    binding_path.write_bytes(raw)
    manifest_root = str(root)
    train = Job("train", project, train_request, Launch(
        (sys.executable,), warm_entrypoint=TRAINING_ENTRYPOINT,
        payload={
            "project_id": project, "request_id": train_request, "manifest_root": manifest_root,
            "canonical_request": old_binding["canonical_request"],
        },
    ), data={"label": train_label, "manifest_root": manifest_root})
    store.admit("admit-train", [AdmissionItem("train", train).to_payload()], {})
    with store.db:
        store.db.execute(
            "UPDATE jobs SET state='succeeded', outcome=? WHERE id=?",
            (dump({"completion": {"binding_sha256": sha256(raw).hexdigest()}}), train.id),
        )
    evaluate = Job("evaluate", project, evaluate_request, Launch(
        (sys.executable,), warm_entrypoint=EVALUATE_ENTRYPOINT,
        payload={
            "project_id": project, "request_id": evaluate_request, "manifest_root": manifest_root,
            "canonical_request": {"checkpoint": {
                "request_id": train_request, "role": "checkpoint", "select": {"kind": "batch", "batch": 1},
            }},
        },
    ), edges=(Edge(train.id, authenticated_completion=True),))

    (result,) = store.admit(
        "admit-evaluation", [{"run_key": "evaluate", "job": asdict(evaluate)}], {}, allow_completion=True,
    )["items"]

    assert result["disposition"] == "rejected"
    path, _, detail = result["reason"].partition(": ")
    assert path == "/inputs/subject"
    assert train_label in detail
    assert store.get(evaluate.id) is None
