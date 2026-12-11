"""Managed Host qualification for delegated Evaluate stop and refusal."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest

from feedbax.contracts.jobs import StudioSavedEvaluationRead
from feedbax.host import live_evaluate_worker as live_evaluate
from feedbax.host.delivery import current_delivery
from feedbax.contracts.project import Project
from feedbax.jobs import JobService
from feedbax.training.validation_placement import ValidationBudget, ValidationQualification, validation_runtime
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.saved_project import save_project
from tests.support.host import job_row, restart, token, wait_until, stream_start
from tests.support.saved_update_series import definition
from tests.support.host import no_guards


def managed_jobs(host, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1)
    return JobService(host, new_application_registry_bundle())


def instrument(jobs, mode, tmp_path):
    worker = jobs._training_worker
    jobs._training_worker = replace(
        worker,
        env=worker.env | {
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
            "FEEDBAX_QUALIFICATION_MODE": mode,
            "FEEDBAX_QUALIFICATION_GATE": str(tmp_path),
        },
        preload=(*worker.preload, "tests.support.live_evaluate_qualification"),
    )


def admit(jobs, folders, project, definition):
    save_project(folders.root / project, definition)
    plan = folders.read_plan(project, revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    rows = {run.kind: run for run in plan.plan.runs}
    train, evaluate = rows["train"], rows["evaluate"]
    # This synthetic record only exercises dispatch. No application budget is installed.
    jobs._live_validation_qualifications[(train.request_id, evaluate.request_id)] = ValidationQualification(
        train_request=train.request_id, evaluate_request=evaluate.request_id,
        runtime=validation_runtime(asdict(jobs._training_worker)), evidence="test-only dispatch",
        budget=ValidationBudget(
            durable_point_p95_ms=1, steady_update_ms=10, max_point_ms=10, max_update_fraction=.2,
        ),
    )
    submission = jobs.admit_plan(folders, plan, run_keys=(train.key, evaluate.key), token=token(project))
    assert all(item.disposition == "admitted" for item in submission.items), submission
    return plan, tuple(item.job_id for item in submission.items)


def events(host, project, job_id, kind):
    cursor = stream_start(host)
    found = []
    while True:
        page = host.events(cursor, projects=(project,))
        found.extend(event["data"] for event in page["events"] if event["job_id"] == job_id and event["kind"] == kind)
        cursor = page["cursor"]
        if cursor == page["head"]:
            return found


def terminal(host, job_id, state):
    row = wait_until(lambda: (
        current if (current := job_row(host, job_id)) and current["outcome"] is not None else None
    ))
    assert row["state"] == state, row["outcome"]
    return row


def series_definition(updates):
    raw = definition([{"every": 2}])
    source = raw["steps"]["train"]["base"]["inline"]
    source["training_config"]["n_batches"] = updates
    return Project.model_validate(raw)


@pytest.mark.real_process(
    "A Train worker process must stop at a checkpoint on its stop file, keep its live Evaluate's prefix across a"
    " Host restart, and resume while that Evaluate is cancelled on its own."
)
def test_live_evaluate_train_stop_and_independent_cancellation(host, tmp_path, monkeypatch):
    jobs = managed_jobs(host, monkeypatch)
    instrument(jobs, "lifecycle", tmp_path)
    project = "live-lifecycle"
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    plan, (producer, evaluation) = admit(jobs, folders, project, series_definition(8))
    service = ProjectPlanService(folders, jobs)
    (row,) = service.read(project, revision=plan.revision).evaluations.values()
    read = StudioSavedEvaluationRead(revision=plan.revision, key=row.key, job_id=evaluation)

    def stop_signal(job_id, delivery):
        return host.root / "deliveries" / job_id / str(delivery) / "stop"

    try:
        wait_until(lambda: (tmp_path / "stop.reached").exists())
        assert job_row(host, evaluation)["data"]["placement"] == "live"
        assert jobs.stop([producer], "checkpoint")[0].job.status == "stopping"
        wait_until(lambda: stop_signal(producer, 1).exists())
    finally:
        (tmp_path / "stop.release").touch()
    stopped = terminal(host, producer, "stopped")
    assert stopped["checkpoint"]["completed_updates"] == 4
    assert stopped["stop_mode"] == "checkpoint"
    assert stopped["outcome"].get("signal") is None
    prefix = events(host, plan.project_id, evaluation, "evaluation_point")
    assert [point["checkpoint"]["completed_updates"] for point in prefix] == [2]
    assert job_row(host, evaluation, "queued")["edges"][0]["binding"] is None
    paused_curve = service.evaluation_objective(project, read)
    assert paused_curve.receipt is None and paused_curve.gaps == []
    assert paused_curve.lineage == [producer]
    assert [point.checkpoint.completed_updates for point in paused_curve.points] == [2]

    restart(host)
    assert events(host, plan.project_id, evaluation, "evaluation_point") == prefix
    assert service.evaluation_objective(project, read) == paused_curve
    resumed = jobs.resume(producer, token("resume"), guards=no_guards)
    try:
        wait_until(lambda: (tmp_path / "cancel.reached").exists())
        continued_curve = service.evaluation_objective(project, read)
        assert continued_curve.lineage == [producer, resumed.job_id]
        assert continued_curve.points == paused_curve.points
        assert continued_curve.gaps == []
        assert jobs.stop([evaluation], "force")[0].job.status == "stopped"
        wait_until(lambda: stop_signal(evaluation, 0).exists())
        assert not stop_signal(resumed.job_id, 1).exists()
    finally:
        (tmp_path / "cancel.release").touch()
    succeeded = terminal(host, resumed.job_id, "succeeded")
    assert succeeded["stop_mode"] is None
    assert succeeded["checkpoint"]["completed_updates"] == 8
    assert succeeded["request"] == stopped["request"]
    assert succeeded["continues"] == producer
    cancelled = terminal(host, evaluation, "stopped")
    assert cancelled["delivery"] == 0 and cancelled["outcome"].get("receipt") is None
    assert events(host, plan.project_id, evaluation, "evaluation_point") == prefix
    assert [row["producer_job_id"] for row in events(host, plan.project_id, evaluation, "evaluation_delegated")] == [
        producer, resumed.job_id,
    ]


def test_live_evaluate_refuses_tampered_assignment_without_failing_train(inline_host, tmp_path, monkeypatch):
    host = inline_host
    jobs = managed_jobs(host, monkeypatch)
    callback = live_evaluate.live_evaluation_callback

    def tampered(launch, events, **keywords):
        if (sidecar := current_delivery().live_evaluate) is not None:
            sidecar.path.write_bytes(sidecar.path.read_bytes() + b" ")
        return callback(launch, events, **keywords)

    monkeypatch.setattr(live_evaluate, "live_evaluation_callback", tampered)
    project = "changed-assignment"
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    plan, (producer, evaluation) = admit(jobs, folders, project, series_definition(2))
    failed = terminal(host, evaluation, "failed")
    assert failed["data"]["placement"] == "live"
    assert failed["delivery"] == 0 and failed["outcome"].get("receipt") is None
    assert failed["outcome"]["error"]["code"] == "live_evaluation_protocol"
    assert events(host, plan.project_id, evaluation, "evaluation_point") == []
    succeeded = terminal(host, producer, "succeeded")
    assert succeeded["checkpoint"]["completed_updates"] == 2
    assert succeeded["outcome"].get("receipt") is not None
