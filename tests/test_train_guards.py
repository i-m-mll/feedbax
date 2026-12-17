"""A Train's guards and its Run Until: how an attempt runs, never what it computes."""

import json

import numpy as np
import pytest
from feedbax.contracts.studio_project import StudioProjectCreateFiles
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.contracts.train_guard import Guard
from feedbax.job_requests import JobConflict
from feedbax.jobs import JobService, resumed_run
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
from feedbax.persistence.train_job import attempt_start
from feedbax.persistence.method_checkpoint import read_method_checkpoint_manifest
from feedbax.persistence.train_metrics import metric_segments, read_metric_prefix, train_metrics_ref
from feedbax.planner.project_plan import RunKey
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import saved_step_guards
from tests.support.host import job_row, resume, token, wait_until
from tests.support.managed_train_fixture import managed_evaluation_step, managed_stored_train_payload
from tests.support.application_registry import application_registries

_UPDATES = 12
_TRAIN = RunKey("default", "train", "default")
_EVALUATE = RunKey("default", "evaluate", "default")


def _folders(tmp_path, name):
    registries = application_registries()
    return ProjectFolderService(tmp_path / name, registries)


def _saved(folders, guards=(), *, name="guarded", evaluate=False):
    snapshot = folders.new(name).snapshot
    step = {"label": "Train", "kind": "train", "base": {"inline": managed_stored_train_payload(batches=_UPDATES)}}
    if guards:
        step["guards"] = list(guards)
    files = [{"kind": "step", "id": "train", "step": step}]
    if evaluate:
        files.append({"kind": "step", "id": "evaluate", "step": managed_evaluation_step("train")})
    snapshot = folders.create_files(snapshot.project_id, StudioProjectCreateFiles.model_validate({
        "revision": snapshot.revision, "files": files,
    }))
    return folders.read_plan(snapshot.project_id, revision=snapshot.revision)


def _finished(inline_host, job_id):
    return wait_until(lambda: (row if (row := job_row(inline_host, job_id)) and row["outcome"] is not None else None))


def _state(row):
    checkpoint = PublishedTrainingCheckpoint.model_validate(row["checkpoint"])
    return read_method_checkpoint_manifest(checkpoint.checkpoint_root, checkpoint.pointer).state_sha256


def _losses(store_root, job_id):
    store = ImmutableArtifactBlobProvider(store_root)
    success = SuccessView(store).read_attempt(job_id)
    history = read_metric_prefix(store, train_metrics_ref(success.receipt), completed=_UPDATES, origin=0)
    losses = np.concatenate([arrays[("train_loss",)] for arrays in metric_segments(store, history)])
    return success, losses


def test_a_guarded_run_until_then_resume_is_the_uninterrupted_request(inline_host, tmp_path, monkeypatch):
    """Run until 6 under a guard on the last update; the guard is not checked there, fails the Resume at the last
    update with a checkpoint, and a Resume once it is removed completes the one request as an uninterrupted run does."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    registries = application_registries()
    jobs = JobService(inline_host, registries)
    folders = _folders(tmp_path, "guarded")
    guard = {"holds": "train_loss < 0", "from": _UPDATES}
    reviewed = _saved(folders, [guard], evaluate=True)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    guards = saved_step_guards(folders)
    request_id = reviewed.plan.row(_TRAIN).request_id

    refused = jobs.admit_plan(folders, reviewed, run_keys=(_TRAIN,), token=token("too-early"), until=0)
    assert refused.items[0].disposition == "rejected" and "already at update 0" in refused.items[0].reason

    (first,) = jobs.admit_plan(folders, reviewed, run_keys=(_TRAIN,), token=token("until"), until=6).items
    stopped = _finished(inline_host, first.job_id)
    assert stopped["state"] == "stopped", stopped["outcome"]
    assert stopped["checkpoint"]["completed_updates"] == 6

    with pytest.raises(JobConflict, match="already at update 6"):
        resume(jobs, reviewed, first.job_id, token("behind"), guards=guards, until=6)
    second = resume(jobs, reviewed, first.job_id, token("resume-guarded"), guards=guards)
    failed = _finished(inline_host, second.job_id)
    assert failed["state"] == "failed"
    error = failed["outcome"]["error"]
    assert error["code"] == "guard_violated"
    violation = error["guard"]
    assert violation["update"] == _UPDATES and violation["holds"] == guard["holds"] and violation["from"] == _UPDATES
    assert failed["checkpoint"]["completed_updates"] == _UPDATES

    step = reviewed.project_root / "steps" / "train.json"
    saved = json.loads(step.read_text())
    del saved["guards"]
    step.write_text(json.dumps(saved))
    third = resume(jobs, reviewed, second.job_id, token("resume-unguarded"), guards=guards)
    done = _finished(inline_host, third.job_id)
    assert done["state"] == "succeeded", done["outcome"]
    assert done["request"] == request_id
    _, losses = _losses(reviewed.store_path, third.job_id)
    (value,) = violation["values"]
    assert value["metric"] == "train_loss" and value["value"] == pytest.approx(float(losses[-1]), rel=1e-6)

    current = folders.read_plan(reviewed.project_id, revision=None)
    (evaluate,) = jobs.admit_plan(folders, current, run_keys=(_EVALUATE,), token=token("evaluate")).items
    assert evaluate.disposition == "admitted", evaluate.reason
    assert _finished(inline_host, evaluate.job_id)["state"] == "succeeded"

    control_folders = _folders(tmp_path, "control")
    control = _saved(control_folders)
    assert control.plan.row(_TRAIN).request_id == request_id
    (whole,) = jobs.admit_plan(control_folders, control, run_keys=(_TRAIN,), token=token("whole")).items
    assert _finished(inline_host, whole.job_id)["state"] == "succeeded"
    _, control_losses = _losses(control.store_path, whole.job_id)
    np.testing.assert_array_equal(losses, control_losses)
    assert _state(done) == _state(_finished(inline_host, whole.job_id))


def test_a_train_remade_unbroken_after_a_resume_states_the_same_metrics_and_one_whose_values_differ_does_not(
    inline_host, tmp_path, monkeypatch,
):
    """A Train run until 6 and resumed, then made again unbroken: the two metrics histories are cut differently, and
    the second is not reported as different. One whose values differ is."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jobs = JobService(inline_host, application_registries())
    folders = _folders(tmp_path, "split")
    split = _saved(folders)
    (first,) = jobs.admit_plan(folders, split, run_keys=(_TRAIN,), token=token("until"), until=6).items
    assert _finished(inline_host, first.job_id)["state"] == "stopped"
    second = resume(jobs, split, first.job_id, token("resume"))
    assert _finished(inline_host, second.job_id)["state"] == "succeeded"
    (whole,) = jobs.admit_plan(folders, split, run_keys=(_TRAIN,), token=token("whole"), again=(_TRAIN,)).items
    remade = _finished(inline_host, whole.job_id)
    assert remade["state"] == "succeeded" and "differs" not in remade["outcome"]

    store = ImmutableArtifactBlobProvider(split.store_path)
    view = SuccessView(store)
    resumed, unbroken = view.read_attempt(second.job_id), view.read_attempt(whole.job_id)
    (resumed_metrics,), (unbroken_metrics,) = resumed.receipt.products["metrics"], unbroken.receipt.products["metrics"]
    assert resumed_metrics.content != unbroken_metrics.content
    assert resumed_metrics.values_sha256 == unbroken_metrics.values_sha256 is not None

    changed = unbroken_metrics.model_copy(update={"values_sha256": "0" * 64})
    receipt = unbroken.receipt.model_copy(update={"products": unbroken.receipt.products | {"metrics": (changed,)}})
    assert view._remade(PublishedSuccess(unbroken.ref, receipt), resumed.receipt).differs == (changed.name,)


def test_a_train_whose_entry_cannot_be_written_fails_refused_and_resumes_from_its_last_entry(
    inline_host, tmp_path, monkeypatch,
):
    """Caught: a Train whose entry in the Store cannot be written at a checkpoint runs on, ends with a defect, or is
    resumed from the checkpoint whose entry was never written rather than the one before it."""
    from feedbax.persistence import train_job

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    advance = train_job.advance_train_job
    written, refused = [], []

    def refusing(store, held, added):
        if written:
            refused.append(added[-1].pointer.completed_updates)
            raise OSError("The Store refused the write")
        written.append(added[-1].pointer.completed_updates)
        return advance(store, held, added)

    monkeypatch.setattr(train_job, "advance_train_job", refusing)
    jobs = JobService(inline_host, application_registries())
    folders = _folders(tmp_path, "refused")
    plan = _saved(folders)
    (first,) = jobs.admit_plan(folders, plan, run_keys=(_TRAIN,), token=token("refused")).items
    failed = _finished(inline_host, first.job_id)
    assert failed["state"] == "failed" and failed["outcome"]["error"]["code"] == "publication_failed"
    assert refused and refused[0] > written[0]

    monkeypatch.setattr(train_job, "advance_train_job", advance)
    second = resume(jobs, plan, first.job_id, token("resume"))
    assert _finished(inline_host, second.job_id)["state"] == "succeeded"
    store = ImmutableArtifactBlobProvider(plan.store_path)
    assert attempt_start(store, SuccessView(store).read_attempt(second.job_id).receipt) == written[0]


def test_guards_enter_no_request_and_a_bad_guard_is_a_problem_on_the_step(inline_host, tmp_path):
    folders = _folders(tmp_path, "projects")
    plain = _saved(folders, name="plain")
    guarded = _saved(folders, name="guarded", guards=[{"holds": "train_loss < 50", "through": 4}, {"holds": "finite(train_loss)"}])
    assert not guarded.plan.diagnostics, guarded.plan.diagnostics
    assert guarded.plan.row(_TRAIN).request_id == plain.plan.row(_TRAIN).request_id

    broken = _saved(folders, name="broken", guards=[
        {"holds": "bank_share > 0"}, {"holds": "train_loss + 1"}, {"holds": "train_loss < 1", "through": _UPDATES + 1},
        {"holds": "train_loss < 1", "from": 9, "through": 8},
    ])
    problems = {(problem.step, problem.path) for problem in broken.plan.diagnostics}
    assert problems == {
        ("train", "guards.0.holds"), ("train", "guards.1.holds"), ("train", "guards.2.through"), ("train", "guards.3"),
    }
    jobs = JobService(inline_host, application_registries())
    (item,) = jobs.admit_plan(folders, broken, run_keys=(_TRAIN,), token="refused").items
    assert item.disposition == "rejected" and item.reason.startswith("cannot_run guards.0.holds")


def test_a_guard_holds_at_every_update_of_its_range_for_every_replicate():
    from feedbax.contracts.train_guard import GuardCheck

    labels = ((("train_loss",), "Loss"), (("term", "effort"), "Term · Effort"))
    check = GuardCheck.of(
        (Guard(holds="train_loss < 2", from_=3, through=5), Guard(holds="finite(term.effort)")),
        labels, target=10,
    )
    loss = np.array([[9.0, 9.0], [9.0, 1.0], [1.0, 1.0], [1.0, 2.5], [1.0, 1.0], [9.0, 9.0]])
    effort = np.ones((6, 2))
    arrays = {("train_loss",): loss, ("term", "effort"): effort}
    violation = check.first_violation(0, 6, arrays, replicates=2)
    assert (violation.update, violation.replicate, violation.values[0].value) == (4, 1, 2.5)
    assert check.first_violation(4, 5, {path: array[4:5] for path, array in arrays.items()}, replicates=2) is None
    effort[1, 0] = np.nan
    violation = check.first_violation(0, 6, arrays, replicates=2)
    assert (violation.update, violation.holds, violation.values[0].value) == (2, "finite(term.effort)", "nan")


def test_a_launch_with_another_until_or_guards_attaches_to_the_live_attempt(inline_host, tmp_path):
    from tests.support.inline_host import deliveries_held
    from tests.support.project_files import changing

    jobs = JobService(inline_host, application_registries())
    folders = _folders(tmp_path, "live")
    reviewed = _saved(folders, name="live")
    with deliveries_held():
        (live,) = jobs.admit_plan(folders, reviewed, run_keys=(_TRAIN,), token=token("first"), until=6).items
        step = reviewed.project_root / "steps" / "train.json"
        with changing(step):
            step.write_text(json.dumps(json.loads(step.read_text()) | {"guards": [{"holds": "finite(train_loss)"}]}))
        guarded = folders.read_plan(reviewed.project_id, revision=None)
        assert guarded.plan.steps["default", "train"].guards
        (again,) = jobs.admit_plan(folders, guarded, run_keys=(_TRAIN,), token=token("second")).items
        assert (again.disposition, again.job_id) == ("attached", live.job_id)
        inline_host.stop([live.job_id], "checkpoint")


@pytest.mark.parametrize("until", [3, _UPDATES - 3])
def test_a_train_stopped_near_its_start_or_end_resumes_to_success(inline_host, tmp_path, monkeypatch, until):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jobs = JobService(inline_host, application_registries())
    folders = _folders(tmp_path, "short")
    reviewed = _saved(folders, name="short")
    (first,) = jobs.admit_plan(folders, reviewed, run_keys=(_TRAIN,), token=token("until"), until=until).items
    assert first.disposition == "admitted", first.reason
    assert _finished(inline_host, first.job_id)["checkpoint"]["completed_updates"] == until
    second = resume(jobs, reviewed, first.job_id, token("resume"), guards=saved_step_guards(folders))
    assert _finished(inline_host, second.job_id)["state"] == "succeeded"


@pytest.mark.real_process("The worker process must really stop at the update and leave a readable checkpoint.")
def test_a_real_worker_runs_until_an_update_and_leaves_its_checkpoint(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jobs = JobService(private_host, application_registries())
    folders = _folders(tmp_path, "real")
    reviewed = _saved(folders, name="real")
    (item,) = jobs.admit_plan(folders, reviewed, run_keys=(_TRAIN,), token=token("real"), until=5).items
    stopped = _finished(private_host, item.job_id)
    assert stopped["state"] == "stopped", stopped["outcome"]
    assert stopped["checkpoint"]["completed_updates"] == 5
    assert _state(stopped)


def test_a_run_until_admitted_again_by_its_token_returns_its_first_submission(inline_host, tmp_path, monkeypatch):
    """Mistake: a machine whose admission of a Run Until or its Resume ended without a reply admits it again by its
    token, and the admission refuses the token as another action's, so the approved runs never leave "starting"."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jobs = JobService(inline_host, application_registries())
    folders = _folders(tmp_path, "recovered")
    reviewed = _saved(folders)

    def admit():
        return jobs.admit_plan(folders, reviewed, run_keys=(_TRAIN,), token=token("until"), until=6)

    admitted = admit()
    assert admit() == admitted
    _finished(inline_host, admitted.items[0].job_id)

    def resume():
        return jobs.resume_submission(
            resumed_run(reviewed, _TRAIN), admitted.items[0].job_id, token("resume"), guards=(), until=9,
        )

    resumed = resume()
    assert resume() == resumed
