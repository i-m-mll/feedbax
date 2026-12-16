"""Side runs: a row run with changes stated at launch, recorded in the Store and never in the project."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from feedbax.contracts.project import Project
from feedbax.contracts.project_sweep import SetValue
from feedbax.contracts.side_run import side_run_scope
from feedbax.contracts.studio_project import StudioProjectCreateFiles
from feedbax.contracts.studio_sets import StudioSetEditRequest
from feedbax.contracts.studio_project import StudioProjectPatchBatch
from feedbax.jobs import JobService, plan_attempt_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.liveness import Days, plan_collection, stated_requests
from feedbax.persistence.retirement import apply_retirement, plan_retirement, select_attempts
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.set_authoring import set_edit
from feedbax.contracts.refusal import Refused
from feedbax.web.services.side_runs import SideRuns, side_run_address
from feedbax.validity.admission import LONG_RUN_THRESHOLD
from tests.support.host import ended, token
from tests.support.managed_train_fixture import managed_stored_train_payload
from tests.support.inline_host import deliveries_held
from tests.support.project_files import changing
from tests.support.application_registry import application_registries

_RATE = "settings.optimizer.learning_rate.value"
_SLOW = RunKey("default", "train", "rate=slow")
_FAST = RunKey("default", "train", "rate=fast")
_CHANGE = {"training_config.batch_size": SetValue(value=2)}


def _train_step() -> dict:
    return {
        "label": "Train", "kind": "train", "base": {"inline": managed_stored_train_payload(batches=2)},
        "sweep": {"axes": {"rate": {"values": {
            "slow": {"patches": {_RATE: {"value": 0.001}}},
            "fast": {"patches": {_RATE: {"value": 0.003}}},
        }}}},
    }


@pytest.fixture
def setup(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    registries = application_registries()
    folders = ProjectFolderService(tmp_path / "projects", registries)
    snapshot = folders.new("sides").snapshot
    folders.create_files(snapshot.project_id, StudioProjectCreateFiles.model_validate({
        "revision": snapshot.revision, "files": [{"kind": "step", "id": "train", "step": _train_step()}],
    }))
    jobs = JobService(inline_host, registries)
    return inline_host, folders, jobs, SideRuns(folders, jobs, lambda: LONG_RUN_THRESHOLD), snapshot.project_id


def _refs(folders, project) -> list[str]:
    settled = folders.read_plan(project, revision=None)
    directory = settled.store_path / "refs" / side_run_scope(settled.project_id)
    return sorted(path.name for path in directory.iterdir()) if directory.is_dir() else []


def _plan_facts(folders, project):
    plan = folders.read_plan(project, revision=None).plan
    return (
        [(row.key, getattr(row, "request_id", None)) for row in plan.rows], sorted(plan.requests),
        [(problem.path, problem.detail) for problem in plan.diagnostics],
    )


def test_a_copy_has_one_request_under_any_value_id_and_as_an_exception():
    """Catches a request that depends on a copy's value id or on where its changes are stored, which would give a side
    run another request than the copy Promote makes."""
    def project(sweep: dict) -> Project:
        step = _train_step()
        step["sweep"]["axes"] |= sweep.get("axes", {})
        step["sweep"] |= {key: value for key, value in sweep.items() if key != "axes"}
        return Project.model_validate({"steps": {"train": step}})

    patch = {"training_config.batch_size": {"value": 2}}
    under = [
        project({"axes": {"run": {"optional": True, "where": {"rows": ["rate=slow"]}, "values": {
            value: {"label": "Run 2", "patches": patch},
        }}}})
        for value in ("run", "run-3")
    ]
    requests = [
        compile_project(
            edited, application_registries(),
        ).row(RunKey("default", "train", f"rate=slow--run={value}")).request_id
        for edited, value in zip(under, ("run", "run-3"), strict=True)
    ]
    exception = compile_project(
        project({"exceptions": {"changed": {"where": {"rows": ["rate=slow"]}, "patches": patch}}}),
        application_registries(),
    )
    assert requests[0] == requests[1] == exception.row(_SLOW).request_id
    assert requests[0] != compile_project(project({}), application_registries()).row(_SLOW).request_id


def test_a_side_run_changes_nothing_in_the_project_and_promotes_to_a_copy_with_its_result(setup):
    host, folders, jobs, side_runs, project = setup
    before = _plan_facts(folders, project)
    revision = folders.read_plan(project, revision=None).revision
    record, submission = side_runs.launch(project, _SLOW, _CHANGE, note="smaller batches", token=token("launch"))
    (item,) = submission.items
    assert item.disposition == "admitted", item.reason
    assert item.run_key == side_run_address("train", record.id)
    assert _refs(folders, project) == [record.id]
    assert _plan_facts(folders, project) == before
    assert folders.read_plan(project, revision=None).revision == revision
    rows = dict(before[0])
    assert record.request_id not in rows.values()
    done = ended(host, item.job_id)
    assert done["state"] == "succeeded", done["outcome"]
    assert done["data"]["side_run"] == record.id

    settled = folders.read_plan(project, revision=None)
    attempts = jobs.read_plan_attempts(
        project=settled.project_id, store=settled.store_path, requests=set(rows.values()),
        addresses={plan_attempt_key(key) for key in (_SLOW, _FAST)},
    )
    assert not any(attempts.by_address.values()) and not any(attempts.by_request.values())
    (listed,) = side_runs.listing(project, "train")
    assert (listed.status.value, listed.job_id, listed.note) == ("succeeded", item.job_id, "smaller batches")

    copy = set_edit(folders, project, StudioSetEditRequest.model_validate({
        "revision": revision, "command": {"kind": "duplicate_run", "run": {"variant": "default", "step": "train", "row": "rate=slow"}, "rows": ["rate=slow"]},
    }))
    duplicated = folders.patch(project, StudioProjectPatchBatch(revision=revision, files=copy.files))
    plain = folders.read_plan(project, revision=duplicated.revision).plan
    (added,) = [row for row in plain.rows if row.key not in rows]
    assert added.request_id == rows[_SLOW]

    promoted = side_runs.promote(project, record.id[:10])
    assert not promoted.kept and _refs(folders, project) == []
    plan = folders.read_plan(project, revision=promoted.members.revision).plan
    row = plan.row(RunKey(promoted.run.variant, promoted.run.step, promoted.run.row))
    assert row.request_id == record.request_id
    view = SuccessView(ImmutableArtifactBlobProvider(settled.store_path))
    assert view.authored(record.request_id) is not None


def test_a_side_run_stopped_by_run_until_resumes_as_that_side_run(setup):
    """Caught: a Resume of a side run's attempt looked for the attempt's request among the saved rows, which hold none
    of a side run's, and was refused."""
    host, folders, jobs, side_runs, project = setup
    record, submission = side_runs.launch(project, _SLOW, _CHANGE, token=token("launch"), until=1)
    (item,) = submission.items
    assert item.disposition == "admitted", item.reason
    stopped = ended(host, item.job_id)
    assert stopped["state"] == "stopped" and stopped["checkpoint"]["completed_updates"] == 1, stopped["outcome"]

    run = side_runs.resumed_run(project, _SLOW, item.job_id)
    assert run.request == record.request_id
    resumed = jobs.resume(run, item.job_id, token("resume"), guards=())
    done = ended(host, resumed.job_id)
    assert done["state"] == "succeeded", done["outcome"]
    assert (done["continues"], done["request"]) == (item.job_id, record.request_id)
    assert (done["data"]["side_run"], done["data"]["run_key"]) == (record.id, side_run_address("train", record.id))
    (listed,) = side_runs.listing(project, "train")
    assert (listed.status.value, listed.job_id) == ("succeeded", resumed.job_id)


def test_a_launch_reuses_a_result_is_refused_as_a_row_and_dismiss_keeps_the_result(setup):
    host, folders, jobs, side_runs, project = setup
    record, submission = side_runs.launch(project, _SLOW, _CHANGE, token=token("first"))
    ended(host, submission.items[0].job_id)
    side_runs.dismiss(project, record.id)
    assert _refs(folders, project) == []

    again, reused = side_runs.launch(project, _SLOW, _CHANGE, token=token("again"))
    assert again.id == record.id
    assert [item.disposition for item in reused.items] == ["reused"]
    (listed,) = side_runs.listing(project)
    assert listed.status.value == "succeeded"

    with pytest.raises(Refused) as row:
        side_runs.launch(project, _FAST, {"training_config.n_batches": SetValue(value=2)}, token=token("row"))
    assert (row.value.refusals[0].code, row.value.refusals[0].at.path) == ("side_run_is_a_row", "/runs/train@rate=fast")
    with pytest.raises(Refused) as swept:
        side_runs.launch(project, _FAST, {_RATE: SetValue(value=0.002)}, token=token("swept"))
    assert (swept.value.refusals[0].code, swept.value.refusals[0].at.path) == ("side_run_path", _RATE)
    with pytest.raises(Refused) as path:
        side_runs.launch(project, _FAST, {"training_config.no_such_field": SetValue(value=1)}, token=token("path"))
    assert path.value.refusals[0].code == "side_run_path"
    with pytest.raises(Refused) as unknown:
        side_runs.launch(project, RunKey("default", "train", "rate=none"), _CHANGE, token=token("unknown"))
    assert unknown.value.refusals[0].code == "unknown_run"
    assert _refs(folders, project) == [again.id]


def test_a_changed_step_keeps_the_side_run_on_promote_and_refuses_its_rerun(setup):
    host, folders, jobs, side_runs, project = setup
    with deliveries_held():
        record, submission = side_runs.launch(project, _SLOW, _CHANGE, token=token("launch"))
        with pytest.raises(Refused) as refused:
            side_runs.dismiss(project, record.id)
    assert refused.value.refusals[0].code == "side_run_live"
    ended(host, submission.items[0].job_id)

    settled = folders.read_plan(project, revision=None)
    step = settled.project_root / "steps" / "train.json"
    saved = json.loads(step.read_text())
    saved["base"]["inline"]["training_config"]["n_batches"] = 3
    with changing(step):
        step.write_text(json.dumps(saved))
    with pytest.raises(Refused) as changed:
        side_runs.rerun(project, record.id, token=token("rerun"))
    assert changed.value.refusals[0].code == "step_changed"
    promoted = side_runs.promote(project, record.id)
    assert promoted.kept and _refs(folders, project) == [record.id]
    row = folders.read_plan(project, revision=promoted.members.revision).plan.row(
        RunKey(promoted.run.variant, promoted.run.step, promoted.run.row),
    )
    assert row.request_id != record.request_id


def test_a_side_run_is_a_store_root_and_retiring_its_request_removes_it(setup):
    host, folders, jobs, side_runs, project = setup
    record, submission = side_runs.launch(project, _SLOW, _CHANGE, token=token("launch"))
    ended(host, submission.items[0].job_id)
    settled = folders.read_plan(project, revision=None)
    store = ImmutableArtifactBlobProvider(settled.store_path)
    receipt = SuccessView(store).authored(record.request_id)
    assert receipt is not None and record.request_id not in stated_requests(settled.plan)
    collection = plan_collection(
        store, stated=stated_requests(settled.plan), keep=Days(0), now=datetime.now(UTC) + timedelta(days=30),
    )
    assert receipt.receipt.attempt not in {item.attempt for item in (*collection.due, *collection.waiting, *collection.trains)}

    selection = select_attempts(store, requests=(record.request_id,), selectors=(record.request_id,))
    planned = plan_retirement(store, selection)
    name = f"{side_run_scope(settled.project_id)}/{record.id}"
    assert name in {entry.name for item in planned.plan.attempts for entry in item.refs}
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert _refs(folders, project) == []
