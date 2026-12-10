"""Asking for a run makes it current: a current result is reused, `--again` re-runs one, and a long run starts only
when named or confirmed (04c0be2)."""

import json
from datetime import timedelta

import pytest

from feedbax.contracts.code_validity import SourcePath
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.project import Project
from feedbax.contracts.receipt_validity import FileDifference, ReceiptValidity
from feedbax.contracts.request_identity import decode_request
from feedbax.desktop.release import AppPaths
from feedbax.jobs import JobService, RunsUnconfirmed
from feedbax.planner.project_plan import PlannedAnalyzeRun, PlannedRun
from feedbax.validity.project_admission import ProjectValidity
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import admit_run_selection, read_settled_project_plan
from tests.support.commands import command_on
from tests.support.host import token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.managed_train_fixture import managed_evaluation_step
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_train_dataset_inputs import _ARMS, _run_budgets, budget_project


def _saved_responses(bundle, tmp_path):
    """Calibrations, the Train arms that read them, and an Evaluate of each arm, saved."""
    raw = budget_project(arms=_ARMS)
    raw["steps"]["responses"] = managed_evaluation_step("campaign") | {"sweep": {"axes": {"trained": {"input": "subject"}}}}
    folders = ProjectFolderService(
        tmp_path / "projects", operations=bundle.operations, training_methods=bundle.training_methods,
    )
    _save_project(folders, "budgets", Project.model_validate(raw))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics
    return folders, review


def _started(host, review, before):
    return wait_until(lambda: (
        rows if (rows := [job for job in host.jobs(project=review.project_id) if job["id"] not in before])
        and all(job["outcome"] for job in rows) else None
    ))


def _executed(jobs, requests):
    return [job for job in jobs if job["request"] in requests and job["state"] == "succeeded"]


def test_a_listed_current_evaluate_is_reused_and_runs_again_only_when_asked(budget_bundle, tmp_path):
    folders, review = _saved_responses(budget_bundle, tmp_path)
    evaluates = {run.request_id for run in review.plan.runs if run.key.step == "responses"}
    trains = {run.request_id for run in review.plan.runs if run.kind == "train"}
    project = folders.root / "budgets"
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = _run_budgets(host, folders, review)
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]

        before = {job["id"] for job in host.jobs(project=review.project_id)}
        code, out, err = command_on(host, folders.root, "run", project, "responses", "--json")
        assert code == 0, err
        listed = StudioJobSubmission.model_validate(json.loads(out))
        assert {item.disposition for item in listed.items} == {"reused"}, listed.items
        assert not _executed(host.jobs(project=review.project_id), evaluates - {job["request"] for job in made}), before

        before = {job["id"] for job in host.jobs(project=review.project_id)}
        assert command_on(host, folders.root, "run", project, "responses", "--again")[0] == 0
        again = _started(host, review, before)
    assert {job["request"] for job in _executed(again, evaluates)} == evaluates, again
    assert not _executed(again, trains), again


def test_again_without_a_selection_is_refused(budget_bundle, tmp_path):
    folders, review = _saved_responses(budget_bundle, tmp_path)
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        code, _, err = command_on(host, folders.root, "run", folders.root / "budgets", "--again", "--json")
        assert code == 2 and "again_without_runs" in err, err
        assert not host.jobs(project=review.project_id)


def _reads(plan, run, producer):
    decoded = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
    return any(
        getattr(member.reference, "request_id", None) == producer
        for members in decoded.inputs.values() for member in members
    )


def test_an_unnamed_out_of_date_evaluate_starts_only_when_short_or_confirmed(budget_bundle, tmp_path, monkeypatch):
    """The Evaluate of the high arm reads as out of date throughout; a threshold of zero makes it long."""
    folders, review = _saved_responses(budget_bundle, tmp_path)
    plan = review.plan
    runs = {row.key: row for row in plan.rows if isinstance(row, (PlannedAnalyzeRun, PlannedRun))}
    (high_train,) = [run for run in plan.runs if run.kind == "train" and run.coordinates["arm"].value_id == "a-high"]
    (high,) = [run for run in plan.runs if run.key.step == "responses" and _reads(plan, run, high_train.request_id)]
    every = tuple(runs)
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = _run_budgets(host, folders, review)
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
        stale_attempts: set[str] = set()
        inspect = ProjectValidity.inspect

        def out_of_date(observer, view, published, **kwargs):
            if published.receipt.request.id != high.request_id and published.receipt.attempt not in stale_attempts:
                return inspect(observer, view, published, **kwargs)
            return ReceiptValidity(receipt=published.ref, state="stale", reasons=(FileDifference(
                path=SourcePath(scope="project", path="responses.csv"), before="a" * 64, after="b" * 64,
            ),))

        monkeypatch.setattr(ProjectValidity, "inspect", out_of_date)

        def bare(name, *, long, confirmed=(), named=(), again=()):
            jobs = JobService(host, budget_bundle, long_duration=long)
            before = {job["id"] for job in host.jobs(project=review.project_id)}
            admit_run_selection(
                read_settled_project_plan(review, jobs), every, folders, jobs, token=token(name),
                named=named, confirmed=confirmed, again=again,
            )
            return _started(host, review, before)

        with pytest.raises(RunsUnconfirmed) as refused:
            bare("long", long=timedelta())
        assert refused.value.refusal.code == "runs_unconfirmed"
        assert [key.step for key in refused.value.refusal.run_keys] == ["responses"], refused.value.refusal

        short = bare("short", long=timedelta(hours=1))
        assert [job["request"] for job in _executed(short, {high.request_id})] == [high.request_id]
        confirmed = bare("confirmed", long=timedelta(), confirmed=every)
        assert [job["request"] for job in _executed(confirmed, {high.request_id})] == [high.request_id]

        (calibration,) = [
            job["id"] for job in made
            if any(element.request_id == job["request"] and element.key.run.step == "calibration-high"
                   for element in plan.elements.values())
        ]
        stale_attempts.add(calibration)
        calibrations = tuple(key for key in every if key.step.startswith("calibration-"))
        trains = tuple(key for key in every if runs[key].kind == "train")
        settled = bare("settled", long=timedelta(), named=calibrations, confirmed=trains)
    (blocked,) = [job for job in settled if job["request"] == high.request_id]
    assert blocked["state"] == "blocked", blocked["outcome"]
    assert blocked["outcome"]["error"]["code"] == "runs_unconfirmed"
