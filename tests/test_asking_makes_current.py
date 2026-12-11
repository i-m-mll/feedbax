"""Asking for a run makes it current: a current result is reused, `--again` re-runs one, and a long run starts only
when named or confirmed (04c0be2)."""

import json
from datetime import timedelta
from hashlib import sha256

import pytest

from feedbax.contracts.code_validity import FileSnapshot, SourcePath
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.receipt_validity import FileDifference, ReceiptValidity
from feedbax.contracts.request_identity import decode_request
from feedbax.desktop.release import AppPaths
from feedbax.host import deferred_reuse
from feedbax.contracts.refusal import Refused
from feedbax.jobs import JobService
from feedbax.planner.project_plan import PlannedAnalyzeRun, PlannedRun
from feedbax.validity import project_admission
from feedbax.validity.project_admission import ProjectValidity, file_differences
from feedbax.web.services.project_plan import admit_run_selection, read_settled_project_plan
from tests.support.commands import command_on
from tests.support.host import token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.silent_files import silent_backend_files
from tests.support.train_dataset_inputs import run_budgets
from tests.support.asking_makes_current import saved_responses


def _started(host, review, before):
    return wait_until(lambda: (
        rows if (rows := [job for job in host.jobs(project=review.project_id) if job["id"] not in before])
        and all(job["outcome"] for job in rows) else None
    ))


def _executed(jobs, requests):
    return [job for job in jobs if job["request"] in requests and job["state"] == "succeeded"]


def test_a_listed_current_evaluate_is_reused_and_runs_again_only_when_asked(budget_bundle, tmp_path):
    folders, review = saved_responses(budget_bundle, tmp_path)
    evaluates = {run.request_id for run in review.plan.runs if run.key.step == "responses"}
    trains = {run.request_id for run in review.plan.runs if run.kind == "train"}
    project = folders.root / "budgets"
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = run_budgets(host, folders, review)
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


def test_a_result_whose_data_file_was_replaced_runs_again_before_the_watcher_tells(budget_bundle, tmp_path, monkeypatch):
    """Caught: an admission that reuses a result by its kept status while the file source has not told that a data
    file the result read was replaced (its event not yet delivered, or dropped by the kernel), so the run is silently
    skipped. The source's watcher reports nothing here; its traces are given the data file as they are read."""
    folders, review = saved_responses(budget_bundle, tmp_path)
    (source,) = [run for run in review.plan.runs if run.key.step == "source"]
    data = folders.root / "budgets" / "data.bin"
    data.write_bytes(b"recorded")
    recorded = FileSnapshot(path=SourcePath(scope="project", path="data.bin"), sha256=sha256(b"recorded").hexdigest())
    traces = project_admission.receipt_traces

    def read(view, receipt):
        first, *rest = traces(view, receipt)
        if receipt.request.id == source.request_id:
            first = first.model_copy(update={"files": (*first.files, recorded)})
        return first, *rest

    with silent_backend_files(monkeypatch), inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = run_budgets(host, folders, review, "source")
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
        monkeypatch.setattr(project_admission, "receipt_traces", read)
        jobs = JobService(host, budget_bundle)

        def admitted(name: str) -> str:
            submission = admit_run_selection(
                read_settled_project_plan(review, jobs), (source.key,), folders, jobs, token=token(name),
                named=(source.key,),
            )
            (item,) = submission.items
            return item.disposition

        assert admitted("kept") == "reused"
        before = {job["id"] for job in host.jobs(project=review.project_id)}
        data.write_bytes(b"replaced")
        assert admitted("replaced") == "admitted"
        _started(host, review, before)


def test_again_without_a_selection_is_refused(budget_bundle, tmp_path):
    folders, review = saved_responses(budget_bundle, tmp_path)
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
    folders, review = saved_responses(budget_bundle, tmp_path)
    plan = review.plan
    runs = {row.key: row for row in plan.rows if isinstance(row, (PlannedAnalyzeRun, PlannedRun))}
    (high_train,) = [run for run in plan.runs if run.kind == "train" and run.coordinates["arm"].value_id == "a-high"]
    (high,) = [run for run in plan.runs if run.key.step == "responses" and _reads(plan, run, high_train.request_id)]
    every = tuple(runs)
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = run_budgets(host, folders, review)
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
        stale_attempts: set[str] = set()
        inspect = ProjectValidity.inspect
        changed = FileDifference(path=SourcePath(scope="project", path="responses.csv"), before="a" * 64, after="b" * 64)

        def stale(receipt):
            return receipt.request.id == high.request_id or receipt.attempt in stale_attempts

        def out_of_date(observer, view, published, **kwargs):
            if not stale(published.receipt):
                return inspect(observer, view, published, **kwargs)
            return ReceiptValidity(receipt=published.ref, state="stale", reasons=(changed,))

        def changed_files(view, receipt, catalog):
            return (changed,) if stale(receipt) else file_differences(view, receipt, catalog)

        monkeypatch.setattr(ProjectValidity, "inspect", out_of_date)
        monkeypatch.setattr(deferred_reuse, "file_differences", changed_files)

        def bare(name, *, long, confirmed=(), named=(), again=()):
            jobs = JobService(host, budget_bundle, long_duration=long)
            before = {job["id"] for job in host.jobs(project=review.project_id)}
            admit_run_selection(
                read_settled_project_plan(review, jobs), every, folders, jobs, token=token(name),
                named=named, confirmed=confirmed, again=again,
            )
            return _started(host, review, before)

        with pytest.raises(Refused) as refused:
            bare("long", long=timedelta())
        (unconfirmed,) = refused.value.refusals
        assert unconfirmed.code == "runs_unconfirmed"
        assert [key.step for key in unconfirmed.runs] == ["responses"], unconfirmed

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
