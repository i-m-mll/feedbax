"""Asking for a run makes it current: a current result is reused, `--again` re-runs one, and a long run starts only
when named or confirmed (04c0be2)."""

from contextlib import ExitStack, closing
import json
import sqlite3
from datetime import timedelta
from hashlib import sha256

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.code_validity import FileSnapshot, SourcePath
from feedbax.contracts.execution_target import LOCAL_TARGET_ID
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.receipt_validity import FileDifference, ReceiptValidity
from feedbax.contracts.request_identity import decode_request
from feedbax.desktop.preferences import register_preferences
from feedbax.desktop.release import AppPaths
from feedbax.host import HostClient, deferred_reuse, light_worker
from feedbax.contracts.refusal import Refused
from feedbax.jobs import JobService
from feedbax.planner.project_plan import PlannedAnalyzeRun, PlannedRun
from feedbax.validity import project_admission
from feedbax.validity.admission import LONG_RUN_THRESHOLD
from feedbax.validity.project_admission import ProjectValidity, file_differences, long_reason
from feedbax.web.app import create_app
from feedbax.web.services.project_plan import admit_run_selection, read_settled_project_plan
from tests.support.commands import command, command_on
from tests.support.host import token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.silent_files import silent_backend_files
from tests.support.train_dataset_inputs import run_budgets
from tests.support.asking_makes_current import saved_calibrations, saved_responses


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
    skipped. The source's watcher reports nothing here; its record is given the data file as it is read."""
    folders, review = saved_responses(budget_bundle, tmp_path)
    (source,) = [run for run in review.plan.runs if run.key.step == "source"]
    data = folders.root / "budgets" / "data.bin"
    data.write_bytes(b"recorded")
    recorded = FileSnapshot(path=SourcePath(scope="project", path="data.bin"), sha256=sha256(b"recorded").hexdigest())
    files = project_admission.recorded_files

    def read(view, published):
        found = files(view, published)
        if published.receipt.request.id == source.request_id:
            found |= {(recorded.path, recorded.sha256, False)}
        return found

    with silent_backend_files(monkeypatch), inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = run_budgets(host, folders, review, "source")
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
        monkeypatch.setattr(project_admission, "recorded_files", read)
        jobs = JobService(host, budget_bundle)

        def admitted(name: str) -> str:
            submission = admit_run_selection(
                read_settled_project_plan(review, jobs), (source.key,), folders, jobs, token=token(name),
                long_run=LONG_RUN_THRESHOLD, named=(source.key,),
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
        changed = FileDifference(kind="file", path=SourcePath(scope="project", path="responses.csv"), before="a" * 64, after="b" * 64)

        def stale(receipt):
            return receipt.request.id == high.request_id or receipt.attempt in stale_attempts

        def out_of_date(observer, view, published, **kwargs):
            if not stale(published.receipt):
                return inspect(observer, view, published, **kwargs)
            return ReceiptValidity(receipt=published.ref, state="stale", reasons=(changed,))

        def changed_files(view, published, catalog):
            return (changed,) if stale(published.receipt) else file_differences(view, published, catalog)

        monkeypatch.setattr(ProjectValidity, "inspect", out_of_date)
        monkeypatch.setattr(deferred_reuse, "file_differences", changed_files)

        def bare(name, *, long, confirmed=(), named=(), again=()):
            jobs = JobService(host, budget_bundle)
            before = {job["id"] for job in host.jobs(project=review.project_id)}
            admit_run_selection(
                read_settled_project_plan(review, jobs), every, folders, jobs, token=token(name),
                long_run=long, named=named, confirmed=confirmed, again=again,
            )
            return _started(host, review, before)

        with pytest.raises(Refused) as refused:
            bare("long", long=timedelta())
        (unconfirmed,) = refused.value.refusals
        assert unconfirmed.code == "runs_unconfirmed"
        assert [key.step for key in unconfirmed.runs] == ["responses"], unconfirmed
        assert [reason.cause for reason in unconfirmed.reasons] == ["last_run"], unconfirmed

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
        # The reservation of the Evaluate settles once its calibration has run again: a short one runs, a long one not.
        quick = bare("settled-short", long=timedelta(hours=1), named=calibrations, confirmed=trains)
        assert [job["request"] for job in _executed(quick, {high.request_id})] == [high.request_id]
        stale_attempts.update(job["id"] for job in quick)
        settled = bare("settled", long=timedelta(), named=calibrations, confirmed=trains)
    (blocked,) = [job for job in settled if job["request"] == high.request_id]
    assert blocked["state"] == "blocked", blocked["outcome"]
    assert blocked["outcome"]["error"]["code"] == "run_not_confirmed"


def test_a_long_failed_attempt_or_another_long_run_of_the_step_needs_confirming(budget_bundle, tmp_path, monkeypatch):
    """Caught: an upstream Analyze that a Run did not name starts again unasked after its last attempt failed or was
    interrupted after long, or when another run of its step was long (44d2ea3); a job that was only blocked since hides
    that attempt; or the question is asked of a run never attempted, or of one that failed quickly."""
    folders, review = saved_calibrations(budget_bundle, tmp_path)
    trains = tuple(run.key for run in review.plan.runs)
    first, last = (row.key for row in review.plan.rows if row.key.step == "calibration")
    requests = {
        node.request_id: key.run for key, node in review.plan.elements.items() if key.run.step == "calibration"
    }
    long, short = timedelta(), timedelta(hours=1)
    root = AppPaths.resolve(instance_root=tmp_path / "host").host
    with inline_host_at(root) as host:
        host.policy(compute=1, light=1)

        def ask(name, *targets, threshold, confirmed=()):
            jobs = JobService(host, budget_bundle)
            before = {job["id"] for job in host.jobs(project=review.project_id)}
            admit_run_selection(
                read_settled_project_plan(review, jobs), targets, folders, jobs, token=token(name),
                long_run=threshold, named=targets, confirmed=confirmed,
            )
            return {
                requests[job["request"]]: job for job in _started(host, review, before) if job["request"] in requests
            }

        def refused(name):
            with pytest.raises(Refused) as raised:
                ask(name, *trains, threshold=long)
            (unconfirmed,) = raised.value.refusals
            assert unconfirmed.code == "runs_unconfirmed"
            return {key.row: reason.cause for key, reason in zip(unconfirmed.runs, unconfirmed.reasons, strict=True)}

        def fail(*_, **__):
            raise light_worker.CannotRun("/operations/crossing", "broken")

        def end_last_as(state):
            """The inline Host cannot signal a worker, so the state a signal or a lost producer leaves is written."""
            with closing(sqlite3.connect(root / "host.sqlite")) as database, database:
                for request in requests:
                    database.execute(
                        "UPDATE jobs SET state=? WHERE seq=(SELECT max(seq) FROM jobs JOIN job_requests ON job=id WHERE request=?)", (state, request),
                    )

        assert run_budgets(host, folders, review, "source")[0]["state"] == "succeeded"
        with monkeypatch.context() as broken:
            broken.setattr(light_worker, "run_job", fail)
            never = ask("never-attempted", *trains, threshold=long)
            assert {key: job["state"] for key, job in never.items()} == {first: "failed", last: "failed"}
            assert refused("failed") == {first.row: "failed", last.row: "failed"}
            again = ask("failed-quickly", *trains, threshold=short)
            assert {key: job["state"] for key, job in again.items()} == {first: "failed", last: "failed"}
        end_last_as("interrupted")
        assert refused("interrupted") == {first.row: "interrupted", last.row: "interrupted"}
        end_last_as("blocked")
        assert refused("blocked-since") == {first.row: "failed", last.row: "failed"}

        assert {job["state"] for job in ask("named", first, threshold=long).values()} == {"succeeded"}
        with closing(sqlite3.connect(root / "host.sqlite")) as database, database:
            database.execute(
                "UPDATE jobs SET state='stopped' WHERE id IN (SELECT job FROM job_requests WHERE request=?)",
                (next(request for request, key in requests.items() if key == last),),
            )
        assert refused("other-run") == {last.row: "other_run"}
        confirmed = ask("confirmed", *trains, threshold=long, confirmed=(last,))
        assert confirmed[last]["state"] == "succeeded", confirmed


def test_a_run_is_judged_long_by_the_setting_its_home_stores_at_each_submission(budget_bundle, tmp_path, monkeypatch):
    """Caught: a backend that reads the Long Run Threshold once, or from another home, or not where Studio's Settings
    writes it, so that a Run in Studio or at the command line asks by another value than the one shown there."""
    folders, review = saved_calibrations(budget_bundle, tmp_path)
    upstream = {node.request_id for key, node in review.plan.elements.items() if key.run.step == "calibration"}
    trains = [run.key for run in review.plan.runs]
    inspect = ProjectValidity.inspect
    changed = FileDifference(kind="file", path=SourcePath(scope="project", path="classes.csv"), before="a" * 64, after="b" * 64)

    def out_of_date(observer, view, published, **kwargs):
        if published.receipt.request.id not in upstream:
            return inspect(observer, view, published, **kwargs)
        return ReceiptValidity(receipt=published.ref, state="stale", reasons=(changed,))

    class Admitted(Exception):
        pass

    def admitted(*_, **__):
        raise Admitted

    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host, ExitStack() as homes:
        run_budgets(host, folders, review, "source", "calibration")
        monkeypatch.setattr(ProjectValidity, "inspect", out_of_date)
        monkeypatch.setattr(project_admission, "elapsed", lambda *_, **__: timedelta(seconds=10))
        monkeypatch.setattr(JobService, "_admit", admitted)

        def home(name):
            app = create_app(projects_dir=folders.root, automatic_run="off", host=HostClient(host.root, interpreter=None))
            register_preferences(app, tmp_path / f"{name}.json")
            return homes.enter_context(TestClient(app))

        def store(client, seconds):
            assert client.put("/api/desktop/preferences/app", json={"longRunThreshold": seconds}).status_code == 204

        def asked(client):
            code, _, err = command(client.app.state, "run", folders.root / "budgets", "campaign")
            assert code and err.count("its last run took 0:00:10") == 2, err
            assert "Pass --start-long to start them." in err
            answer = client.post(f"/api/projects/{review.project_id}/train-runs", json={
                "revision": review.revision, "token": token("asked"), "target": LOCAL_TARGET_ID,
                "run_keys": [{"variant": key.variant, "step": key.step, "row": key.row} for key in trains],
            })
            assert "runs_unconfirmed" in answer.text, answer.text

        def starts(client):
            with pytest.raises(Admitted):
                command(client.app.state, "run", folders.root / "budgets", "campaign")

        first, second = home("first"), home("second")
        starts(first)
        store(first, 5)
        store(second, 20)
        asked(first)
        starts(second)
        store(first, 20)
        starts(first)
        store(first, 10)
        asked(first)


def test_a_run_that_took_exactly_the_threshold_is_long():
    """Caught: starting and removing (`runRemoval.test.ts`) judging the same run differently at the threshold."""
    def reason(took):
        return long_reason("analyze", LONG_RUN_THRESHOLD, ended=None, last=lambda: took, other=lambda: None)

    assert reason(LONG_RUN_THRESHOLD).cause == "last_run"
    assert reason(LONG_RUN_THRESHOLD - timedelta(milliseconds=1)) is None
