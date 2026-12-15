"""Read the same saved receipt evidence through Studio and the text CLI."""

import json
from contextlib import ExitStack

from fastapi.testclient import TestClient

from feedbax import result_accounts
from feedbax.contracts.jobs import JobStatus, StudioJobSubmission
from feedbax.contracts.project_io import dump_text_project
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.contracts.project_io import STUDIO_WRITE_LOCK_FILENAME, read_text_project_snapshot
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.collection import restore
from feedbax.persistence.liveness import Days
from feedbax.persistence.retirement import RetirementPlan, apply_retirement, commit, plan_retirement, select_attempts
from feedbax.contracts.refusal import ObjectInTrash, Place
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import RunKey
from feedbax.planner.plan_requests import load_plan_requests
from feedbax.contracts.studio_place import StudioAnalysisPlace, StudioStepPlace
from feedbax.host import HostClient
from feedbax.jobs import JobService, plan_attempt_key
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from tests.support.commands import backend, command
from tests.support.managed_train_fixture import managed_train_project
from tests.support.host import run_rows
from tests.support.store_damage import writable_store_object
from tests.support.portable_loaded_model import check_plan, expect, load, _loaded, seed
from tests.support.text_project_plan_cli import _edit, _files as _all_files, write_walkthrough
from tests.support.application_registry import application_registries, new_application_registry_bundle

pytest_plugins = ["tests.support.model_archive"]


def _problems(err: str) -> list[str]:
    """What a command said on standard error besides what it waits for."""
    return [line for line in err.splitlines() if not line.startswith(
        ("feedbax status: Compiling", "feedbax status: Checking", "feedbax plan: Compiling"),
    )]


def _files(root):
    """The folder's files but the lock a backend makes when it opens the folder."""
    return {name: data for name, data in _all_files(root).items() if name != STUDIO_WRITE_LOCK_FILENAME}


def _status_table(output):
    header, *rows = output.splitlines()
    assert header.split("\t") == ["ADDRESS", "ROW", "STATE", "REASON"]
    result = {}
    for line in rows:
        address, label, state, reason = line.split("\t", 3)
        result[address] = (label, state, reason)
    return result


def _retain_train(inline_host, folders, reviewed, registries, key):
    run_rows(JobService(inline_host, registries), folders, reviewed, (key,), name="saved-train")
    snapshot = inline_host.jobs_snapshot(
        project=reviewed.project_id, start_host=False, include_launch=True,
    )
    return snapshot


def test_cli_reads_and_plans_a_portable_loaded_model(tmp_path, monkeypatch, native_archive):
    _, _, _, _, archive, _ = native_archive
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        folders = client.app.state.project_folders
        seed(folders, "loaded")
        loaded = _loaded(expect(load(client, "loaded", archive), 201))
        expected = check_plan(folders, "loaded")
    root = tmp_path / "loaded"
    before = _files(root)

    def jobs_snapshot(self, *, project, start_host, checkpoint_progress_root, **options):
        assert project == expected.project_id and not start_host
        assert checkpoint_progress_root == str(expected.store_path)
        return {"jobs": [], "cursor": {"instance": "one", "position": 0}}

    monkeypatch.setattr(HostClient, "jobs_snapshot", jobs_snapshot)
    with backend(tmp_path) as state:
        code, out, err = command(state, "status", root / "steps")
        review = tmp_path / "review.json"
        planned, _, plan_err = command(state, "plan", root, "--out", review)
        assert planned == 0 and not _problems(plan_err)
        asset = root / loaded.archive_path("portable")
        refused, _, refusal = command(state, "plan", root, "--out", asset)
        assert refused == 2 and "overlaps an authored project file" in refusal
    assert code == 0 and not _problems(err)
    assert {name: state for name, (_, state, _) in _status_table(out).items()} == {
        "evaluate": "not_run", "train": "not_run",
    }

    exported, _ = load_plan_requests(review.read_bytes(), application_registries())
    assert exported.requests == expected.plan.requests

    evaluate = next(run.request_id for run in expected.plan.runs if run.key == RunKey("default", "evaluate", "default"))

    def review_admission(self, folders, reviewed, *, run_keys, token, actor, **options):
        assert reviewed.store_path == expected.store_path
        assert evaluate in reviewed.plan.requests and reviewed.plan.requests.items() <= expected.plan.requests.items()
        assert run_keys == (RunKey("default", "evaluate", "default"),)
        return StudioJobSubmission(id="checked", token=token, project_id=reviewed.project_id, items=[])

    monkeypatch.setattr(JobService, "admit_plan", review_admission)
    with backend(tmp_path) as state:
        code, out, err = command(state, "run", root, "evaluate", "--json")
    assert code == 0 and not err and StudioJobSubmission.model_validate_json(out).id == "checked"
    assert _files(root) == before


def test_cli_and_studio_verify_saved_status_and_authored_history(inline_host, tmp_path, monkeypatch, request):
    root = (tmp_path / "saved").resolve()
    project, _ = write_walkthrough(root)
    managed = managed_train_project()
    project.steps["train"] = managed.steps["train"]
    project.documents.update(managed.documents)
    configuration = read_text_project_snapshot(root).configuration
    regions = StoredRegionRegistries(application_registries())
    for relative, data in dump_text_project(project, configuration, registries=regions).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    registries = new_application_registry_bundle()
    registries.seal()
    folders = ProjectFolderService(root.parent, registries)
    reviewed = folders.read_plan(root.name, revision=None)
    key = RunKey("default", "train", "default")
    snapshot = _retain_train(inline_host, folders, reviewed, registries, key)
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    receipt = store.object_path(SuccessView(store).attempt_ref(snapshot["jobs"][0]["id"]))
    absent_host = tmp_path / "absent-host"
    before = _files(root)
    with backend(tmp_path, host=HostClient(absent_host, interpreter=None)) as state:
        code, out, err = command(state, "status", root)
    assert code == 0 and err and _status_table(out)["train"][1] == "succeeded"
    assert _files(root) == before and not absent_host.exists()

    def snapshot_rpc(
        self, *, project, start_host, include_launch, checkpoint_progress_root, checkpoint_admission,
        attempt_addresses, live_store_id, held_store, requests, launch_states, standing_root, terminal_train=None,
    ):
        assert project == reviewed.project_id
        assert not start_host
        assert include_launch and checkpoint_progress_root == str(root / "results")
        assert live_store_id == held_store == store.read_store_id() is not None
        if attempt_addresses is not None:
            scope, addresses = attempt_addresses
            assert scope == checkpoint_progress_root
            assert plan_attempt_key(key) in addresses
        # The stand-in answers with all its jobs, so it names every request read in full.
        jobs = [
            job if job["state"] in launch_states else {key: value for key, value in job.items() if key != "launch"}
            for job in snapshot["jobs"]
        ]
        return snapshot | {"jobs": jobs, "requests": sorted({*requests, *(job["request"] for job in jobs)})}

    monkeypatch.setattr(HostClient, "jobs_snapshot", snapshot_rpc)
    # The stand-in changes its jobs without events, so it names every request touched each time.
    monkeypatch.setattr(HostClient, "touched_requests", lambda self, *, project, after, **_: {
        "cursor": after | {"position": after["position"] + 1}, "requests": sorted({job["request"] for job in snapshot["jobs"]}),
    })
    service = ProjectPlanService(folders, JobService(HostClient(interpreter=None), registries))
    studio = ExitStack()
    backend_state = studio.enter_context(backend(tmp_path, host=HostClient(absent_host, interpreter=None)))
    request.addfinalizer(studio.close)

    def compare(state):
        before = _files(root)
        code, out, err = command(backend_state, "status", "--variant", "default", cwd=root / "steps")
        assert code == 0 and not _problems(err)
        table = _status_table(out)
        code, out, _ = command(backend_state, "status", "--json", cwd=root / "steps")
        assert code == 0 and json.loads(out)["host_answered"] is True
        assert _files(root) == before
        assert not absent_host.exists()
        saved = read_text_project_snapshot(root)
        studio = service.read(root.name, revision=saved.revision)
        history = studio.history[key]
        assert history.status is state
        mounted = studio.window_map()

        def named(step):
            return " | ".join(problem.text() for problem in mounted.problems if (problem.at.step, problem.at.row) == (step, "default"))

        changed = f"Definition changed at {history.change.path}." if history.change and state is JobStatus.STALE else None
        assert table["train"] == ("default", state.value, history.reason or changed or named("train"))
        evaluation = studio.evaluations[RunKey("default", "baseline", "default")]
        assert evaluation.result is None
        assert table["baseline"][1:] == (evaluation.status.value, evaluation.reason or named("baseline"))
        mounted_rows = {
            item.key.step: item.status
            for item in mounted.rows if item.status is not None and item.key.row == item.key.variant == "default"
        }
        assert all(table[address][1] == status for address, status in mounted_rows.items())
        counts = {item.step_id: item.status_counts for item in mounted.steps}
        assert counts["train"] == {history.status.value: 1}
        assert counts["baseline"] == {evaluation.status.value: 1}
        (profile,) = (item for item in mounted.analysis_elements if item.name == "profile")
        dependent_status = "stale" if state is JobStatus.STALE else "waiting"
        assert table["analyze/profile"][1] == profile.status == dependent_status
        assert mounted_rows["report"] == dependent_status
        return history

    assert compare(JobStatus.SUCCEEDED).result is not None
    # A retired result is work to do with no Problem, and reading it writes nothing; a restore makes it the result.
    planned = plan_retirement(store, select_attempts(store, attempts=[snapshot["jobs"][0]["id"]], selectors=("test",)))
    record = apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    removed = compare(JobStatus.NOT_RUN)
    assert removed.result is None and removed.reason is None
    restore(store, record.id)
    assert compare(JobStatus.SUCCEEDED).result is not None
    with writable_store_object(receipt):
        raw = receipt.read_bytes()
        receipt.write_bytes(raw[:-1] + b" ")
        # Bytes changed in place are found by a reader that reads them: here, a process that has kept nothing.
        result_accounts._store_accounts.cache_clear()
        assert compare(JobStatus.CORRUPT).result is None
        receipt.write_bytes(raw)
    # An object of a stated result removed by a wrong marking is not damage: the run names the removal that holds it,
    # once, until a restore puts it back.
    integrity = sorted((store.root / "integrity").rglob("*"))
    with store._exclusive_lock(create=False):
        marking = commit(
            store, RetirementPlan(objects=(SuccessView(store).attempt_ref(snapshot["jobs"][0]["id"]),)),
            source="test", reason="test", command=None, act="collection", selectors=("test",),
            keep_removed=Days(14),
        )
    result_accounts._store_accounts.cache_clear()
    trashed = compare(JobStatus.REMOVED)
    assert trashed.result is None and trashed.reason is None
    assert [problem for problem in service.read(root.name, revision=None).window_map().problems
            if problem.code == "object_in_trash"] == [
        ObjectInTrash(record=marking.id, at=Place(variant="default", step="train", row="default")),
    ]
    assert sorted((store.root / "integrity").rglob("*")) == integrity
    assert command(backend_state, "store", "restore", marking.id, "--project-dir", root)[0] == 0
    result_accounts._store_accounts.cache_clear()
    assert compare(JobStatus.SUCCEEDED).result is not None

    attempts = snapshot["jobs"]
    attempts.append(
        attempts[0]
        | {
            "id": "failed-attempt",
            "state": "failed",
            "outcome": {"error": {"message": "Training stopped at the loss guard."}},
        }
    )
    after_failure = compare(JobStatus.SUCCEEDED)
    assert after_failure.result is not None
    assert after_failure.reason is None
    attempts.pop()

    step_path = root / "steps/train.json"
    step = json.loads(step_path.read_bytes())
    payload = step["base"]["inline"]
    payload["seed"] = payload.get("seed", 0) + 1
    step_path.write_text(json.dumps(step), encoding="utf-8")
    stale = compare(JobStatus.STALE)
    assert stale.change.path == "payload.seed"
    assert stale.change.place == StudioStepPlace(part="step", field="seed")
    assert stale.reason is None
    assert stale.previous is not None


def test_status_displays_failed_element_with_valid_siblings(tmp_path, monkeypatch):
    root = tmp_path / "saved"
    _, files = write_walkthrough(root)
    invalid = json.loads(files["documents/velocity-figure.json"])
    invalid["payload"]["layers"]["bounds"]["style"] = {"band_alpha": -1}
    name = "documents/bad-figure.json"
    files[name] = json.dumps(invalid).encode()
    (root / name).write_bytes(files[name])

    def invalid_siblings(document):
        document["operations"]["unused"] = document["operations"]["align"] | {"operation": "feedbax.unknown"}
        document["views"]["bad"] = document["views"]["profile"] | {
            "label": "Saved comparison", "figure": {"document": "bad-figure"},
        }

    _edit(root, files, "velocity-analysis", invalid_siblings)
    monkeypatch.setattr(
        HostClient,
        "jobs_snapshot",
        lambda *args, **kwargs: {"jobs": [], "cursor": {"instance": "one", "position": 0}},
    )
    with backend(tmp_path) as state:
        code, out, err = command(state, "status", root)
    assert code == 2
    table = _status_table(out)
    assert table["analyze"][1] == "cannot_run"
    assert table["analyze/profile"][1] == "waiting"
    assert table["analyze/bad"][1] == "cannot_run"
    _, state, reason = table["analyze/unused"]
    assert state == "cannot_run" and "feedbax.unknown" in reason
    assert table["report"][1] == "waiting"
    assert "steps/analyze.json" in err
    assert "analysis/bad/Saved comparison//figure/layers/bounds/style/band_alpha:payload.layers.bounds.style.band_alpha" in err
    assert _files(root) == files

    registries = new_application_registry_bundle()
    registries.seal()
    service = ProjectPlanService(
        ProjectFolderService(root.parent, registries), JobService(HostClient(interpreter=None), registries)
    )
    mounted = service.read(root.name, revision=read_text_project_snapshot(root).revision).window_map()
    (analyze,) = (row for row in mounted.rows if row.key.step == "analyze")
    assert analyze.status == table["analyze"][1]
    (step,) = (step for step in mounted.steps if step.step_id == "analyze")
    assert step.status_counts == {"cannot_run": 1}
    assert any(
        (problem.at.part, problem.at.document_pointer)
        == (StudioAnalysisPlace(
            part="analysis", element="bad", name="Saved comparison",
            field="/figure/layers/bounds/style/band_alpha",
        ), "payload.layers.bounds.style.band_alpha")
        for problem in mounted.problems
    )
    assert any(element.name == "profile" and element.status == "waiting" for element in mounted.analysis_elements)


def test_a_status_of_named_steps_reports_only_them_and_the_steps_they_read(tmp_path, backend_at):
    """Caught: a Problem of another step, compiled earlier in the backend, failing a status that does not name it."""
    root = tmp_path / "reaching"
    _, files = write_walkthrough(root)
    _edit(root, files, "velocity-analysis", lambda document: document["operations"]["align"].update(operation="feedbax.unknown"))
    state = backend_at(tmp_path)
    code, _, err = command(state, "status", root)
    assert code == 2 and "feedbax.unknown" in err
    code, out, err = command(state, "status", root, "baseline")
    assert code == 0 and "feedbax.unknown" not in err, err
    assert list(_status_table(out)) == ["baseline"]
    code, out, err = command(state, "status", root, "baseline", "--json")
    assert code == 0 and not err, err
    assert {step["step_id"] for step in json.loads(out)["window_map"]["steps"]} == {"train", "baseline"}
    code, _, err = command(state, "status", root, "report")
    assert code == 2 and "feedbax.unknown" in err


def test_status_does_not_start_a_missing_host(tmp_path):
    root = tmp_path / "saved"
    _, files = write_walkthrough(root)
    host_root = tmp_path / "host"
    with backend(tmp_path, host=HostClient(host_root, interpreter=None)) as state:
        code, out, err = command(state, "status", root)
        assert code == 0 and err
        assert _status_table(out)["train"][1] == "not_run"
        code, out, err = command(state, "status", root, "--json")
    assert code == 0 and not err and json.loads(out)["host_answered"] is False
    assert not host_root.exists()
    assert _files(root) == files
