"""Rename a project document or step, and duplicate and use a document, through Studio's routes."""

from copy import deepcopy
import json

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project_sweep import model_field_path
from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from tests.support.saved_project import save_project
from tests.support.managed_train_fixture import managed_evaluation_step
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.project_history_replay import DECLARATION, replay_body
from tests.support.refusals import placed

PROJECT = "documents"
URL = f"/api/projects/{PROJECT}"
STEPS = ("train", "train-b")
MASS = {
    "composites": [],
    "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
}
MASS_TEXT = model_field_path(ModelAddress.model_validate(MASS))


@pytest.fixture
def studio(tmp_path):
    app = create_app(projects_dir=tmp_path / "projects")
    with TestClient(app) as client:
        folders = app.state.project_folders
        raw = document_project(authored_documents())
        raw["steps"]["train-b"] = deepcopy(raw["steps"]["train"])
        model = raw["documents"]["reach-model"]["payload"]
        controller = model["interior"]["components"]["wrapper"]["interior"]["components"]["controller"]
        controller["interior"]["wires"]["carry"]["attachments"]["carry"]["initial_source"] = {
            "kind": "wire", "source": {"owner": "component", "component": "cell", "port": "hidden"},
        }
        save_project(folders.root / PROJECT, Project.model_validate(raw))
        (folders.root / PROJECT / "presentation.json").write_text(json.dumps({
            "documents": {"reach-model": {"positions": {
                ModelAddress.model_validate({
                    "composites": [], "element": {"kind": "component", "id": "wrapper"},
                }).to_authored_text(): {"x": 1, "y": 2},
            }}},
        }))
        yield client, folders


def _snapshot(client):
    response = client.get(URL)
    assert response.status_code == 200, response.text
    return response.json()


def _command(client, snapshot, command, status=200):
    response = client.post(f"{URL}/members/command", json={
        "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
        "command": command,
    })
    assert response.status_code == status, response.text
    result = response.json()
    if status != 200:
        return result
    snapshot = _snapshot(client)
    members = result["members"]
    assert (members["revision"], members["presentation_revision"]) == (
        snapshot["revision"], snapshot["presentation_revision"],
    )
    return result | {"snapshot": snapshot}


def _requests(folders, revision):
    plan = folders.read_plan(PROJECT, revision=revision).plan
    assert not plan.diagnostics, plan.diagnostics
    return {run.key.step: run.request_id for run in plan.runs}


def _files(folders):
    root = folders.root / PROJECT
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*") if path.is_file() and not path.name.startswith(".")
    }


def _replay(client, before, after):
    prior = {(item["address"]["kind"], item["address"]["id"]): item for item in before["file_revisions"]}
    current = {(item["address"]["kind"], item["address"]["id"]): item for item in after["file_revisions"]}
    addresses = [key for key in prior.keys() | current.keys() if prior.get(key) != current.get(key)]
    if before["declaration"]["authored_revision"] != after["declaration"]["authored_revision"]:
        addresses.append(DECLARATION)
    replay = replay_body(client, after, before, *addresses, url=URL)
    return client.post(f"{URL}/history/replay", json=replay | {
        "presentation": {"before": after["presentation_revision"], "after": before["presentation"]},
    })


def test_service_names_a_new_step_against_its_reviewed_revision(studio):
    client, _ = studio
    root = "/api/projects/names"
    created = client.post("/api/projects", json={"name": "names"})
    assert created.status_code == 201, created.text
    revision = created.json()["snapshot"]["revision"]
    member = {"kind": "step", "step": "train"}
    first = client.post(f"{root}/members/name", json={"revision": revision, "member": member})
    assert first.status_code == 200, first.text
    assert first.json() == {"id": "train", "label": "Train"}
    saved = client.post(f"{root}/files", json={
        "revision": revision,
        "files": [{"kind": "step", "id": first.json()["id"], "step": {
            "kind": "train", "label": first.json()["label"], "base": {"inline": {}},
        }}],
    })
    assert saved.status_code == 201, saved.text
    assert saved.json()["steps"]["train"]["label"] == "Train"
    second = client.post(f"{root}/members/name", json={
        "revision": saved.json()["revision"], "member": member,
    })
    assert second.status_code == 200, second.text
    assert second.json() == {"id": "train-2", "label": "Train 2"}
    assert client.post(f"{root}/members/name", json={"revision": revision, "member": member}).status_code == 409


def test_a_step_using_a_duplicate_diverges_alone(studio):
    client, folders = studio
    snapshot = _snapshot(client)
    original = _requests(folders, snapshot["revision"])
    result = _command(client, snapshot, {"kind": "duplicate", "family": "documents", "member": "task"})
    copy = result["member"]
    assert copy == "task-2"
    assert result["snapshot"]["project"]["documents"][copy] == {
        **snapshot["project"]["documents"]["task"], "label": "Task 2",
    }

    response = client.post(f"{URL}/authoring/documents/choose", json={
        "revision": result["snapshot"]["revision"], "run": {"variant": "default", "step": "train", "row": "default"},
        "role": "task", "document": copy,
    })
    assert response.status_code == 200, response.text
    view = response.json()
    response = client.patch(URL, json={"revision": view["revision"], "files": view["files"]})
    assert response.status_code == 200, response.text
    assert list(response.json()["steps"]) == ["train"]
    used = client.get(URL).json()
    assert used["project"]["steps"]["train"]["base"]["inline"]["trial_documents"]["task"] == {"document": copy}
    assert used["project"]["steps"]["train-b"] == snapshot["project"]["steps"]["train-b"]

    response = client.patch(URL, json={
        "revision": used["revision"], "address": {"kind": "document", "id": copy},
        "patches": [{
            "op": "replace", "path": "/payload/variables/start/value", "value": "[U(-0.35, 0.5), U(-0.3, 0.45)]",
        }],
    })
    assert response.status_code == 200, response.text
    edited = _requests(folders, response.json()["revision"])
    assert edited["train"] != original["train"]
    assert edited["train-b"] == original["train-b"]


def test_a_step_uses_a_duplicated_model_whose_links_and_measures_resolve(studio):
    client, folders = studio
    before = _snapshot(client)
    requests = _requests(folders, before["revision"])
    result = _command(client, before, {"kind": "duplicate", "family": "documents", "member": "reach-model", "name": "arm"})
    assert result["snapshot"]["presentation"]["documents"]["arm"] == before["presentation"]["documents"]["reach-model"]
    files = _files(folders)
    original = json.loads(files["documents/reach-model.json"])
    assert json.loads(files["documents/arm.json"]) == original | {"label": "Reach model 2"}
    run = {"variant": "default", "step": "train-b", "row": "default"}
    response = client.post(f"{URL}/authoring/documents/choose", json={
        "revision": result["snapshot"]["revision"], "run": run,
        "role": "model", "document": "arm",
    })
    assert response.status_code == 200, response.text
    view = response.json()
    response = client.patch(URL, json={"revision": view["revision"], "files": view["files"]})
    assert response.status_code == 200, response.text
    revision = response.json()["revision"]
    trial = response.json()["steps"]["train-b"]["base"]["inline"]["trial_documents"]
    assert trial["model"] == {"document": "arm"} and "model_name" not in trial
    assert trial["task"] == {"document": "task"} and trial["objective"] == {"document": "objective"}
    assert _requests(folders, revision) == requests
    plan = folders.read_plan(PROJECT, revision=revision).plan
    # Model addresses are relative to their document, so the copy's links and measures resolve as the original's.
    assert {run.key.step for run in plan.runs} == {"train", "train-b"}
    assert not plan.diagnostics, plan.diagnostics

    response = client.post(f"{URL}/authoring/trials", json={"revision": revision, "run": run})
    assert response.status_code == 200, response.text
    authored = response.json()
    assert authored["model"] == "arm" and not authored["problems"]


def test_choosing_a_document_of_another_role_is_refused(studio):
    client, _ = studio
    response = client.post(f"{URL}/authoring/documents/choose", json={
        "revision": _snapshot(client)["revision"], "run": {"variant": "default", "step": "train", "row": "default"},
        "role": "model", "document": "task",
    })
    assert response.status_code == 422, response.text



@pytest.fixture
def evaluated(tmp_path):
    app = create_app(projects_dir=tmp_path / "projects")
    with TestClient(app) as client:
        folders = app.state.project_folders
        raw = document_project(authored_documents(), evaluation=True)
        target = "steps.train.base.inline.training_config.batch_size"
        raw["sweep"] = {"axes": {"batch": {"values": {
            name: {"value": value, "patches": {target: {"value": value}}} for name, value in (("nominal", 4), ("heavy", 8))
        }}}}
        raw["steps"]["train"]["group"] = ["fitting"]
        save_project(folders.root / PROJECT, Project.model_validate(raw))
        (folders.root / PROJECT / "presentation.json").write_text(
            '{"steps": {"train": {"sweep_order": ["batch"]}}}\n',
        )
        yield client, folders


def _step_requests(folders, revision):
    plan = folders.read_plan(PROJECT, revision=revision).plan
    assert not plan.diagnostics, plan.diagnostics
    return {(run.key.variant, run.key.step, run.key.row): run.request_id for run in plan.runs}


def test_a_step_duplicate_shares_its_sources_requests_until_it_differs(evaluated):
    client, folders = evaluated
    before = _snapshot(client)
    files = _files(folders)
    requests = _step_requests(folders, before["revision"])

    result = _command(client, before, {"kind": "duplicate", "family": "steps", "member": "train"})
    after = result["snapshot"]
    assert result["member"] == "train-2"
    steps = after["project"]["steps"]
    assert steps["train"] == before["project"]["steps"]["train"]
    assert steps["train-2"] == steps["train"] | {"label": "Train 2"}
    assert set(after["project"]["documents"]) == set(before["project"]["documents"])
    assert after["presentation"]["steps"]["train-2"] == before["presentation"]["steps"]["train"]
    duplicated = _step_requests(folders, after["revision"])
    variants = {variant for variant, _, _ in requests}
    assert len(variants) == 2
    # The project's sweep patches the copy as it patches its source, so each variant's copy is the source's request.
    for (variant, step, row), request in requests.items():
        assert duplicated[variant, step, row] == request
        if step == "train":
            assert duplicated[variant, "train-2", row] == request
    assert json.loads(_files(folders)["steps/train-2.json"]) == json.loads(files["steps/train.json"]) | {"label": "Train 2"}

    # One Undo removes the step.
    response = _replay(client, before, after)
    assert response.status_code == 200, response.text
    restored = _snapshot(client)
    assert restored["project"] == before["project"]
    assert response.json()["revision"] == restored["revision"]
    assert _files(folders).keys() == files.keys()

    again = _command(client, restored, {"kind": "duplicate", "family": "steps", "member": "train"})["snapshot"]
    response = client.patch(URL, json={
        "revision": again["revision"], "address": {"kind": "step", "id": "train-2"},
        "patches": [{"op": "replace", "path": "/base/inline/training_config/n_batches", "value": 3}],
    })
    assert response.status_code == 200, response.text
    edited = _step_requests(folders, response.json()["revision"])
    assert {key: edited[key] for key in requests} == requests
    assert all(edited[variant, "train-2", row] != request for (variant, step, row), request in requests.items() if step == "train")


def test_a_duplicate_of_a_continuation_is_named_for_its_kind_and_continues_its_parent(evaluated):
    client, folders = evaluated
    before = _snapshot(client)
    requests = _step_requests(folders, before["revision"])

    result = _command(client, before, {"kind": "duplicate", "family": "steps", "member": "baseline"})
    assert result["member"] == "evaluate"
    assert result["snapshot"]["project"]["steps"]["evaluate"]["inputs"]["subject"] == {"step": "train", "checkpoint": "last"}
    duplicated = _step_requests(folders, result["snapshot"]["revision"])
    assert {key: duplicated[key] for key in requests} == requests
    assert {(variant, row): request for (variant, step, row), request in duplicated.items() if step == "evaluate"} == {
        (variant, row): request for (variant, step, row), request in requests.items() if step == "baseline"
    }


MASS_POINTER = "/interior/components/plant/fields/mass"


@pytest.fixture
def based(tmp_path):
    """`train` reads `reach-model`; `train-b` reads `model-2`, based on it with a heavier plant."""
    app = create_app(projects_dir=tmp_path / "projects")
    with TestClient(app) as client:
        folders = app.state.project_folders
        raw = document_project(authored_documents())
        raw["documents"]["model-2"] = {
            "label": "Model 2",
            "schema": raw["documents"]["reach-model"]["schema"], "base": {"document": "reach-model"},
            "differences": {MASS_POINTER: {"value": 3.0}},
        }
        raw["steps"]["train-b"] = deepcopy(raw["steps"]["train"])
        raw["steps"]["train-b"]["base"]["inline"]["trial_documents"]["model"] = {"document": "model-2"}
        save_project(folders.root / PROJECT, Project.model_validate(raw))
        yield client, folders


def _change_base(client, folders):
    """Change a value of `reach-model` that `model-2` inherits, and return the new revision."""
    raw = _snapshot(client)["project"]
    readout = raw["documents"]["reach-model"]["payload"]["interior"]["components"]["wrapper"]["interior"][
        "components"]["controller"]["interior"]["components"]["readout"]
    readout["fields"]["use_bias"] = False
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    return _snapshot(client)["revision"]


def _point(client, snapshot, step, document):
    response = client.patch(URL, json={
        "revision": snapshot["revision"], "address": {"kind": "step", "id": step},
        "patches": [{"op": "replace", "path": "/base/inline/trial_documents/model", "value": {"document": document}}],
    })
    assert response.status_code == 200, response.text
    return response.json()


def test_detach_keeps_requests_and_stops_following_the_base(based):
    client, folders = based
    before = _snapshot(client)
    requests = _requests(folders, before["revision"])
    assert requests["train"] != requests["train-b"]

    after = _command(client, before, {"kind": "detach", "member": "model-2"})["snapshot"]
    detached = after["project"]["documents"]["model-2"]
    assert "base" not in detached and detached["payload"]["interior"]["components"]["plant"]["fields"]["mass"] == 3.0
    assert _requests(folders, after["revision"]) == requests

    edited = _requests(folders, _change_base(client, folders))
    assert edited["train"] != requests["train"] and edited["train-b"] == requests["train-b"]
    _command(client, _snapshot(client), {"kind": "detach", "member": "model-2"}, 422)


def test_duplicate_of_a_based_document_is_a_root_with_its_content(based):
    client, folders = based
    before = _snapshot(client)
    requests = _requests(folders, before["revision"])
    result = _command(client, before, {"kind": "duplicate", "family": "documents", "member": "model-2"})
    assert result["member"] == "model-3"
    copied = result["snapshot"]["project"]["documents"]["model-3"]
    assert "base" not in copied and copied["label"] == "Model 3"
    pointed = _point(client, result["snapshot"], "train-b", "model-3")
    assert _requests(folders, pointed["revision"]) == requests
    # The copy is unrelated to `reach-model`, whose later changes do not reach it.
    edited = _requests(folders, _change_base(client, folders))
    assert edited["train"] != requests["train"] and edited["train-b"] == requests["train-b"]


def test_a_document_label_changes_no_key_reference_or_request(based):
    client, folders = based
    before = _snapshot(client)
    requests = _requests(folders, before["revision"])
    files = _files(folders)
    labelled = _command(client, before, {"kind": "rename", "family": "documents", "member": "reach-model", "label": "Arm"})
    after = labelled["snapshot"]
    assert labelled["member"] == "reach-model"
    assert after["project"]["documents"]["reach-model"]["label"] == "Arm"
    assert after["project"]["documents"]["model-2"]["base"] == {"document": "reach-model"}
    assert after["project"]["documents"]["model-2"]["label"] == "Model 2"
    assert _requests(folders, after["revision"]) == requests
    assert {name for name, data in _files(folders).items() if files.get(name) != data} == {"documents/reach-model.json"}

    variant = _command(client, after, {"kind": "rename", "family": "documents", "member": "model-2", "label": "Heavy"})
    detached = _command(client, variant["snapshot"], {"kind": "detach", "member": "model-2"})["snapshot"]
    assert detached["project"]["documents"]["model-2"]["label"] == "Heavy"
    _command(client, detached, {"kind": "rename", "family": "documents", "member": "reach-model", "label": None}, 500)
    assert _snapshot(client)["project"]["documents"]["reach-model"]["label"] == "Arm"
    assert _requests(folders, detached["revision"]) == requests


def test_detach_stores_a_problem_for_the_evaluation_that_loses_its_model_base(based):
    client, folders = based
    raw = _snapshot(client)["project"]
    raw["steps"]["baseline"] = managed_evaluation_step("train")
    raw["steps"]["baseline"]["base"]["inline"]["trial_documents"] = {"model": {"document": "model-2"}}
    # A based document no evaluation's relation passes through may be detached.
    raw["documents"]["model-4"] = deepcopy(raw["documents"]["model-2"])
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    snapshot = _snapshot(client)
    assert not folders.read_plan(PROJECT, revision=snapshot["revision"]).plan.diagnostics
    detached = _command(client, snapshot, {"kind": "detach", "member": "model-2"})
    saved = _snapshot(client)
    assert "base" not in saved["project"]["documents"]["model-2"]
    assert any(
        placed(item, "step") == "baseline" and placed(item, "path") == "payload.trial_documents.model"
        for item in detached["problems"]
    )
    state = client.post(f"{URL}/model/evaluate-model", json={
        "revision": saved["revision"], "scope": {"kind": "step"},
        "run": {"variant": "default", "step": "baseline", "row": "default"},
    })
    assert state.status_code == 200, state.text
    assert state.json().get("resolved_model") is None
    assert any(placed(item, "path") == "payload.trial_documents.model" for item in state.json()["problems"])
    assert any(run.key.step == "train" for run in folders.read_plan(PROJECT, revision=saved["revision"]).plan.runs)


def _train_reads(client, snapshot, trial_documents):
    """Save ``trial_documents`` as step ``train``'s slots; the revision saved."""
    response = client.patch(URL, json={
        "revision": snapshot["revision"], "address": {"kind": "step", "id": "train"},
        "patches": [{"op": "replace", "path": "/base/inline/trial_documents", "value": trial_documents}],
    })
    assert response.status_code == 200, response.text
    return response.json()["revision"]


def _choose(client, revision, role, document):
    """Choose ``document`` as ``train``'s ``role`` and save it; the revision saved."""
    response = client.post(f"{URL}/authoring/documents/choose", json={
        "revision": revision, "run": {"variant": "default", "step": "train", "row": "default"},
        "scope": {"kind": "step"}, "role": role, "document": document,
    })
    assert response.status_code == 200, response.text
    view = response.json()
    response = client.patch(URL, json={"revision": view["revision"], "files": view["files"]})
    assert response.status_code == 200, response.text
    return response.json()


def _train_problems(folders, revision):
    plan = folders.read_plan(PROJECT, revision=revision).plan
    return {problem.path for problem in plan.diagnostics if problem.step == "train"}, plan


def test_a_train_with_only_a_model_takes_another_model_and_keeps_its_missing_objective(studio):
    client, folders = studio
    snapshot = _command(client, _snapshot(client), {
        "kind": "duplicate", "family": "documents", "member": "reach-model", "name": "arm",
    })["snapshot"]
    revision = _train_reads(client, snapshot, {"model": {"document": "reach-model"}})
    paths, _ = _train_problems(folders, revision)
    assert "payload.trial_documents.objective" in paths and "payload.trial_documents" not in paths

    saved = _choose(client, revision, "model", "arm")
    assert saved["steps"]["train"]["base"]["inline"]["trial_documents"]["model"] == {"document": "arm"}
    paths, _ = _train_problems(folders, saved["revision"])
    assert "payload.trial_documents.objective" in paths and "payload.trial_documents" not in paths


def test_a_train_with_only_a_model_is_completed_by_choosing_its_task_and_objective(studio):
    client, folders = studio
    revision = _train_reads(client, _snapshot(client), {"model": {"document": "reach-model"}})
    revision = _choose(client, revision, "task", "task")["revision"]
    revision = _choose(client, revision, "objective", "objective")["revision"]
    paths, plan = _train_problems(folders, revision)
    assert not paths
    assert "train" in {run.key.step for run in plan.runs}


def test_a_wrong_typed_objective_member_is_a_problem_at_that_member(studio):
    client, folders = studio
    snapshot = _snapshot(client)
    objective = deepcopy(snapshot["project"]["documents"]["objective"]["payload"])
    (term,) = objective["terms"]
    objective["terms"][term]["window"] = 3
    revision = _train_reads(client, snapshot, {
        "model": {"document": "reach-model"}, "task": {"document": "task"}, "objective": objective,
        "input_bindings": {"task-input": "target_pos"},
    })
    paths, _ = _train_problems(folders, revision)
    assert f"payload.trial_documents.objective.terms.{term}.window" in paths, paths
    assert "payload.trial_documents" not in paths


def test_trial_authoring_does_not_choose_documents(studio):
    client, _ = studio
    response = client.post(f"{URL}/authoring/trials", json={
        "revision": _snapshot(client)["revision"], "run": {"variant": "default", "step": "train", "row": "default"},
        "change": {"kind": "select_document", "role": "model", "document": "reach-model"},
    })
    assert set(response.json()) == {"defect"}, response.text
