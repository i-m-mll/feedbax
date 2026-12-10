"""Builders shared by the tests of portable loaded model."""

from feedbax.contracts.project import LoadedModelDocument, Project
from feedbax.examples import load_shipped_projects
from tests import test_model_archive
from tests.support.managed_train_fixture import managed_evaluation_step
from tests.support.saved_project import save_project

archive_bundle = test_model_archive.native_archive


def seed(folders, name):
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    train = raw["steps"]["simple-reaches"]
    subject = {"kind": "loaded_model", "source": {"document": "portable"}}
    train["inputs"] = {"checkpoint": subject}
    payload = train["base"]["inline"]
    payload["checkpoint_initialization"] = "initialize_from"
    payload["training_config"] = {"n_batches": 1, "batch_size": 2, "replicates": 2}
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["fixed_steps"] = 8
    task["epochs"]["move"]["end"]["length"] = "8 st"
    task["validation_trials"] = dict(list(task["validation_trials"].items())[:1])
    evaluate = managed_evaluation_step("unused")
    evaluate["inputs"] = {
        "subject": subject,
        "task": {"kind": "task", "source": payload["trial_documents"]["task"]},
    }
    save_project(folders.root / name, Project.model_validate({"documents": raw["documents"], "steps": {
        "evaluate": evaluate, "train": train,
    }}))


def expect(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def load(client, project, raw, *, name="portable", model="point-mass", revision=None):
    url = f"/api/projects/{project}"
    revision = revision or expect(client.get(url))["revision"]
    return client.post(f"{url}/loaded-models/import", params={
        "revision": revision, "name": name, "model": model,
    }, content=raw, headers={"Content-Type": "application/octet-stream"})


def _loaded(imported, name="portable"):
    return LoadedModelDocument.model_validate(imported["snapshot"]["project"]["documents"][name]["payload"])


def check_plan(folders, name):
    settled = folders.read_plan(name, revision=None)
    plan = settled.plan
    assert not plan.diagnostics, plan.diagnostics
    assert {row.key.step for row in plan.runs} == {"evaluate", "train"}
    assert all(not row.problems for row in plan.runs), [(row.key, row.problems) for row in plan.runs]
    return settled
