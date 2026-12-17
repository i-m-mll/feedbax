"""Builders shared by the tests of model document edits."""

from pathlib import Path

from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.contracts.project_io import load_text_project
from feedbax.contracts.project_resolution import compose_document
from feedbax.planner.project_plan import compile_project
from feedbax.web.app import create_app
from tests.support.evaluate_documents import MASS
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries

URL = "/api/projects/reach"


PLANT = {"composites": [], "element": {"kind": "component", "id": "plant"}}


class _Project:
    def __init__(self, tmp_path: Path, data: dict):
        self.root = tmp_path / "reach"
        save_project(self.root, Project.model_validate(data), name="reach")
        self.client = TestClient(create_app(projects_dir=tmp_path))

    def snapshot(self):
        response = self.client.post(URL + "/op/readProject", json={})
        assert response.status_code == 200, response.text
        return response.json()

    def project(self) -> Project:
        return load_text_project(self.root).project

    def plan(self):
        return compile_project(self.project(), application_registries())

    def ids(self):
        return {run.key.step: run.request_id for run in self.plan().runs}

    def run(self, step):
        row = next(row for row in self.plan().rows if row.key.step == step)
        return {"variant": row.key.variant, "step": step, "row": row.key.row}

    def reads(self, step, slot="model"):
        row = next(row for row in self.plan().rows if row.key.step == step)
        return row.document_ids[f"payload.trial_documents.{slot}"]

    def composed(self, name):
        return compose_document(self.project().documents.get, name).payload

    def model_edit(self, operation, *, step=None, chosen=(), files=(), document="model", choice=None):
        snapshot = self.snapshot()
        return self.client.post(f"{URL}/op/editModel", json={
            "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
            "document": document, "command": {"operation": operation}, "chosen_steps": list(chosen),
            "files": list(files), "store_choice": choice, **({"step": step} if step else {}),
        })

    def edit(self, operation, *, store=None, **scope):
        response = self.model_edit(operation, **scope)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        if store is not None:
            assert result["status"] == "asked", result
            selected = next(option for option in result["store_choices"] if option["kind"] == store)
            response = self.model_edit(operation, **scope, choice=selected["id"])
            assert response.status_code == 200, response.text
            result = response.json()["result"]
        assert result["status"] == "applied", result
        return result

    def fields(self, step, edit, document="model", **body):
        response = self.client.post(f"{URL}/op/readModelFields", json={
            "revision": self.snapshot()["revision"], "document": document, "owner": PLANT, "run": self.run(step),
            "address": MASS, "edit": edit, **body,
        })
        assert response.status_code == 200, response.text
        return response.json()
