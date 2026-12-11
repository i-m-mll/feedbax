"""The Objective of an Analyze can be supplied independently of its saved Model."""

from copy import deepcopy
from typing import Annotated

import jax
import numpy as np
from fastapi.testclient import TestClient
from pydantic import BaseModel

from feedbax.analysis.operation_inputs import SampledTask
from feedbax.analysis.operations import DatasetOutput, OperationDeclaration
from tests.support.application_registry import application_registries, new_application_registry_bundle
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort, JaxOperation, ModelPort, TaskPort
from feedbax.contracts.project import Project
from feedbax.dataset import Dataset, Variable
from feedbax.execution.trial_resolution import PreparedTrialExecution
from feedbax.host.light_jobs import dataset_member
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.plugins.declarations import DistributionSource
from feedbax.runtime.graph import Graph
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.checked_runs import whole_train_runs
from tests.support.host import job_row, token, wait_until
from tests.support.saved_project import save_project
from tests.support.linearize import _port
from tests.support.managed_dynamics_operations import dynamics_project
from tests.support.refusals import placed


class _ProbeParameters(BaseModel):
    pass


_PROBE = DatasetPort(
    schema_ids=("test.objective-probe.v1",),
    variables={"has_objective": FieldDescriptor(dims=(), dtype="bool", label="Has Objective")},
)


def _objective_probe(
    model: Annotated[Graph, ModelPort(label="Model")],
    task: Annotated[SampledTask[PreparedTrialExecution], TaskPort(label="Task")],
    params: _ProbeParameters,
) -> Annotated[Dataset, DatasetOutput("probe", _PROBE, label="Probe")]:
    return Dataset.from_arrays(
        {"has_objective": Variable(np.asarray(task.prepared.objective is not None), ())}, schema_id=_PROBE.schema_ids[0],
    )


def test_loaded_analyze_reads_and_tracks_only_the_objective_its_operation_requests(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)
    raw = dynamics_project()
    train = raw["steps"]["train"]["base"]["inline"]
    train["training_config"]["n_batches"] = 1
    documents = train["trial_documents"]
    objective = documents["objective"]["document"]
    raw["documents"]["score"] = deepcopy(raw["documents"][objective]) | {"label": "Validation score"}
    analysis = raw["documents"]["dynamics-analysis"]["payload"]
    analysis.pop("views")
    analysis["inputs"].pop("states")
    force = _port("plant", "force", "input").model_dump(mode="json")
    command = _port("outputs", "command", "output").model_dump(mode="json")
    linearize = {
        "operation": "feedbax.linearize",
        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
    }
    analysis["operations"] = {
        "scored": linearize | {"label": "Scored", "params": {"inputs": [force], "outputs": ["objective"]}},
        "direct": linearize | {"label": "Direct", "params": {"inputs": [force], "outputs": [command]}},
    }
    analyze = raw["steps"]["analyze"]
    analyze["inputs"].pop("states")
    del raw["steps"]["rollout"]
    loaded = analyze | {
        "label": "Imported analysis",
        "inputs": analyze["inputs"] | {"model": {"kind": "loaded_model", "source": {"document": "imported"}}},
    }
    project = "analysis-objective"
    save_project(ProjectFolderService(tmp_path, application_registries()).root / project, Project.model_validate(raw))
    url = f"/api/projects/{project}"

    def expect(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = expect(client.get(url))["revision"]

        def run(name, *steps):
            items = expect(client.post(f"{url}/train-runs", json={
                "revision": revision, "token": token(name), "run_keys": [key(step) for step in steps],
            }), 202)["items"]
            jobs = {}
            for item in items:
                assert item["disposition"] in ("admitted", "reused"), item
                job = wait_until(lambda: (
                    row if (row := job_row(inline_host, item["job_id"])) and row["outcome"] is not None else None
                ))
                assert job["state"] == "succeeded", job["outcome"]
                jobs[item["job_id"]] = job
            return jobs

        (trained,) = run("train", "train")
        archive = client.post(f"{url}/loaded-models/export", json={
            "revision": revision, "key": key("train"), "job_id": trained, "completed_updates": 1,
        })
        assert archive.status_code == 200, archive.text
        revision = expect(client.post(f"{url}/loaded-models/import", params={
            "revision": revision, "name": "imported", "model": documents["model"]["document"],
        }, content=archive.content, headers={"Content-Type": "application/octet-stream"}), 201)["snapshot"]["revision"]
        revision = expect(client.post(f"{url}/files", json={
            "revision": revision, "files": [{"kind": "step", "id": "loaded", "step": loaded}],
        }), 201)["snapshot"]["revision"]

        def window():
            return whole_train_runs(client, project, revision)["window_map"]

        def operations(view):
            return {(item["key"]["step"], item["name"]): item["requests"][0] for item in view["analysis_elements"]}

        missing = window()
        (problem,) = [problem for problem in missing["problems"] if placed(problem, "step") == "loaded"]
        assert placed(problem, "path") == "inputs.objective"
        assert placed(problem, "part") == {"part": "input", "role": "objective"}
        assert ("loaded", "scored") not in operations(missing)
        assert ("loaded", "direct") in operations(missing)
        assert "objective" in next(step["editors"] for step in missing["steps"] if step["step_id"] == "loaded")
        revision = expect(client.patch(url, json={
            "revision": revision, "address": {"kind": "step", "id": "loaded"},
            "patches": [{"op": "add", "path": "/inputs/objective", "value": {
                "kind": "objective", "source": {"document": "score"},
            }}],
        }))["revision"]
        assert not window()["problems"]
        jobs = run("compare", "analyze", "loaded")
        before = operations(window())

        store = ImmutableArtifactBlobProvider(tmp_path / project / "results")
        results = SuccessView(store)

        def receipt(step):
            job = jobs[before[step, "scored"]["result"]["job_id"]]
            return results.read_success(ContentObjectRef.model_validate(job["outcome"]["store_success"])).receipt

        trained_receipt = receipt("analyze")
        loaded_receipt = receipt("loaded")
        with (
            open_stored_dataset(store, dataset_member(trained_receipt.products["linearisation"][0])) as inherited,
            open_stored_dataset(store, dataset_member(loaded_receipt.products["linearisation"][0])) as explicit,
        ):
            assert np.any(inherited.data("C") != 0)
            for name in ("A", "B", "C", "D"):
                np.testing.assert_allclose(explicit.data(name), inherited.data(name), rtol=0, atol=1e-9)

        revision = expect(client.patch(url, json={
            "revision": revision, "address": {"kind": "document", "id": "score"},
            "patches": [{"op": "replace", "path": "/payload/terms/nn_output/weight", "value": 0.125}],
        }))["revision"]
        edited = operations(window())
        assert edited["loaded", "scored"]["status"] == "stale"
        assert edited["loaded", "scored"]["previous"]["request_id"] == before["loaded", "scored"]["request_id"]
        for address in edited.keys() - {("loaded", "scored")}:
            assert edited[address]["status"] == "succeeded"
            assert edited[address]["request_id"] == before[address]["request_id"]

    registry = new_application_registry_bundle()
    registry.operations.register_declaration(
        _objective_probe,
        OperationDeclaration(settings_model=_ProbeParameters, numerical=JaxOperation(backend="cpu", floating_point_bits=64)),
        key="test.objective_probe", source=DistributionSource("test", "test", "1"),
    )
    probe = registry.operations.resolve("test.objective_probe")
    with jax.enable_x64():
        for receipt in (loaded_receipt, trained_receipt):
            result = run_operation(
                probe, _ProbeParameters(), receipt.inputs, {}, registry=registry, artifacts=store,
            )
            assert not result.data("has_objective").any()
