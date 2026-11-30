"""Analyze real saved weights from the shipped reaching example."""

import numpy as np
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_linearize import _port
from tests.test_managed_dynamics_operations import _dynamics_project


def test_linear_operations_on_a_trained_shipped_model(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)

    project = _dynamics_project()
    project["steps"]["train"]["base"]["inline"]["training_config"]["replicates"] = 2
    del project["steps"]["rollout"]
    document = project["documents"]["dynamics-analysis"]["payload"]
    force = _port("plant", "force", "input").model_dump(mode="json")
    command = _port("outputs", "command", "output").model_dump(mode="json")
    trial = {
        "label": "Trial transition", "operation": "feedbax.linearize",
        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
        "params": {"inputs": [force], "outputs": [command, "objective"]},
    }
    document["inputs"].pop("states")
    document["operations"] = {
        "trial": trial,
        "frozen": trial | {
            "label": "Frozen transition",
            "params": trial["params"] | {"about": 3, "outputs": [command]},
        },
        "induced": {
            "label": "Trial gain", "operation": "feedbax.induced_gain",
            "inputs": {"linearisation": {"element": "trial", "product": "linearisation"}},
        },
        "peak": {
            "label": "Frozen gain", "operation": "feedbax.peak_gain",
            "inputs": {"linearisation": {"element": "frozen", "product": "linearisation"}},
        },
    }
    document.pop("views")
    project["steps"]["analyze"]["inputs"].pop("states")
    _save_project(ProjectFolderService(tmp_path), "reaching-analysis", Project.model_validate(project))
    url = "/api/projects/reaching-analysis"

    def expect(response, code=200):
        assert response.status_code == code, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = expect(client.get(url))["revision"]

        def run(step, *, reused=()):
            result = expect(client.post(f"{url}/train-runs", json={
                "revision": revision, "token": token("linear-" + step),
                "run_keys": [{"variant": "default", "step": step, "row": "default"}],
            }), 202)
            assert tuple(item["job_id"] for item in result["items"] if item["disposition"] == "reused") == reused
            admitted = [item for item in result["items"] if item["disposition"] != "reused"]
            assert admitted, result
            for item in admitted:
                assert item["disposition"] == "admitted", item
                row = wait_until(lambda: (
                    row if (row := job_row(host, item["job_id"])) and row["outcome"] is not None else None
                ))
                assert row["state"] == "succeeded", row["outcome"]
            return tuple(item["job_id"] for item in admitted)

        train = run("train")
        assert len(train) == 1
        run("analyze", reused=train)
        window = expect(client.get(f"{url}/train-runs", params={"revision": revision, "window_map": True}))["window_map"]
        assert not window["problems"], window["problems"]
        products = {
            element["name"]: element["requests"][0]["result"]["products"]
            for element in window["analysis_elements"]
        }

        def values(element, product, field):
            return expect(client.get(f"{products[element][product]}/values", params={"field": field}))["values"]

        assert values("trial", "linearisation", "step") == list(range(8))
        assert values("frozen", "linearisation", "step") == [3]
        assert any(address.startswith("objective:") for address in values("trial", "linearisation", "output"))
        assert len(values("trial", "linearisation", "replicate")) == 2
        assert len(values("trial", "linearisation", "member")) == 2
        assert np.all(np.asarray(values("induced", "gain", "gamma")) > 0)
        worst = np.asarray(values("induced", "gain", "worst_input")).reshape(2, 2, 8, 2)
        np.testing.assert_allclose(np.linalg.norm(worst, axis=(2, 3)), 1, rtol=0, atol=1e-10)
        assert np.all(np.asarray(values("peak", "gain", "spectral_radius")) >= 0)
