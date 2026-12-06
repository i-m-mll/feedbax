"""Read PCA and equilibrium products of a trained saved example in Studio."""

from base64 import b64decode

import numpy as np
import pytest
from fastapi.testclient import TestClient

from feedbax.builtins.dynamics_operations import HiddenStatePCAParameters, hidden_state_pca
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.rollout import RAW_STATES_SCHEMA
from feedbax.dataset import Dataset, Variable
from feedbax.contracts.project import Project
from feedbax.contracts.semantic_values import semantic_key
from feedbax.examples import load_shipped_projects
from feedbax.host.light_jobs import dataset_member
from feedbax.jobs import plan_attempt_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import RunKey
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project


@pytest.fixture
def host(inline_host):
    return inline_host


def _dynamics_project():
    project = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task_name = "simple-reaches-task"
    task = project["documents"][task_name]["payload"]
    task["fixed_steps"] = 8
    task["epochs"]["move"]["end"]["length"] = "8 st"
    task["validation_trials"] = dict(list(task["validation_trials"].items())[:2])
    trained = {"step": "train", "checkpoint": "last"}
    task_binding = {"kind": "task", "source": {"document": task_name}}
    project["steps"] = {
        "train": project["steps"]["simple-reaches"],
        "rollout": {
            "label": "Rollout",
            "kind": "evaluate",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 7, "trial_policy": "paired", "trial_set": {"kind": "every_condition"},
            }}},
            "inputs": {"subject": trained},
        },
        "analyze": {
            "label": "Analyze",
            "kind": "analyze",
            "base": {"inline": {
                "inputs": {"states": {"kind": "dataset"}, "model": {"kind": "model"}, "task": {"kind": "task"}},
                "operations": {
                    "pca": {
                        "label": "Pca",
                        "operation": "feedbax.hidden_state_pca",
                        "inputs": {"states": {"input": "states"}},
                        "params": {"state": semantic_key("model", "state", ("cell",), "hidden")},
                    },
                    "roots": {
                        "label": "Roots",
                        "operation": "feedbax.fixed_points",
                        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
                        "params": {"loss_tolerance": 1e-6, "max_updates": 1600},
                    },
                },
                "views": {
                    "pc-plane": {
                        "label": "Pc plane",
                        "inputs": {"trajectory": {"element": "pca", "product": "pca"}},
                        "figure": {
                            "data": ["trajectory"],
                            "layout": {"pc": {"row": 1, "col": 1}},
                            "layers": {"pc-plane": {
                                "role": "trajectory", "panel": "pc", "mark": "line",
                                "group": ["trial"],
                                "select": {"checkpoint": {"index": 0}, "condition": {"index": 0}},
                                "encode": {
                                    "x": {"variable": "scores", "select": {"component": 1}},
                                    "y": {"variable": "scores", "select": {"component": 2}},
                                },
                            }},
                        },
                    },
                },
            }},
            "inputs": {"states": {"step": "rollout"}, "model": trained, "task": task_binding},
        },
    }
    train_config = project["steps"]["train"]["base"]["inline"]["training_config"]
    train_config.update(batch_size=1, replicates=1)
    analysis = project["steps"]["analyze"]["base"]["inline"]
    project["documents"]["dynamics-analysis"] = {"label": "Dynamics analysis", "schema": ANALYSIS_SCHEMA, "payload": analysis}
    project["steps"]["analyze"]["base"] = {"document": "dynamics-analysis"}
    return project


@pytest.mark.parametrize(("axis", "checkpoint"), [("checkpoint", "last"), ("update", [{"every": 1}])])
def test_pca_authoring_offers_only_the_bound_rollout_clock(host, tmp_path, monkeypatch, axis, checkpoint):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    project = _dynamics_project()
    project["steps"]["rollout"]["inputs"]["subject"]["checkpoint"] = checkpoint
    layer = project["documents"]["dynamics-analysis"]["payload"]["views"]["pc-plane"]["figure"]["layers"]["pc-plane"]
    layer["select"] = {axis: {"index": 0}, "condition": {"index": 0}}
    folders = ProjectFolderService(tmp_path / "projects")
    _save_project(folders, "dynamics", Project.model_validate(project))
    with TestClient(create_app(projects_dir=folders.root, automatic_run="off")) as client:
        key = {"variant": "default", "step": "analyze", "row": "default"}
        response = client.post("/api/projects/dynamics/authoring/analyze", json={
            "revision": folders.read("dynamics").revision, "key": key,
        })
        assert response.status_code == 200, response.text
        catalog = response.json()
    pca = catalog["operation_outputs"]["pca"]["pca"]
    assert pca["variables"]["scores"]["dims"] == [axis, "condition", "trial", "state_time", "component"]
    assert {"update", "checkpoint"} & pca["coordinates"].keys() == {axis}


def test_analyze_saved_activity_and_fixed_points_of_trained_example(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    project = _dynamics_project()
    _save_project(ProjectFolderService(tmp_path), "dynamics", Project.model_validate(project))
    url = "/api/projects/dynamics"

    def expect(response, code=200):
        assert response.status_code == code, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = expect(client.get(url))["revision"]

        def window():
            return expect(client.get(f"{url}/train-runs", params={"revision": revision, "window_map": True}))["window_map"]

        def run(*steps):
            selected = {plan_attempt_key(RunKey("default", step, "default")) for step in steps}
            submission = expect(client.post(f"{url}/train-runs", json={
                "revision": revision, "token": token("trained-dynamics-" + "-".join(steps)),
                "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in steps],
            }), 202)
            for item in submission["items"]:
                run_key = item["run_key"].partition("/elements/")[0]
                assert item["disposition"] == ("admitted" if run_key in selected else "reused"), item
                job = wait_until(lambda: (
                    observed if (observed := job_row(host, item["job_id"])) and observed["outcome"] is not None else None
                ))
                assert job["state"] == "succeeded", job["outcome"]

        run("train")
        assert not window()["problems"], window()["problems"]
        run("rollout", "analyze")
        products = {}
        for element in window()["analysis_elements"]:
            (request,) = element["requests"]
            products.update(request["result"]["products"])
        pca = expect(client.get(products["pca"]))
        roots = expect(client.get(products["roots"]))

        def values(product, field):
            return expect(client.get(f"{products[product]}/values", params={"field": field}))["values"]

        basis = np.asarray(values("pca", "basis")).reshape(3, 4)
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=5e-6)
        scores = pca["variables"]["scores"]["dims"]
        assert scores[-4:] == ["condition", "trial", "state_time", "component"]
        assert pca["dimensions"]["trial"] == 2
        assert values("pca", "component") == [1, 2, 3]
        assert len(values("pca", "state_time")) == 9
        assert roots["variables"]["fixed_points"]["dims"][-3:] == ["condition", "candidate", "state_component"]
        accepted = np.asarray(values("roots", "accepted"), dtype=bool).reshape(2, 2)
        residuals = np.asarray(values("roots", "residual")).reshape(2, 2)
        assert np.all(accepted.any(axis=1))
        assert np.all(residuals[accepted] < 1e-6)
        trajectories = np.asarray(values("pca", "scores")).reshape(2, 9, 3)
        traces = expect(client.get(products["figure"]))["data"]
        assert len(traces) == len(trajectories)
        for trace, points in zip(traces, trajectories, strict=True):
            for axis, projected in zip(("x", "y"), points[:, :2].T, strict=True):
                encoded = trace[axis]
                np.testing.assert_allclose(np.frombuffer(b64decode(encoded["bdata"]), dtype=encoded["dtype"]), projected)


_DELAY_STATE = semantic_key("model", "carry", (), "hidden-tap", wire="delayed-hidden")
_LONG_DELAY_STATE = semantic_key("model", "carry", (), "hidden-history", wire="slow-hidden")
_COMPONENT_STATE = semantic_key("model", "state", ("cell",), "hidden")
_TARGET_SIGNAL = semantic_key("task", "output", (), "target_pos")


def _delay_pca_project():
    project = _dynamics_project()
    del project["steps"]["train"]
    model = project["documents"]["point-mass"]["payload"]
    model["interior"]["components"]["cell"]["label"] = "Controller"
    for wire, tap, steps in (("delayed-hidden", "hidden-tap", 1), ("slow-hidden", "hidden-history", 5)):
        model["ports"]["outputs"][wire] = {"label": "Memory", "type": {"shape": [4]}}
        model["interior"]["wires"][wire] = {
            "source": {"owner": "component", "component": "cell", "port": "hidden"},
            "target": {"owner": "outputs", "port": wire},
            "attachments": {tap: {"kind": "delay", "delay": f"{steps} st"}},
        }
    project["steps"]["rollout"]["inputs"] = {
        "subject": {"kind": "initial_model", "source": {"document": "point-mass"}},
        "task": {"kind": "task", "source": {"document": "simple-reaches-task"}},
    }
    analysis = project["documents"]["dynamics-analysis"]["payload"]
    analysis["inputs"] = {"states": {"kind": "dataset"}}
    analysis["views"] = {}
    pca = analysis["operations"]["pca"]
    analysis["operations"] = {
        key: pca | {"label": label, "params": {"state": field, "n_components": 4}}
        for key, label, field in (
            ("pca", "Delayed memory", _DELAY_STATE),
            ("history", "Multi-step memory", _LONG_DELAY_STATE),
            ("target", "Task signal", _TARGET_SIGNAL),
        )
    }
    project["steps"]["analyze"]["inputs"] = {"states": {"step": "rollout"}}
    return project


def test_pca_accepts_a_delayed_state_and_offers_only_vector_states(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    folders = ProjectFolderService(tmp_path / "projects")
    name = "delayed-pca"
    _save_project(folders, name, Project.model_validate(_delay_pca_project()))
    url = f"/api/projects/{name}"

    def expect(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    with TestClient(create_app(projects_dir=folders.root, automatic_run="off")) as client:
        revision = expect(client.get(url))["revision"]
        catalog = expect(client.post(f"{url}/authoring/analyze", json={"revision": revision, "key": key("analyze")}))
        choices = {item["value"]: item["label"] for item in catalog["choices"]["pca"]["state"]["choices"]}
        assert _COMPONENT_STATE in choices
        assert "Controller" in choices[_DELAY_STATE]
        assert _LONG_DELAY_STATE not in choices and _TARGET_SIGNAL not in choices
        problems = expect(client.get(f"{url}/train-runs", params={"revision": revision, "window_map": True}))["window_map"]["problems"]
        assert [(problem["place"]["element"], problem["place"]["field"]) for problem in problems] == [
            ("history", "/params/state"), ("target", "/params/state"),
        ]

        revision = expect(client.patch(url, json={
            "revision": revision, "address": {"kind": "document", "id": "dynamics-analysis"},
            "patches": [{"op": "remove", "path": f"/payload/operations/{key}"} for key in ("history", "target")],
        }))["revision"]
        items = expect(client.post(f"{url}/train-runs", json={
            "revision": revision, "token": token("delay-pca"), "run_keys": [key("rollout"), key("analyze")],
        }), 202)["items"]
        for item in items:
            job = wait_until(lambda: (
                row if (row := job_row(host, item["job_id"])) and row["outcome"] is not None else None
            ))
            assert job["state"] == "succeeded", job["outcome"]
        window = expect(client.get(f"{url}/train-runs", params={"revision": revision, "window_map": True}))["window_map"]
        pca, = [entry for entry in window["analysis_elements"] if entry["name"] == "pca"]
        request, = pca["requests"]
        product = request["result"]["products"]["pca"]
        receipt = next(item for item in items if "/elements/" not in item["run_key"])
        store = ImmutableArtifactBlobProvider(folders.root / name / "results")
        rollout = job_row(host, receipt["job_id"])["outcome"]["store_success"]
        published = SuccessView(store).read_success(ContentObjectRef.model_validate(rollout)).receipt
        with open_stored_dataset(store, dataset_member(published.products["states"][0])) as states:
            samples = np.asarray(states.data(_DELAY_STATE))
            sample_field = states.descriptor.variables[_DELAY_STATE]
            unit = sample_field.dims[-1]
            component = Dataset.from_arrays(
                {_COMPONENT_STATE: Variable.from_field(samples, sample_field, sample_field.dims)},
                coords={name: Variable.from_field(states.data(name), field, field.dims)
                        for name, field in states.descriptor.coords.items()
                        if set(field.dims) <= set(sample_field.dims) and (name == unit or unit not in field.dims)},
                schema_id=RAW_STATES_SCHEMA,
            )
        component_fit = hidden_state_pca(component, HiddenStatePCAParameters(state=_COMPONENT_STATE, n_components=4))

        def values(field):
            return np.asarray(expect(client.get(f"{product}/values", params={"field": field}))["values"])

        bases, scores = values("basis").reshape(4, 4), values("scores").reshape(*samples.shape[:-1], 4)
        np.testing.assert_allclose(scores @ bases + values("mean"), samples, rtol=0, atol=1e-5)
        np.testing.assert_allclose(values("explained_variance"), component_fit.data("explained_variance"), rtol=0, atol=1e-6)


@pytest.mark.parametrize(("units", "kind"), [([10, 20], "int"), (["first", "second"], "text")])
def test_pca_preserves_the_selected_state_unit_coordinate(units, kind):
    state = Dataset.from_arrays(
        {_COMPONENT_STATE: Variable(
            np.arange(12, dtype=float).reshape(1, 2, 3, 2),
            ("condition", "trial", "state_time", "unit"), units="1",
        )},
        coords={"unit": Variable(np.asarray(units), ("unit",), label="Controller units")},
        schema_id=RAW_STATES_SCHEMA,
    )
    result = hidden_state_pca(state, HiddenStatePCAParameters(state=_COMPONENT_STATE, n_components=2))
    assert result.descriptor.coords["hidden_unit"].dtype == kind
    assert result.descriptor.coords["hidden_unit"].label == "Controller units"
    np.testing.assert_array_equal(result.data("hidden_unit"), units)
