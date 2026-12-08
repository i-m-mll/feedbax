"""Equilibria and stability of an authored linear transition."""

import jax
import numpy as np
import pytest

from feedbax.analysis.operations import computed
from feedbax.analysis.linear_dataset import linearization_dataset
from feedbax.analysis.operation_inputs import sample_operation_task
from feedbax.application.composition import load_application
from feedbax.builtins.dynamics_operations import FixedPointParameters, fixed_points
from feedbax.builtins.linear_operations import (
    InducedGainParameters, LinearizeFixedPointsParameters, LinearizeParameters, SpectrumParameters,
    induced_gain, linearize, linearize_fixed_points, spectrum,
)
from feedbax.contracts.retained_state import STATE_FIELD
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.dataset import Dataset, Variable
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.linear import Linearization, StateCoordinates
from tests.support.checked_runs import whole_train_runs
from tests.test_linearize import _port


@pytest.fixture
def host(inline_host):
    return inline_host


def _model():
    def plant(label, a, b, x):
        return {
            "kind": "leaf", "label": label, "type": "feedbax.LinearStateSpace", "revision": 3,
            "fields": {
                "A": [[a]], "B": [[b]], "initial_state": [x],
                "pos_slice": [0, 1], "vel_slice": [1, 1], "discretization": "euler",
            },
        }

    def component(name, port):
        return {"owner": "component", "component": name, "port": port}

    return {
        "step_seconds": "100 ms",
        "ports": {
            "inputs": {"force": {"label": "force", "type": {"shape": [1]}}},
            "outputs": {
                "position": {"label": "Position", "type": {"shape": [1]}},
                "leader-state": {"label": "Leader position", "type": {"shape": [1]}},
            },
        },
        "interior": {
            "components": {
                "follower": plant("Follower", -5, 10, 1),
                "leader": plant("Leader", 2, 10, 2),
            },
            "wires": {
                "force": {"source": {"owner": "inputs", "port": "force"}, "target": component("leader", "force")},
                "coupling": {"source": component("leader", "state"), "target": component("follower", "force")},
                "read-leader": {
                    "source": component("leader", "state"), "target": {"owner": "outputs", "port": "leader-state"},
                },
                "read": {"source": component("follower", "state"), "target": {"owner": "outputs", "port": "position"}},
            },
        },
    }


def _task():
    return {
        "id": "drive",
        "variables": {},
        "fixed_steps": 2,
        "epochs": {"drive": {"label": "Drive", "end": {"kind": "rest"}}},
        "signals": {"force": {
            "label": "force", "type": {"base": "real", "shape": [1]},
            "cells": {"drive": {"first_epoch": "drive", "last_epoch": "drive", "value": "vector(0)"}},
        }},
    }


def _pair(*, model=None, task=None):
    bundle = load_application().bundle
    pair = compile_trial_execution(
        StoredModelDocument.model_validate(model or _model()).lower(), StoredTaskDocument.model_validate(task or _task()).lower(),
        bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
    )
    assert isinstance(pair, PreparedTrialExecution), pair
    return pair


_FOLLOWER = semantic_key("model", "state", ("follower",), "vector")
_LEADER = semantic_key("model", "state", ("leader",), "vector")


def test_holding_a_state_solves_only_the_remaining_residual():
    with jax.enable_x64(True):
        pair = _pair()
        roots = computed(fixed_points(pair.executable.graph, sample_operation_task(pair, seed=0), FixedPointParameters(
            held_states=(_LEADER,), max_updates=1200, loss_tolerance=1e-12,
        )))
    assert roots.data("accepted").item()
    row = dict(zip(roots.data(STATE_FIELD), roots.data("fixed_points")[0, 0], strict=True))
    assert row[_LEADER] == 2
    np.testing.assert_allclose(row[_FOLLOWER], 4, atol=2e-6, rtol=0)


def test_spectrum_linearizes_each_finite_root_and_selects_the_principal_block():
    with jax.enable_x64(True):
        pair = _pair(task=_validation_task())
        sampled = sample_operation_task(pair, seed=0)
        roots = computed(fixed_points(pair.executable.graph, sampled, FixedPointParameters(max_updates=1800)))
        settings = LinearizeFixedPointsParameters(
            inputs=(_port("inputs", "force", "input"),),
            outputs=(_port("outputs", "leader-state", "output"),),
        )
        all_finite = linearize_fixed_points(pair.executable.graph, sampled, roots, settings)
        unmasked = spectrum(all_finite, SpectrumParameters())
        restricted = spectrum(all_finite, SpectrumParameters(states=(_FOLLOWER,)))

        fields = roots.descriptor
        finite = np.array(roots.data("finite"), copy=True)
        assert finite.all()
        finite[0, 0] = False
        masked_roots = Dataset.from_arrays(
            {name: Variable.from_field(finite if name == "finite" else roots.data(name), field, field.dims)
             for name, field in fields.variables.items()},
            coords={name: Variable.from_field(roots.data(name), field, field.dims) for name, field in fields.coords.items()},
            attrs=fields.attrs, schema_id=fields.schema_id,
        )
        transition = linearize_fixed_points(pair.executable.graph, sampled, masked_roots, settings)
        masked = spectrum(transition, SpectrumParameters())

    assert unmasked.descriptor.variables["eigenvalue_real"].dims == ("condition", "candidate", "eigenvalue")
    expected = np.broadcast_to([1.2, .5], (3, 3, 2))
    np.testing.assert_allclose(unmasked.data("eigenvalue_real"), expected, atol=1e-6)
    np.testing.assert_allclose(unmasked.data("eigenvalue_imag"), 0, atol=1e-6)
    np.testing.assert_allclose(unmasked.data("spectral_radius"), 1.2, atol=1e-6)
    np.testing.assert_array_equal(unmasked.data("outside_count"), np.ones((3, 3)))
    np.testing.assert_allclose(restricted.data("eigenvalue_real"), np.full((3, 3, 1), .5), atol=1e-6)
    for name in ("A", "B", "C", "D"):
        assert np.isnan(transition.data(name)[0, 0]).all()
        np.testing.assert_array_equal(transition.data(name)[finite], all_finite.data(name)[finite])
    assert np.isnan(masked.data("eigenvalue_real")[0, 0]).all()
    assert np.isnan(masked.data("spectral_radius")[0, 0])
    assert masked.data("outside_count")[0, 0] == 0


def test_spectrum_reports_real_and_imaginary_components_of_rotating_modes():
    with jax.enable_x64(True):
        transition = linearization_dataset(Linearization(
            A=np.array([[0, -1.1, 0], [1.1, 0, 0], [0, 0, .75]]),
            B=np.zeros((3, 1)), C=np.zeros((1, 3)), D=np.zeros((1, 1)),
            layout=(StateCoordinates(_FOLLOWER, (3,), 0, 3),), states=np.zeros((1, 3)), outputs=np.zeros((1, 1)), steps=(0,), dt=.1,
            input_coordinates=("Drive",), output_coordinates=("Response",),
        ))
        modes = spectrum(transition, SpectrumParameters())
    np.testing.assert_allclose(modes.data("eigenvalue_real"), [[0, 0, .75]], atol=1e-12)
    np.testing.assert_allclose(np.sort(modes.data("eigenvalue_imag")[0, :2]), [-1.1, 1.1], atol=1e-12)
    np.testing.assert_array_equal(modes.data("outside_count"), [2])


def _validation_task():
    task = _task()
    task["variables"] = {"bias": {"label": "Force bias", "type": {"base": "real"}, "value": 0}}
    task["signals"]["force"]["cells"]["drive"]["value"] = "vector(bias)"
    task["validation_trials"] = {
        name: {"label": name, "variables": {"bias": bias}}
        for name, bias in (("lowest", -.3), ("middle", .1), ("highest", .7))
    }
    return task


def test_linearization_and_induced_gain_keep_each_validation_member():
    with jax.enable_x64(True):
        pair = _pair(task=_validation_task())
        transitions = computed(linearize(pair.executable.graph, sample_operation_task(pair), LinearizeParameters(
            inputs=(_port("inputs", "force", "input"),),
            outputs=(_port("outputs", "leader-state", "output"),),
            about=0,
        )))
        gains = induced_gain(transitions, InducedGainParameters())
    np.testing.assert_allclose(transitions.data("nominal_output")[:, 0, 0], [2.1, 2.5, 3.1], atol=1e-9, rtol=0)
    np.testing.assert_allclose(transitions.data("D"), np.ones((3, 1, 1, 1)), atol=1e-9, rtol=0)
    np.testing.assert_allclose(gains.data("gamma"), [1, 1, 1], atol=1e-9, rtol=0)


def test_loaded_replicas_keep_finite_candidates_with_different_acceptance(host, tmp_path, monkeypatch):
    import equinox as eqx
    import jax.numpy as jnp
    from fastapi.testclient import TestClient

    from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
    from feedbax.contracts.project import Project
    from feedbax.contracts.rollout_dataset import trial_variable_key
    from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
    from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
    from feedbax.web.app import create_app
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.host import job_row, token, wait_until
    from tests.support.native_model_archive import publish_model_archive
    from tests.test_canonical_evaluate_admission import _save_project

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    host.policy(compute=1, light=1)

    model, task = _model(), _task()
    model["interior"]["components"]["drive"] = {
        "kind": "leaf", "label": "Drive", "type": "feedbax.Linear",
        "fields": {"output_size": 1, "use_bias": False, "initialization": "zeros"},
    }
    for plant in ("leader", "follower"):
        model["interior"]["components"][plant]["fields"]["initial_state"] = [0]
    wires = model["interior"]["wires"]
    wires["force"]["target"] = {"owner": "component", "component": "drive", "port": "input"}
    wires["drive-force"] = {
        "source": {"owner": "component", "component": "drive", "port": "output"},
        "target": {"owner": "component", "component": "leader", "port": "force"},
    }
    task["variables"] = {"bias": {"label": "Drive magnitude", "type": {"base": "real"}, "value": "U(0.5, 1.5)"}}
    task["signals"]["force"]["cells"]["drive"]["value"] = "vector(bias)"

    def driven(graph):
        weight = graph.nodes["drive"].layer.weight
        return eqx.tree_at(lambda model: model.nodes["drive"].layer.weight, graph, jnp.full_like(weight, 2.0))

    registry = load_application().bundle
    _, _, archive, _ = publish_model_archive(
        StoredModelDocument.model_validate(model).lower(registry.components),
        StoredTaskDocument.model_validate(task).lower(),
        registry, tmp_path / "checkpoints",
        input_bindings={"force": "force"}, second_replica=driven, replica_ids=("zero", "driven"),
    )

    step_inputs = {"model": {"input": "model"}, "task": {"input": "task"}}
    documents = {
        "pair": {"label": "Coupled states", "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "payload": model},
        "drive": {"label": "Drive task", "schema": STORED_TASK_DOCUMENT_SCHEMA_ID, "payload": task},
        "stability": {"label": "Stability", "schema": ANALYSIS_SCHEMA, "payload": {
            "inputs": {"model": {"kind": "model"}, "task": {"kind": "task"}},
            "operations": {
                "roots": {
                    "label": "Roots", "operation": "feedbax.fixed_points",
                    "inputs": step_inputs, "params": {"max_updates": 1, "loss_tolerance": 1e-12},
                },
                "jacobians": {
                    "label": "Jacobians", "operation": "feedbax.linearize_fixed_points",
                    "inputs": step_inputs | {"roots": {"element": "roots", "product": "roots"}},
                    "params": {
                        "inputs": [_port("inputs", "force", "input").model_dump(mode="json")],
                        "outputs": [_port("outputs", "leader-state", "output").model_dump(mode="json")],
                    },
                },
                "spectrum": {
                    "label": "Modes", "operation": "feedbax.spectrum",
                    "inputs": {"linearisation": {"element": "jacobians", "product": "linearisation"}},
                },
            },
        }},
    }
    operations = documents["stability"]["payload"]["operations"]
    operations["roots-other"] = operations["roots"] | {
        "label": "Other roots", "params": operations["roots"]["params"] | {"seed": 13},
    }
    operations["jacobians-other"] = operations["jacobians"] | {
        "label": "Other Jacobians",
        "inputs": step_inputs | {"roots": {"element": "roots-other", "product": "roots"}},
    }
    project = Project.model_validate({"documents": documents, "steps": {"analyze": {
        "label": "Analyze", "kind": "analyze", "base": {"document": "stability"},
        "inputs": {
            "model": {"kind": "loaded_model", "source": {"document": "ensemble"}},
            "task": {"kind": "task", "source": {"document": "drive"}},
        },
    }}})
    _save_project(ProjectFolderService(tmp_path / "projects"), "stability", project)
    url = "/api/projects/stability"

    def expect(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path / "projects", automatic_run="off")) as client:
        revision = expect(client.get(url))["revision"]
        imported = expect(client.post(f"{url}/loaded-models/import", params={
            "revision": revision, "name": "ensemble", "model": "pair",
        }, content=archive, headers={"Content-Type": "application/octet-stream"}), 201)
        revision = imported["snapshot"]["revision"]
        submission = expect(client.post(f"{url}/train-runs", json={
            "revision": revision, "token": token("stability-replicates"),
            "run_keys": [{"variant": "default", "step": "analyze", "row": "default"}],
        }), 202)
        assert len(submission["items"]) == 5
        for item in submission["items"]:
            result = wait_until(lambda: (
                row if (row := job_row(host, item["job_id"])) and row["outcome"] is not None else None
            ))
            assert result["state"] == "succeeded", result["outcome"]
        window = whole_train_runs(client, "stability", revision)["window_map"]
        assert not window["problems"], window["problems"]
        products = {
            element["name"]: element["requests"][0]["result"]["products"]
            for element in window["analysis_elements"]
        }

        def values(element, product, field):
            return expect(client.get(f"{products[element][product]}/values", params={"field": field}))["values"]

        draws = []
        for roots_name, jacobians_name in (("roots", "jacobians"), ("roots-other", "jacobians-other")):
            assert values(roots_name, "roots", "accepted_count") == [1, 0]
            (drive,) = values(roots_name, "roots", trial_variable_key("bias"))
            draws.append(drive)
            leader = values(roots_name, "roots", STATE_FIELD).index(_LEADER)
            states = np.asarray(values(roots_name, "roots", "fixed_points")).reshape(2, 2)
            expected = 1.2 * states[:, leader] + [0, 2 * drive]
            np.testing.assert_allclose(values(jacobians_name, "linearisation", "nominal_output"), expected, atol=1e-9, rtol=0)
        assert draws[0] != draws[1]
        assert values("spectrum", "spectrum", "replicate") == ["zero", "driven"]
        assert values("spectrum", "spectrum", "condition") == ["0"]
        assert values("spectrum", "spectrum", "candidate") == [0]
        np.testing.assert_allclose(values("spectrum", "spectrum", "eigenvalue_real"), [1.2, .5, 1.2, .5], atol=1e-6)


def _plan_stability(model, *, states=None):
    from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
    from feedbax.contracts.project import Project
    from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
    from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
    from feedbax.planner.project_plan import compile_project

    sources = {"model": {"input": "model"}, "task": {"input": "task"}}
    operations = {
        "roots": {
            "label": "Roots", "operation": "feedbax.fixed_points", "inputs": sources,
            "params": {"held_states": [_LEADER]},
        },
        "trajectory": {
            "label": "Trajectory", "operation": "feedbax.linearize", "inputs": sources,
            "params": {
                "inputs": [_port("inputs", "force", "input").model_dump(mode="json")],
                "outputs": [_port("outputs", "leader-state", "output").model_dump(mode="json")],
            },
        },
    }
    if states is not None:
        operations["modes"] = {
            "label": "Modes", "operation": "feedbax.spectrum",
            "inputs": {"linearisation": {"element": "trajectory", "product": "linearisation"}},
            "params": {"states": states},
        }
    return compile_project(Project.model_validate({
        "documents": {
            "model": {"label": "Model", "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "payload": model},
            "task": {"label": "Task", "schema": STORED_TASK_DOCUMENT_SCHEMA_ID, "payload": _task()},
            "analysis": {"label": "Analysis", "schema": ANALYSIS_SCHEMA, "payload": {
                "inputs": {"model": {"kind": "model"}, "task": {"kind": "task"}}, "operations": operations,
            }},
        },
        "steps": {"analyze": {
            "label": "Analyze", "kind": "analyze", "base": {"document": "analysis"},
            "inputs": {
                "model": {"kind": "initial_model", "source": {"document": "model"}},
                "task": {"kind": "task", "source": {"document": "task"}},
            },
        }},
    }))


def test_plan_exposes_state_components_and_refuses_unknown_spectrum_settings():
    from feedbax.planner.project_plan import RunKey

    model = _model()
    follower = model["interior"]["components"]["follower"]
    follower["fields"].update(
        A=[[-5, 0], [0, -7.5]], B=[[10], [0]], initial_state=[1, 0], vel_slice=[1, 2],
    )
    model["ports"]["outputs"]["position"]["type"]["shape"] = [2]
    key = RunKey("default", "analyze", "default")
    before = _plan_stability(model, states=[_FOLLOWER])
    assert not before.diagnostics, before.diagnostics
    row = before.row(key)

    ports = [row.dataset_outputs["trajectory"]["linearisation"], row.dataset_outputs["roots"]["roots"]]
    for port in ports:
        assert port.coordinates[STATE_FIELD].inline_values == (_FOLLOWER, _FOLLOWER, _LEADER)
        assert port.value_labels[STATE_FIELD] == {_FOLLOWER: "Follower · vector", _LEADER: "Leader · vector"}

    with jax.enable_x64(True):
        pair = _pair(model=model)
        roots = computed(fixed_points(pair.executable.graph, sample_operation_task(pair, seed=0), FixedPointParameters(
            held_states=(_LEADER,), max_updates=1,
        )))
        transition = computed(linearize(pair.executable.graph, sample_operation_task(pair), LinearizeParameters(
            inputs=(_port("inputs", "force", "input"),),
            outputs=(_port("outputs", "leader-state", "output"),),
        )))
    for product in (roots, transition):
        assert product.data(STATE_FIELD).tolist() == [_FOLLOWER, _FOLLOWER, _LEADER]
        assert "state_layout" not in product.descriptor.attrs
        assert "value_labels" not in product.descriptor.json_value()["coords"][STATE_FIELD]

    follower["label"] = "Downstream plant"
    renamed = _plan_stability(model, states=[_FOLLOWER])
    assert renamed.requests == before.requests
    labels = renamed.row(key).dataset_outputs["roots"]["roots"].value_labels[STATE_FIELD]
    assert labels[_FOLLOWER] == "Downstream plant · vector"

    unknown = _plan_stability(model, states=["missing"])
    (problem,) = unknown.diagnostics
    assert problem.path == "payload.operations.modes.params.states"
    assert not unknown.row(key).requests("modes")


def test_opaque_channel_has_a_model_problem_and_a_delay_has_planned_state():
    from feedbax.planner.project_plan import RunKey

    model = _model()
    interior = model["interior"]
    interior["components"]["relay"] = {"kind": "leaf", "label": "Hidden feedback queue", "type": "feedbax.Channel"}
    coupling = interior["wires"]["coupling"]
    lead = coupling["source"]
    interior["wires"]["channel-input"] = {
        "source": lead, "target": {"owner": "component", "component": "relay", "port": "input"},
    }
    coupling["source"] = {"owner": "component", "component": "relay", "port": "output"}
    opaque = _plan_stability(model)
    assert {problem.path for problem in opaque.diagnostics} == {
        "payload.operations.roots.inputs.model", "payload.operations.trajectory.inputs.model",
    }
    assert all("Hidden feedback queue" in problem.detail for problem in opaque.diagnostics)
    assert not opaque.requests

    del interior["components"]["relay"]
    del interior["wires"]["channel-input"]
    coupling["source"] = lead
    coupling["attachments"] = {"lag": {"kind": "delay", "delay": "2 st"}}
    delayed = _plan_stability(model)
    assert not delayed.diagnostics, delayed.diagnostics
    row = delayed.row(RunKey("default", "analyze", "default"))
    carry = semantic_key("model", "carry", (), "lag", wire="coupling")
    assert row.dataset_outputs["roots"]["roots"].coordinates[STATE_FIELD].inline_values == (
        _FOLLOWER, _LEADER, carry, carry,
    )
