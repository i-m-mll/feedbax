"""Realised trajectory derivatives and gains of authored systems."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace

import jax
import numpy as np
import pytest

from feedbax.analysis.operations import computed
from feedbax.mapped_call import DoesNotFit, Ran, prepare
from feedbax.analysis.operation_inputs import sample_operation_task
from feedbax.application.composition import load_application
from feedbax.builtins.linear_operations import (
    InducedGainParameters, LinearizeParameters, TrialGainParameters, induced_gain, linearize, trial_gain,
)
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.project import Project
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID, StoredTaskDocument
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.tasks.document import TaskParameters
from tests.support.checked_runs import whole_train_runs
from tests.support.hang import HANG_SECONDS
from tests.test_linearize import _port


@pytest.fixture
def host(inline_host):
    return inline_host


def _component(name, label, *, revision=None, **fields):
    declaration = {"kind": "leaf", "label": label, "type": f"feedbax.{name}", "fields": fields}
    return declaration if revision is None else declaration | {"revision": revision}


def _wire(source, target):
    def end(value):
        owner, port = value.split(".")
        if owner in {"inputs", "outputs"}:
            return {"owner": owner, "port": port}
        return {"owner": "component", "component": owner, "port": port}

    return {"source": end(source), "target": end(target)}


def _model(*, noise=True, multiplicative=False):
    components = {
        "drive": _component("Sum", "Command"),
        "nonlinear": _component("Multiply", "Square"),
        "plant": _component("LinearStateSpace", "Plant", revision=3, A=[[-4.]], B=[[8.]], initial_state=[.2],
                            pos_slice=[0, 1], vel_slice=[1, 1], discretization="euler"),
    }
    all_wires = {
        "command": _wire("inputs.force", "drive.in_0"),
        "square-a": _wire("drive.output", "nonlinear.in_0"),
        "square-b": _wire("drive.output", "nonlinear.in_1"),
        "advance": _wire("nonlinear.output", "plant.force"),
        "response": _wire("nonlinear.output", "outputs.response"),
        "applied": _wire("drive.output", "outputs.applied"),
    }
    if noise:
        components["draw"] = _component("RandomSample", "Disturbance", sd=.25)
        all_wires["noise"] = _wire("draw.output", "drive.in_1")
    if multiplicative:
        components["modulation"] = _component("Multiply", "Signal dependent disturbance")
        all_wires.update({
            "noise": _wire("draw.output", "modulation.in_1"),
            "modulate": _wire("inputs.force", "modulation.in_0"),
            "disturbance": _wire("modulation.output", "drive.in_1"),
        })
    return StoredModelDocument.model_validate({
        "step_seconds": "125 ms",
        "ports": {
            "inputs": {"force": {"label": "Force", "type": {"shape": [1]}}},
            "outputs": {
                "response": {"label": "Response", "type": {"shape": [1]}},
                "applied": {"label": "Applied input", "type": {"shape": [1]}},
            },
        },
        "interior": {"components": components, "wires": all_wires},
    })


def _task(members, *, steps=3):
    document = {
        "id": "disturbed-reach",
        "fixed_steps": steps,
        "variables": {"command": {"label": "Command", "type": {"base": "real"}, "value": "U(0.4, 0.6)"}},
        "epochs": {"reach": {"label": "Reach", "end": {"kind": "rest"}}},
        "signals": {"force": {
            "label": "Force", "type": {"base": "real", "shape": [1]},
            "cells": {"reach": {"first_epoch": "reach", "last_epoch": "reach", "value": "vector(command)"}},
        }},
    }
    if members > 1:
        document["validation_trials"] = {
            "repeat": {"label": "Repeats", "member_label": "Repeat {draw}", "over": {"draw": f"0..{members - 1}"}},
        }
    return StoredTaskDocument.model_validate(document)


def _pair(model, task, *, objective=None):
    bundle = load_application().bundle
    paired = compile_trial_execution(
        model.lower(bundle.components).with_keyed_root_ports(), task.lower(),
        bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks, objective=objective,
    )
    assert isinstance(paired, PreparedTrialExecution), paired
    return paired


_DRIVE = _port("inputs", "force", "input")
_RESPONSE = _port("outputs", "response", "output")
_APPLIED = _port("outputs", "applied", "output")
_MODULATION = _port("modulation", "output", "output")


def _evaluate(pair, ids, seed):
    graph = pair.executable.graph
    plant = graph.get_node(("plant",))
    return pair.execution.evaluate(
        graph, None, TaskParameters(), key=jax.random.key(seed), trial_ids=ids,
        capture_state=lambda state, carry: plant.state_view(state).vector,
    )


def test_realised_jacobian_evaluates_the_nonlinearity_on_each_noisy_draw():
    seed = 91
    with jax.enable_x64(True):
        pair = _pair(_model(), _task(2))
        sampled = sample_operation_task(pair, seed=seed)
        rollout = _evaluate(pair, ("repeat-0", "repeat-1"), seed)
        product = computed(linearize(pair.executable.graph, sampled, LinearizeParameters(
            inputs=(_DRIVE,), outputs=(_RESPONSE, _APPLIED), noise="realised", seed=seed,
        )))
    states = np.asarray(rollout.history)
    realised = states[:, 1:, 0] - .5 * states[:, :-1, 0]
    applied = product.data("nominal_output")[:, :, 1]
    np.testing.assert_allclose(product.data("nominal_state"), states[:, :-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(product.data("nominal_output")[:, :, 0], realised, atol=1e-12, rtol=0)
    np.testing.assert_allclose(realised, applied**2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(product.data("D")[:, :, 0, 0], 2 * applied, atol=1e-9, rtol=0)
    assert np.max(np.abs(product.data("D")[0] - product.data("D")[1])) > 1e-3


def test_holding_signal_dependent_noise_preserves_the_realised_path_but_removes_its_derivative():
    seed = 13
    with jax.enable_x64(True):
        pair = _pair(_model(multiplicative=True), _task(2))
        sampled = sample_operation_task(pair, seed=seed)
        settings = LinearizeParameters(inputs=(_DRIVE,), outputs=(_RESPONSE, _APPLIED), noise="realised", seed=seed)
        live = computed(linearize(pair.executable.graph, sampled, settings))
        held = computed(linearize(pair.executable.graph, sampled, settings.model_copy(update={"hold": (_MODULATION,)})))

    applied = live.data("nominal_output")[:, :, 1]
    command = np.asarray(sampled.trials.inputs["force"])[:, :, 0]
    np.testing.assert_array_equal(held.data("nominal_state"), live.data("nominal_state"))
    np.testing.assert_array_equal(held.data("nominal_output"), live.data("nominal_output"))
    np.testing.assert_allclose(held.data("D")[:, :, 0, 0], 2 * applied, atol=1e-9, rtol=0)
    np.testing.assert_allclose(live.data("D")[:, :, 0, 0], 2 * applied**2 / command,
                               atol=1e-9, rtol=0)
    assert np.max(np.abs(live.data("D") - held.data("D"))) > 1e-3


def test_noise_mode_keeps_the_named_evaluate_sample_even_without_a_validation_family():
    with jax.enable_x64(True):
        pair = _pair(_model(noise=False), _task(1))
        sampled = sample_operation_task(pair, seed=109)
        other_seed = sample_operation_task(pair, seed=207)
        rollout = _evaluate(pair, ("0",), 109)
        settings = LinearizeParameters(inputs=(_DRIVE,), outputs=(_RESPONSE,), seed=109)
        off = computed(linearize(pair.executable.graph, sampled, settings))
        realised = computed(linearize(pair.executable.graph, sampled, settings.model_copy(update={"noise": "realised"})))

    assert sampled.ids == other_seed.ids == ("0",)
    np.testing.assert_array_equal(sampled.trials.inputs["force"], rollout.trials.inputs["force"])
    assert not np.array_equal(sampled.trials.inputs["force"], other_seed.trials.inputs["force"])
    np.testing.assert_allclose(off.data("nominal_state"), rollout.history[:, :-1], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(realised.data("nominal_state"), off.data("nominal_state"))
    np.testing.assert_array_equal(realised.data("nominal_output"), off.data("nominal_output"))


def test_input_selection_order_sets_the_matrix_column_order():
    plant_force = _port("plant", "force", "input")
    with jax.enable_x64(True):
        pair = _pair(_model(noise=False), _task(1))
        sampled = sample_operation_task(pair)
        graph = pair.executable.graph
        forward = computed(linearize(graph, sampled, LinearizeParameters(inputs=(_DRIVE, plant_force), outputs=(_RESPONSE,))))
        reverse = computed(linearize(graph, sampled, LinearizeParameters(inputs=(plant_force, _DRIVE), outputs=(_RESPONSE,))))

    assert np.any(forward.data("D")[..., 0] != 0)
    np.testing.assert_array_equal(forward.data("D")[..., 1], 0)
    for matrix in ("B", "D"):
        np.testing.assert_array_equal(reverse.data(matrix), forward.data(matrix)[..., ::-1])


@pytest.mark.parametrize("noise", ["off", "realised"])
def test_streamed_gains_match_the_saved_matrix_route_without_retaining_a_matrix_product(noise):
    seed = 19
    with jax.enable_x64(True):
        pair = _pair(_model(), _task(3))
        sampled = sample_operation_task(pair, seed=seed)
        settings = {"inputs": (_DRIVE,), "outputs": (_RESPONSE,), "noise": noise, "seed": seed}
        reference = induced_gain(
            computed(linearize(pair.executable.graph, sampled, LinearizeParameters(**settings))),
            InducedGainParameters(),
        )
        streamed = computed(trial_gain(pair.executable.graph, sampled, TrialGainParameters(**settings)))
    assert streamed.descriptor.variables["gamma"].dims == ("member",)
    assert streamed.descriptor.variables["worst_input"].dims == ("member", "step", "input")
    assert streamed.descriptor.variables.keys() == reference.descriptor.variables.keys()
    for field in reference.descriptor.variables:
        np.testing.assert_array_equal(streamed.data(field), reference.data(field))


def _least(prepared):
    """The fewest bytes the call can add: every blockable dimension in its smallest blocks."""
    refused = prepared.run(0)
    assert isinstance(refused, DoesNotFit)
    return refused.needed


def _run(call, limit=None):
    """An operation's Dataset run in the blocks a byte limit allows, or whole; and how it ran."""
    prepared = prepare(call.call)
    ran = prepared.run(prepared.need if limit is None else limit(prepared))
    assert isinstance(ran, Ran)
    return call.finish(ran.outputs, ran.reductions), ran


def _measure_gain_memory(width, steps):
    model = _model(noise=False).model_dump(mode="json", exclude_none=True)
    interior = model["interior"]
    interior["components"]["plant"]["fields"].update(
        A=(-4 * np.eye(width)).tolist(), B=np.full((width, 1), 8.).tolist(), initial_state=[.2] * width,
    )
    interior["components"]["measurement-noise"] = _component("RandomSample", "Measurement noise", shape=[width])
    interior["components"]["measurement"] = _component("Multiply", "Noisy measurement")
    interior["wires"].update({
        "measure": _wire("plant.state", "measurement.in_0"),
        "measure-noise": _wire("measurement-noise.output", "measurement.in_1"),
        "response": _wire("measurement.output", "outputs.response"),
    })
    model["ports"]["outputs"]["response"]["type"]["shape"] = [width]

    with jax.enable_x64(True):
        pair = _pair(StoredModelDocument.model_validate(model), _task(64, steps=steps))
        sampled = sample_operation_task(pair, seed=11)
        jax.block_until_ready(sampled.trials)
        params = TrialGainParameters(
            inputs=(_DRIVE,), outputs=(_RESPONSE,), noise="realised", seed=11, max_iterations=3,
        )
        limits = []

        def quarter(prepared):
            limits.append((max(prepared.need // 4, _least(prepared)), prepared.need))
            return limits[-1][0]

        blocked, ran = _run(trial_gain(pair.executable.graph, sampled, params), quarter)
        whole, _ = _run(trial_gain(pair.executable.graph, sampled, params))
        (limit, need), = limits
        return {
            "measured": ran.measured, "limit": limit, "need": need, "block": ran.block["member"],
            "finite": int(np.count_nonzero(np.isfinite(blocked.data("gamma")))),
            "equal": all(np.array_equal(blocked.data(name), whole.data(name)) for name in whole.descriptor.variables),
        }


@pytest.mark.real_process("A fresh process must compute 64 trial gains of 256-wide members, so its peak memory is measured.")
def test_trial_gain_held_to_a_smaller_limit_stays_within_it_and_keeps_every_gain():
    completed = subprocess.run(
        [sys.executable, "-c",
         "import json; from tests.test_trial_gain import _measure_gain_memory; "
         "print(json.dumps(_measure_gain_memory(256, 12)))"],
        capture_output=True, text=True, timeout=HANG_SECONDS,
    )
    assert completed.returncode == 0, completed.stderr
    measured = json.loads(completed.stdout)
    print(measured)
    assert measured["finite"] == 64 and measured["equal"]
    assert measured["block"] < 64 and measured["limit"] < measured["need"]
    assert measured["measured"] <= measured["limit"], measured


def _managed_project():
    model = _model(multiplicative=True).model_dump(mode="json", exclude_none=True)
    model["interior"]["components"]["marker"] = _component("Constant", "Marker", value=True, dtype="bool")
    model["interior"]["wires"]["show-marker"] = _wire("marker.output", "outputs.marker")
    model["ports"]["outputs"]["marker"] = {"label": "Flag", "type": {"base": "boolean"}}
    return {
        "documents": {
            "model": {"label": "Noisy plant", "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "payload": model},
            "task": {"label": "Reach draws", "schema": STORED_TASK_DOCUMENT_SCHEMA_ID,
                     "payload": _task(3).model_dump(mode="json", exclude_none=True)},
            "analysis": {
                "label": "Noisy gain", "schema": ANALYSIS_SCHEMA,
                "payload": {
                    "inputs": {"model": {"kind": "model"}, "task": {"kind": "task"}},
                    "operations": {"gain": {
                        "label": "Noisy gain", "operation": "feedbax.trial_gain",
                        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
                        "params": {
                            "inputs": [_DRIVE.model_dump(mode="json")],
                            "outputs": [_RESPONSE.model_dump(mode="json")],
                            "noise": "realised", "hold": [_MODULATION.model_dump(mode="json")], "seed": 13,
                        },
                    }},
                },
            },
        },
        "steps": {"analyze": {
            "kind": "analyze", "label": "Realised gain", "base": {"document": "analysis"},
            "inputs": {
                "model": {"kind": "initial_model", "source": {"document": "model"}},
                "task": {"kind": "task", "source": {"document": "task"}},
            },
        }},
    }


def test_plan_names_holdable_model_signals_without_making_display_names_part_of_the_request():
    raw = _managed_project()
    key = RunKey("default", "analyze", "default")
    first = compile_project(Project.model_validate(raw)).row(key)
    (gain,) = first.requests("gain")
    address = _MODULATION.model_dump(mode="json")
    choices = first.model_selector_choices["gain"]["hold"]
    label = next(label for value, label in choices if value == address)
    assert "Signal dependent disturbance" in label
    invalid_address = _port("marker", "output", "output").model_dump(mode="json")
    assert not any(value == invalid_address for value, _ in choices)

    renamed = deepcopy(raw)
    renamed["documents"]["model"]["payload"]["interior"]["components"]["modulation"]["label"] = "Command disturbance"
    second = compile_project(Project.model_validate(renamed)).row(key)
    (same_gain,) = second.requests("gain")
    assert gain.request_id == same_gain.request_id
    new_label = next(label for value, label in second.model_selector_choices["gain"]["hold"] if value == address)
    assert "Command disturbance" in new_label
    assert new_label != label

    operations = raw["documents"]["analysis"]["payload"]["operations"]
    parameters = operations["gain"]["params"]
    operations["invalid-hold"] = deepcopy(operations["gain"]) | {
        "label": "Boolean signal", "params": parameters | {"hold": [invalid_address]},
    }
    operations["invalid-about"] = deepcopy(operations["gain"]) | {
        "label": "Requested one step", "params": parameters | {"about": 0},
    }
    plan = compile_project(Project.model_validate(raw))
    refused = plan.row(key)
    assert not refused.requests("invalid-hold") and not refused.requests("invalid-about")
    assert {problem.path for problem in plan.diagnostics} == {
        "payload.operations.invalid-hold.params.hold.0",
        "payload.operations.invalid-about.params.about",
    }


def test_saved_trial_gain_returns_one_gain_per_task_member_in_studio(host, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from feedbax.web.app import create_app
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.host import job_row, token, wait_until
    from tests.test_canonical_evaluate_admission import _save_project

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    folders = ProjectFolderService(tmp_path)
    _save_project(folders, "gain", Project.model_validate(_managed_project()))
    url = "/api/projects/gain"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(url).json()["revision"]
        admitted = client.post(f"{url}/train-runs", json={
            "revision": revision, "token": token("realised-gain"),
            "run_keys": [{"variant": "default", "step": "analyze", "row": "default"}],
        })
        assert admitted.status_code == 202, admitted.text
        (item,) = admitted.json()["items"]
        assert item["disposition"] == "admitted", item
        job = wait_until(lambda: (
            row if (row := job_row(host, item["job_id"])) and row["outcome"] is not None else None
        ))
        assert job["state"] == "succeeded", job["outcome"]
        window = whole_train_runs(client, "gain", revision)["window_map"]
        (element,) = window["analysis_elements"]
        product = element["requests"][0]["result"]["products"]["gain"]
        members = client.get(f"{product}/values", params={"field": "member"}).json()["values"]
        gains = client.get(f"{product}/values", params={"field": "gamma"}).json()["values"]
        assert members == ["repeat-0", "repeat-1", "repeat-2"]
        assert len(set(gains)) == 3 and min(gains) > 0


def test_quadratic_kernels_use_each_trials_draws_whole_and_in_blocks():
    objective = StoredObjectiveDocument.model_validate({
        "id": "weighted-output",
        "terms": {"response": {
            "measure": "sqnorm(outputs.response)", "weight": "command", "reduction": "sum",
        }},
    }).lower()

    with jax.enable_x64(True):
        pair = _pair(_model(), _task(5), objective=objective)
        sampled = sample_operation_task(pair, seed=38)
        graph = pair.executable.graph
        retained, _, _ = pair.execution.execute_batch(graph, sampled.trials, sampled.keys)
        response, = retained.values()
        expected = 2 * np.max(np.sqrt(response), axis=(1, 2)) * np.sqrt(sampled.trials.variables["command"])
        settings = TrialGainParameters(inputs=(_DRIVE,), outputs=("objective",), noise="realised")
        whole, _ = _run(trial_gain(graph, sampled, settings))
        blocked, ran = _run(trial_gain(graph, sampled, settings), _least)

    assert ran.block["member"] == 2
    assert len(np.unique(expected)) == len(sampled.ids)
    np.testing.assert_allclose(whole.data("gamma"), expected, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(blocked.data("gamma"), whole.data("gamma"))


def test_trajectory_blocks_isolate_an_invalid_member_and_keep_each_valid_gain():
    from feedbax.analysis.induced_gain import trajectory_gain
    from feedbax.execution.trial_execution import trial_model_key
    from feedbax.linear import Linearization, linearize_trajectories

    objective = StoredObjectiveDocument.model_validate({
        "id": "weighted-output",
        "terms": {"response": {
            "measure": "sqnorm(outputs.response)", "weight": "command", "reduction": "sum",
        }},
    }).lower()

    with jax.enable_x64(True):
        pair = _pair(_model(), _task(5), objective=objective)
        sampled = sample_operation_task(pair, seed=38)
        weight = sampled.trials.variables["command"].at[2].set(-1)
        trials = sampled.trials._replace(variables=sampled.trials.variables | {"command": weight})

        gains = []
        for limit in (_least, None):
            members = (jax.tree.map(lambda value: value[index], trials) for index in range(len(sampled.ids)))
            trajectories = linearize_trajectories(
                pair, members, map(trial_model_key, sampled.keys), inputs=(_DRIVE,), outputs=("objective",),
                openings=(), about=None, noise="realised",
            )
            received = {}

            def receive(members, results):
                received.update(zip(members, results, strict=True))

            prepared = prepare(trajectories.call(stream=receive))
            ran = prepared.run(prepared.need if limit is None else limit(prepared))
            assert isinstance(ran, Ran) and ran.block["member"] == (5 if limit is None else 2)
            results = tuple(received[member] for member in range(len(sampled.ids)))
            refused = [(name, result) for name, result in zip(sampled.ids, results, strict=True) if isinstance(result, tuple)]
            (name, (problem,)), = refused
            assert name == sampled.ids[2]
            assert problem.path == ("objective",)
            assert "not positive semidefinite" in problem.reason
            gains.append([
                trajectory_gain(*result.trajectory_matrices(), rtol=1e-8, max_iterations=100).gamma
                for result in results if isinstance(result, Linearization)
            ])

        with pytest.raises(ValueError, match="not positive semidefinite") as refused:
            computed(trial_gain(
                pair.executable.graph, replace(sampled, trials=trials),
                TrialGainParameters(inputs=(_DRIVE,), outputs=("objective",), noise="realised"),
            ))
        assert f"Task member {sampled.ids[2]!r}" in str(refused.value)

    assert len(gains[0]) == 4
    np.testing.assert_allclose(gains[0], gains[1], atol=0, rtol=1e-12)
