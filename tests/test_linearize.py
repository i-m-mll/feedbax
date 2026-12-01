"""Independent discrete matrix checks on the authored rollout transition."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.analysis.operation_inputs import sample_operation_task
from feedbax.application.composition import load_application
from feedbax.builtins.dynamics_operations import FixedPointParameters, fixed_points
from feedbax.builtins.linear_operations import (
    LinearizeFixedPointsParameters, LinearizeParameters, linearize as analyze_linearize, linearize_fixed_points,
)
from feedbax.compiler.model_edit import apply_model_edit
from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.contracts.expression_values import Level, ScopedValue, ValueType
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.model_edit import ModelEditCommand, ModelEditResult, ModelEditState
from feedbax.contracts.objective_document import ObjectiveDocument, StoredObjectiveDocument
from feedbax.contracts.task_document import TaskDocument
from feedbax.execution.trial_execution import sample_trial
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.linear import Linearization, QuadraticCost, linearize, quadratic_cost
from feedbax.objectives.document import ObjectiveExecutor, compile_objective
from feedbax.tasks.document import TaskParameters


A = np.array([[1, .1, .2, 0], [0, .91, 0, .3], [0, 0, .82, 0], [.1, 0, 0, .73]])
B = np.array([[1, 0], [.1, .2], [0, 1], [.3, 0]])


def _port(owner, port, direction):
    return ModelAddress.model_validate({
        "composites": [], "element": {"kind": "port", "end": (
            {"owner": owner, "port": port}
            if owner in {"inputs", "outputs"} else
            {"owner": "component", "component": owner, "port": port, "direction": direction}
        )},
    })


def _pair(delayed, *, grouped=False, objective=None, passthrough=False, noise_sd=None):
    def wire(a, b, attachments=()):
        def end(value):
            owner, name = value.split(".")
            return {"owner": owner, "port": name} if owner in {"inputs", "outputs"} else {
                "owner": "component", "component": owner, "port": name,
            }
        return {"source": end(a), "target": end(b), "attachments": attachments}

    def component(name, **fields):
        return {"kind": "leaf", "name": name, "type": "feedbax." + name, "fields": fields}

    parts = {"plant": component(
        "LinearStateSpace",
        A=[[0, 1, 2, 0], [0, -.9, 0, 3], [0, 0, -1.8, 0], [1, 0, 0, -2.7]],
        B=[[10, 0], [1, 2], [0, 10], [3, 0]],
        discretization="euler", initial_state=[.15, .25, -.4, .1],
    )}
    parts["plant"]["revision"] = 3
    wires = {"drive": wire("inputs.command", "plant.force"), "observe": wire("plant.state", "outputs.position")}
    if noise_sd is not None:
        parts["plant"]["fields"]["A"] = (-5 * np.eye(4)).tolist()
        parts |= {"noise": component("RandomSample", sd=noise_sd, shape=[2]), "sum": component("Sum")}
        wires |= {
            "drive": wire("inputs.command", "sum.in_0"),
            "random-drive": wire("noise.output", "sum.in_1"),
            "actuate": wire("sum.output", "plant.force"),
        }
    if delayed:
        parts |= {"split": component("Split", sizes=[2, 2]), "sum": component("Sum")}
        wires |= {
            "drive": wire("inputs.command", "sum.in_0"),
            "sense": wire("plant.state", "split.input", [
                {"kind": "delay", "id": "tap", "delay": {"value": 3, "unit": "st"}},
            ]),
            "feedback": wire("split.out_0", "sum.in_1"),
            "actuate": wire("sum.output", "plant.force"),
        }
    input_ports = [{"id": "command", "name": "command", "type": {"shape": [2]}}]
    output_ports = [{"id": "position", "name": "state view", "type": {"shape": [4]}}]
    if passthrough:
        input_ports.append({
            "id": "target", "name": "target", "type": {"shape": [4]}, "default": {"value": [.3, .2, .1, .8]},
        })
        output_ports.append({"id": "aim", "name": "aim", "type": {"shape": [4]}})
        wires["aim"] = wire("inputs.target", "outputs.aim")
    model = ModelDocument.model_validate({
        "step_seconds": .1, "ports": {
            "inputs": input_ports, "outputs": output_ports,
        },
        "interior": {"components": parts, "wires": wires},
    })
    task = TaskDocument.model_validate({
        "id": "linear", "variables": [],
        "epochs": [{"id": "main", "name": "Main", "end": {
            "kind": "length", "length": {"kind": "literal", "value": 6, "unit": "st"},
        }}],
        "signals": [{
            "id": "command", "name": "command", "type": {"base": "real", "shape": [2]},
            "cells": [{"id": "cmd", "first_epoch": "main", "last_epoch": "main", "value": {
                "kind": "call", "function": "vector", "args": [
                    {"kind": "literal", "value": .2}, {"kind": "literal", "value": -.3},
                ],
            }}],
        }],
    })
    bundle = load_application().bundle
    if grouped:
        ports = ModelRegistryPorts(bundle.components)
        operation = ModelEditCommand.model_validate({"operation": {
            "op": "group", "name": "Plant and split",
            "selection": [
                {"composites": [], "element": {"kind": "component", "id": name}}
                for name in ("plant", "split")
            ],
        }})
        edit = apply_model_edit(
            ModelEditState(document=model), operation, ports=ports.port, component_problem=ports.placement_problem,
        )
        assert isinstance(edit, ModelEditResult), edit
        model = edit.state.document
    return compile_trial_execution(
        model, task, bundle.components, bundle.expression_functions,
        python_tasks=bundle.python_tasks, objective=objective, initialization_key=jax.random.key(1),
    )


def _trial(pairing):
    key = jax.random.key(0)
    return sample_trial(pairing.execution.task, TaskParameters(), key, key)


@pytest.mark.parametrize(("delayed", "grouped"), [(False, False), (True, False), (True, True)])
def test_linearize_authored_plant_and_delay(delayed, grouped):
    with jax.enable_x64(True):
        pairing = _pair(delayed, grouped=grouped)
        assert isinstance(pairing, PreparedTrialExecution), pairing
        result = linearize(pairing, _trial(pairing), inputs=[_port("inputs", "command", "input")], outputs=[_port("outputs", "position", "output")])
    assert isinstance(result, Linearization), result
    if delayed:
        expected_a = np.zeros((16, 16))
        expected_a[:4, :4] = A
        expected_a[:4, 4:6] = B
        expected_a[4:12, 8:16] = np.eye(8)
        expected_a[12:16, :4] = np.eye(4)
        expected_b = np.concatenate((B, np.zeros((12, 2))))
        assert result.layout[1].shape == (3, 4) and "tap" in result.layout[1].key
    else:
        expected_a, expected_b = A, B
    np.testing.assert_allclose(result.A, expected_a, atol=1e-15, rtol=0)
    np.testing.assert_allclose(result.B, expected_b, atol=1e-15, rtol=0)
    np.testing.assert_allclose(result.C, expected_a[:4], atol=1e-15, rtol=0)
    np.testing.assert_allclose(result.D, B, atol=1e-15, rtol=0)
    assert result.A.dtype == np.dtype("float64")


def test_equilibrium_operations_remove_model_noise_from_the_candidates_and_the_map():
    """A loaded noise scale or a change of seed cannot move the deterministic equilibrium."""
    results = []
    with jax.enable_x64(True):
        for scale, seed in ((0.0, 5), (0.8, 5), (0.8, 19)):
            pair = _pair(False, noise_sd=scale)
            assert isinstance(pair, PreparedTrialExecution), pair
            model = pair.executable.graph
            task = sample_operation_task(pair, seed=seed)
            roots = fixed_points(model, task, FixedPointParameters(
                transition=4, seed=seed, loss_tolerance=1e-12,
            ))
            assert roots.data("accepted")[0, 0]
            linear = linearize_fixed_points(model, task, roots, LinearizeFixedPointsParameters(
                inputs=(_port("inputs", "command", "input"),),
                outputs=(_port("outputs", "position", "output"),),
            ))
            point = 2 * (B @ [.2, -.3])
            np.testing.assert_allclose(roots.data("fixed_points")[0, 0], point, atol=5e-6, rtol=0)
            np.testing.assert_allclose(linear.data("A")[0, 0], .5 * np.eye(4), atol=1e-15, rtol=0)
            np.testing.assert_allclose(linear.data("nominal_output")[0, 0], point, atol=5e-6, rtol=0)
            results.append((roots.data("fixed_points"), linear.data("nominal_output")))

    for noisy in results[1:]:
        for actual, expected in zip(noisy, results[0], strict=True):
            np.testing.assert_array_equal(actual, expected)


def test_opening_replaces_the_nominal_driver_at_the_authored_target():
    with jax.enable_x64(True):
        pairing = _pair(False)
        assert isinstance(pairing, PreparedTrialExecution), pairing
        wire = ModelAddress.model_validate({"composites": [], "element": {"kind": "wire", "id": "drive"}})
        result = linearize(
            pairing, _trial(pairing), inputs=[_port("plant", "force", "input")], outputs=[_port("outputs", "position", "output")],
            openings=[wire], about=1,
        )
    assert isinstance(result, Linearization), result
    np.testing.assert_allclose(result.B, B, atol=1e-15, rtol=0)
    np.testing.assert_allclose(result.outputs[0], A @ A @ np.array([.15, .25, -.4, .1]), rtol=0, atol=1e-15)


def test_quadratic_blocks_reproduce_the_compiled_objective_and_refuse_temporal_coupling():
    with jax.enable_x64(True):
        pairing = _pair(False)
        assert isinstance(pairing, PreparedTrialExecution), pairing
        source = pairing.execution.task
        key = jax.random.key(42)
        trial = sample_trial(source, TaskParameters(), key, key)
        terms = (
            ("tracking", "state", 2.0, "sum"), ("terminal", "state", 3.0, "last"),
            ("effort", "command", .5, "sum"), ("mix", "mixed", .4, "sum"),
        )
        document = ObjectiveDocument.model_validate({"id": "cost", "terms": [
            {"id": name, "measure": {"kind": "call", "function": "sqnorm",
             "args": [{"kind": "name", "reference": signal}]},
             "weight": {"kind": "literal", "value": weight}, "reduction": reduction}
            for name, signal, weight, reduction in terms
        ]})
        names = tuple(
            ScopedValue(id=name, name=name, type=ValueType(base="real", shape=(width,)), level=Level.STEP)
            for name, width in (("state", 4), ("command", 2), ("mixed", 4))
        )
        objective = compile_objective(document, names, load_application().bundle.expression_functions, task=source)
        assert isinstance(objective, ObjectiveExecutor), objective
        drive = jnp.eye(4, 2)

        def observe(x, u):
            return {"state": x[1:], "command": u, "mixed": x[:-1] + u @ drive.T}

        cost = quadratic_cost(objective, trial, observe, state_width=4, command_width=2)
        assert isinstance(cost, QuadraticCost), cost
        x = jax.random.normal(key, (source.n_steps + 1, 4))
        u = jax.random.normal(jax.random.fold_in(key, 1), (source.n_steps, 2))
        expected = sum(term.value for term in objective.evaluate_trial(observe(x, u), trial, key, key).values())
        np.testing.assert_allclose(cost.evaluate(x, u), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(cost.Q[0], .4 * np.eye(4), rtol=0, atol=1e-15)
        np.testing.assert_allclose(cost.Q[1], 2.4 * np.eye(4), rtol=0, atol=1e-15)
        np.testing.assert_allclose(cost.R[0], .9 * np.eye(2), rtol=0, atol=1e-15)
        np.testing.assert_allclose(cost.N[0], .4 * drive, rtol=0, atol=1e-15)
        np.testing.assert_allclose(cost.Qf, 5 * np.eye(4), rtol=0, atol=1e-15)

        def coupled(x, u):
            return observe(x, u) | {"mixed": x[:-1] + x[1:]}

        refused = quadratic_cost(objective, trial, coupled, state_width=4, command_width=2)
        assert isinstance(refused, tuple) and "couples steps 0 and 1" in refused[0].reason


def test_linearization_dataset_preserves_the_closed_loop_and_objective_weights():
    objective = StoredObjectiveDocument.model_validate({
        "id": "weighted",
        "terms": {"position": {"measure": "sqnorm(outputs.position)", "weight": 24, "reduction": "mean"}},
    }).lower()
    params = LinearizeParameters(
        inputs=(_port("inputs", "command", "input"),),
        outputs=(_port("outputs", "position", "output"), "objective"), about=2,
    )
    with jax.enable_x64(True):
        pairing = _pair(True, objective=objective)
        assert isinstance(pairing, PreparedTrialExecution), pairing
        product = analyze_linearize(pairing.executable.graph, sample_operation_task(pairing), params)

    transition = np.zeros((16, 16))
    transition[:4, :4] = A
    transition[:4, 4:6] = B
    transition[4:12, 8:16] = np.eye(8)
    transition[12:16, :4] = np.eye(4)
    np.testing.assert_array_equal(product.data("step"), [2])
    assert product.data("A").dtype == np.float64
    np.testing.assert_allclose(product.data("A")[0, 0], transition, rtol=0, atol=1e-15)
    np.testing.assert_allclose(product.data("D")[0, 0, :4], B, rtol=0, atol=1e-15)
    np.testing.assert_allclose(product.data("D")[0, 0, 4:], 2 * B, rtol=0, atol=1e-15)
    np.testing.assert_allclose(product.data("C")[0, 0, 4:], 2 * transition[:4], rtol=0, atol=1e-15)


def test_linearization_refuses_an_indefinite_objective_at_its_step():
    objective = StoredObjectiveDocument.model_validate({
        "id": "negative", "terms": {"position": {"measure": "-sqnorm(outputs.position)", "reduction": "last"}},
    }).lower()
    with jax.enable_x64(True):
        pairing = _pair(False, objective=objective)
        assert isinstance(pairing, PreparedTrialExecution), pairing
        refused = linearize(pairing, _trial(pairing), outputs=("objective",), about=1)
    (problem,) = refused
    assert problem.path == ("objective",)
    assert "not positive semidefinite at step 5" in problem.reason


def test_objective_conditions_on_an_unperturbed_passthrough_target():
    objective = StoredObjectiveDocument.model_validate({
        "id": "tracking",
        "terms": {
            "error": {
                "measure": "sqnorm(lag(outputs.position, 1) - outputs.aim)", "weight": 4, "reduction": "sum",
            },
        },
    }).lower()
    drive = _port("inputs", "command", "input")
    target = _port("inputs", "target", "input")
    with jax.enable_x64(True):
        pairing = _pair(False, objective=objective, passthrough=True)
        assert isinstance(pairing, PreparedTrialExecution), pairing
        trial = _trial(pairing)
        result = linearize(pairing, trial, inputs=(drive,), outputs=("objective",))
        refused = linearize(pairing, trial, inputs=(drive, target), outputs=("objective",))

    assert isinstance(result, Linearization), result
    _, _, c, d = result.trajectory_matrices()
    np.testing.assert_allclose(c[:-1], np.broadcast_to(2 * A, c[:-1].shape), atol=1e-15, rtol=0)
    np.testing.assert_allclose(d[:-1], np.broadcast_to(2 * B, d[:-1].shape), atol=1e-15, rtol=0)
    np.testing.assert_array_equal(c[-1], np.zeros_like(c[-1]))
    np.testing.assert_array_equal(d[-1], np.zeros_like(d[-1]))
    (problem,) = refused
    assert problem.path == ("objective", "terms", "error")
    assert "Objective term 'error'" in problem.reason and "couples steps" in problem.reason


def test_objective_checks_temporal_coupling_across_different_weight_scales():
    terms = {
        "plant": {"measure": "sqnorm(outputs.position)", "weight": 1e12, "reduction": "sum"},
        "target": {"measure": "sqnorm(outputs.aim)", "weight": 1, "reduction": "sum"},
    }
    coupled = terms | {
        "cross-step": {"measure": "sqnorm(lag(outputs.position, 1) - outputs.aim)", "weight": 1e3, "reduction": "sum"},
    }
    inputs = (_port("inputs", "command", "input"), _port("inputs", "target", "input"))

    def response(terms):
        objective = StoredObjectiveDocument.model_validate({"id": "weighted", "terms": terms}).lower()
        pairing = _pair(False, objective=objective, passthrough=True)
        assert isinstance(pairing, PreparedTrialExecution), pairing
        return linearize(pairing, _trial(pairing), inputs=inputs, outputs=("objective",))

    with jax.enable_x64(True):
        accepted = response(terms)
        refused = response(coupled)
    assert isinstance(accepted, Linearization), accepted
    _, _, c, d = accepted.trajectory_matrices()
    np.testing.assert_allclose(c[0].T @ c[0], 1e12 * (A.T @ A), rtol=1e-13)
    np.testing.assert_allclose(d[0, :, -4:].T @ d[0, :, -4:], np.eye(4), rtol=1e-13)
    (problem,) = refused
    assert problem.path == ("objective", "terms", "cross-step")
    assert "couples steps" in problem.reason
