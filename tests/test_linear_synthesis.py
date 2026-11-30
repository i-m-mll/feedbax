"""Controller-cut lowering through a small authored plant, Task and Objective."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.contracts.model_address import ComponentElement, ModelAddress
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.execution.trial_execution import sample_trial
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.linear import LinearProblem, lower
from feedbax.tasks.document import TaskParameters


def _wire(source, target, *, start=None):
    def end(text):
        owner, port = text.split(".")
        if owner in ("inputs", "outputs"):
            return {"owner": owner, "port": port}
        return {"owner": "component", "component": owner, "port": port}

    wire = {"source": end(source), "target": end(target)}
    if start is not None:
        wire["attachments"] = [{
            "kind": "delay", "id": "carry", "delay": {"value": 1, "unit": "st"},
            "initial_source": {"kind": "value", "value": start},
        }]
    return wire


def _leaf(kind, **fields):
    return {"kind": "leaf", "name": kind, "type": f"feedbax.{kind}", "fields": fields}


def _ports(*names):
    return [{"id": name, "name": name, "type": {"shape": [1]}} for name in names]


def _register():
    return {
        "kind": "composite", "name": "Register",
        "ports": {"inputs": _ports("next"), "outputs": _ports("previous")},
        "interior": {
            "components": {"relay": _leaf("Gain")},
            "wires": {
                "write": _wire("inputs.next", "relay.input"),
                "read": _wire("relay.output", "outputs.previous"),
            },
        },
    }


def _fixture(*, share_goal=True, equilibrium=True, noise=True, nonlinear=False, varies=None, weights=("1", "1")):
    controller = {
        "kind": "composite", "name": "Controller",
        "ports": {"inputs": _ports("measurement", "reference"), "outputs": _ports("command")},
        "interior": {
            "components": {"control": _leaf("Gain", gain=5.0), "receive": _leaf("Gain"), "estimate": _register()},
            "wires": {
                "sense": _wire("inputs.measurement", "receive.input"),
                "estimated": _wire("receive.output", "estimate.next", start=0.0),
                "reference-drive": _wire("inputs.reference", "control.input"),
                "command": _wire("control.output", "outputs.command"),
            },
        },
    }
    components = {
        "plant": (
            _leaf("GRU", hidden_size=1, dtype="float64") if nonlinear
            else _leaf("Gain", gain=0.5 if share_goal else 1.0)
        ),
        "offset": _leaf("Gain", gain=0.5 if share_goal and equilibrium else 0.0),
        "update": _leaf("Sum") | {"port_counts": {"n_inputs": 4}},
        "measurement": _leaf("Subtract"),
        "controller": controller,
        "register": _register(),
    }
    wires = {
        "state": _wire("update.output", "register.next", start=2.0),
        "previous": _wire("register.previous", "plant.input"),
        "decay": _wire("plant.output", "update.in_0"),
        "ref-offset": _wire("inputs.ref", "offset.input"),
        "equilibrium": _wire("offset.output", "update.in_1"),
        "drive": _wire("controller.command", "update.in_2"),
        "subtract": _wire("offset.output", "measurement.b"),
        "measure": _wire("update.output", "measurement.a"),
        "sense": _wire("measurement.out", "controller.measurement"),
        "ref-controller": _wire("inputs.ref", "controller.reference"),
        "observe": _wire("register.previous", "outputs.position"),
        "effort": _wire("controller.command", "outputs.command"),
    }
    if noise:
        components.update({
            "noise": _leaf("RandomSample", sd=0.25, shape=[1]),
            "command-noise": _leaf("RandomSample", sd=0.5, shape=[1]),
            "scale-noise": _leaf("Multiply"),
            "motor": _leaf("Sum"),
        })
        wires["noise-addition"] = _wire("noise.output", "update.in_3")
        wires["noise-sample"] = _wire("command-noise.output", "scale-noise.in_0")
        wires["noise-scale"] = _wire("controller.command", "scale-noise.in_1")
        wires["motor-command"] = _wire("controller.command", "motor.in_0")
        wires["motor-noise"] = _wire("scale-noise.output", "motor.in_1")
        wires["drive"] = _wire("motor.output", "update.in_2")
    inputs = _ports("ref")
    epochs = {"reach": {"label": "Reach", "end": {"kind": "length", "length": "3 st"}}}
    signals = {"ref": {
        "label": "ref", "type": {"base": "real", "shape": [1]},
        "cells": {"value": {
            "first_epoch": "reach", "last_epoch": "late" if varies else "reach",
            "value": "goal" if share_goal else "[0.0]",
        }},
    }}
    if varies:
        inputs += _ports("coefficient")
        epochs["reach"]["end"]["length"] = "2 st"
        epochs["late"] = {"label": "Late", "end": {"kind": "length", "length": "1 st"}}
        signals["coefficient"] = {
            "label": "coefficient", "type": {"base": "real", "shape": [1]},
            "cells": {
                "original": {"first_epoch": "reach", "last_epoch": "reach", "value": "[1.0]"},
                "doubled": {"first_epoch": "late", "last_epoch": "late", "value": "[2.0]"},
            },
        }
        components["scheduled"] = _leaf("Multiply")
        wires["coefficient"] = _wire("inputs.coefficient", "scheduled.in_0")
        if varies == "command":
            wires["scaled-command"] = _wire("controller.command", "scheduled.in_1")
            wires["drive"] = _wire("scheduled.output", "update.in_2")
        else:
            wires["scaled-measurement"] = _wire("measurement.out", "scheduled.in_1")
            wires["sense"] = _wire("scheduled.output", "controller.measurement")
    model = ModelDocument.model_validate({
        "step_seconds": 0.1, "ports": {"inputs": inputs, "outputs": _ports("position", "command")},
        "interior": {"components": components, "wires": wires},
    })
    task = StoredTaskDocument.model_validate({
        "id": "track", "variables": {"goal": {
            "label": "Goal", "type": {"base": "real", "shape": [1]}, "value": "[3.0]",
        }},
        "epochs": epochs,
        "signals": signals,
    }).lower()
    objective = StoredObjectiveDocument.model_validate({"id": "track", "terms": {
        "tracking": {"measure": "sqnorm(outputs.position - goal)", "reduction": "sum", "weight": weights[0]},
        "effort": {"measure": "sqnorm(outputs.command)", "reduction": "sum", "weight": weights[1]},
    }}).lower()
    bundle = load_application().bundle
    return compile_trial_execution(
        model, task, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
        objective=objective, initialization_key=jax.random.key(4),
    )


_CONTROLLER = ModelAddress(composites=(), element=ComponentElement(kind="component", id="controller"))


def _state_space_trial(reduction, *, signal="outputs.state", disturbance=True):
    controller = {
        "kind": "composite", "name": "Controller",
        "ports": {"inputs": _ports("measurement", "reference"), "outputs": _ports("command")},
        "interior": {
            "components": {"command": _leaf("Gain"), "receive": _leaf("Gain")},
            "wires": {
                "reference": _wire("inputs.reference", "command.input"),
                "sense": _wire("inputs.measurement", "receive.input"),
                "command-out": _wire("command.output", "outputs.command"),
            },
        },
    }
    plant = _leaf(
        "LinearStateSpace", A=[[0, 0], [0, 0]], B=[[1], [0]], discretization="euler",
        pos_slice=[0, 1], vel_slice=[1, 2], **({"B_w": [[1], [0]]} if disturbance else {}),
    )
    inputs = _ports("reference", "disturbance") if disturbance else _ports("reference")
    wires = {
        "ref": _wire("inputs.reference", "controller.reference"),
        "sense": _wire("inputs.reference", "controller.measurement"),
        "actuate": _wire("controller.command", "plant.force"),
        "state": _wire("plant.state", "outputs.state"),
    }
    if disturbance:
        wires["disturb"] = _wire("inputs.disturbance", "plant.epsilon")
    model = ModelDocument.model_validate({
        "step_seconds": 1.0,
        "ports": {"inputs": inputs, "outputs": [{"id": "state", "name": "state", "type": {"shape": [2]}}]},
        "interior": {"components": {"plant": plant, "controller": controller}, "wires": wires},
    })
    task = StoredTaskDocument.model_validate({
        "id": "hold",
        "variables": {},
        "epochs": {"main": {"label": "Main", "end": {"kind": "length", "length": "3 st"}}},
        "signals": {
            port["id"]: {
                "label": port["name"], "type": {"base": "real", "shape": [1]},
                "cells": {"zero": {"first_epoch": "main", "last_epoch": "main", "value": "[0.0]"}},
            }
            for port in inputs
        },
    }).lower()
    objective = StoredObjectiveDocument.model_validate({
        "id": "state-cost",
        "terms": {"state": {"measure": f"sqnorm({signal})", "weight": "7", "reduction": reduction}},
    }).lower()
    bundle = load_application().bundle
    return compile_trial_execution(
        model, task, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
        objective=objective, initialization_key=jax.random.key(7),
    )


@pytest.mark.parametrize("reduction", ["last", "sum"])
def test_post_step_state_cost_includes_the_last_disturbance(reduction):
    with jax.enable_x64(True):
        model = _state_space_trial(reduction)
        assert isinstance(model, PreparedTrialExecution), model
        problem = lower(model, _CONTROLLER)
        assert isinstance(problem, LinearProblem), problem
        expected_stage = np.zeros((3, 2, 2))
        if reduction == "sum":
            expected_stage[1:] = 7 * np.eye(2)
        np.testing.assert_array_equal(problem.cost.Q, expected_stage)
        np.testing.assert_array_equal(problem.cost.Qf, 7 * np.eye(2))
        np.testing.assert_array_equal(problem.cost.N, np.zeros((3, 2, 1)))
        np.testing.assert_array_equal(problem.cost.R, np.zeros((3, 1, 1)))

        key = jax.random.key(2)
        trial = sample_trial(model.execution.task, TaskParameters(), key, key)
        retained, _ = model.execution.rollout(
            model.executable.graph, trial, key,
            input_overrides={"disturbance": jnp.array([[0.0], [0.0], [3.0]])},
        )
        (post_step_states,) = retained.values()
        np.testing.assert_array_equal(post_step_states[-1], [3.0, 0.0])
        states = jnp.concatenate((jnp.zeros((1, 2)), post_step_states))
        assert model.objective.trial_loss(retained, trial, key, key) == 63
        assert problem.cost.evaluate(states, jnp.zeros((3, 1))) == 63


def test_lower_names_a_disturbed_observation_without_a_state_slot():
    with jax.enable_x64(True):
        model = _state_space_trial("last", signal="out.plant.effector.pos")
        assert isinstance(model, PreparedTrialExecution), model
        problems = lower(model, _CONTROLLER)
        assert isinstance(problems, tuple), problems
        assert problems[0].model_address.to_authored_text() == "out.plant.effector"
        assert "effector" in problems[0].reason and "disturbance" in problems[0].reason

        nominal = _state_space_trial("last", signal="out.plant.effector.pos", disturbance=False)
        assert isinstance(nominal, PreparedTrialExecution), nominal
        problem = lower(nominal, _CONTROLLER)
        assert isinstance(problem, LinearProblem), problem


def test_lower_cuts_command_before_fanout_and_keeps_the_plant_delay():
    with jax.enable_x64(True):
        model = _fixture()
        assert isinstance(model, PreparedTrialExecution), model
        problem = lower(model, _CONTROLLER)
        assert isinstance(problem, LinearProblem), problem
        assert (problem.reference_rank, problem.steps) == (1, 3)
        np.testing.assert_allclose(problem.A, [[0.5]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(problem.B, [[1.0]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(problem.H, [[0.5]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(problem.D, [[1.0]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(problem.x0, [2.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(problem.X, [[1.0]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(problem.Y, [[0.5]], rtol=0, atol=1e-12)
        channels = {
            ModelAddress.from_text(address).to_authored_text(): channel for address, channel in problem.inputs.items()
        }
        noise = channels["out.noise.output"]
        np.testing.assert_allclose(noise.B, [[1.0]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(noise.D, [[1.0]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(noise.covariance, [[0.0625]], rtol=0, atol=1e-12)
        scaling = channels["out.command-noise.output"]
        np.testing.assert_array_equal(scaling.B, [[0.0]])
        np.testing.assert_array_equal(scaling.B_u, [[[1.0]]])
        np.testing.assert_array_equal(scaling.D_u, [[[1.0]]])
        assert scaling.B_x is None and scaling.D_x is None
        commands = jnp.array([[0.4], [-0.8], [0.2]])
        path = jnp.array([[2.0], [2.9], [2.15], [2.775]]) - 3.0
        expected = 1 + 0.1**2 + 0.85**2 + 0.4**2 + 0.8**2 + 0.2**2
        np.testing.assert_allclose(problem.cost.evaluate(path, commands), expected, rtol=0, atol=1e-12)


def test_lower_refuses_a_task_objective_centre_missing_from_reference():
    with jax.enable_x64(True):
        model = _fixture(share_goal=False, noise=False)
        assert isinstance(model, PreparedTrialExecution), model
        problems = lower(model, _CONTROLLER)
    assert isinstance(problems, tuple)
    assert problems[0].model_address is not None
    assert problems[0].model_address.to_authored_text() == "controller/inputs.reference"
    assert "goal" in problems[0].reason


def test_lower_accepts_a_quadratic_objective_with_widely_separated_weights():
    with jax.enable_x64(True):
        model = _fixture(noise=False, weights=("1e6", "1e-6"))
        assert isinstance(model, PreparedTrialExecution), model
        problem = lower(model, _CONTROLLER)
        assert isinstance(problem, LinearProblem), problem
        np.testing.assert_allclose(problem.X, [[1.0]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            (np.eye(1) - problem.A) @ problem.X, [[0.5]], rtol=0, atol=256 * np.finfo(float).eps,
        )
        np.testing.assert_allclose(
            problem.cost.evaluate(jnp.array([[0.0], [2.0], [0.0], [0.0]]), jnp.zeros((3, 1))),
            4e6, rtol=1e-12, atol=0,
        )
        np.testing.assert_allclose(
            problem.cost.R[:, 0, 0], np.full(3, 1e-6),
            rtol=0, atol=1e-15,
        )


@pytest.mark.parametrize("weight", ["1", "1e6"])
def test_lower_refuses_a_task_that_moves_the_cost_centre_off_equilibrium(weight):
    with jax.enable_x64(True):
        model = _fixture(equilibrium=False, noise=False, weights=(weight, "1"))
        assert isinstance(model, PreparedTrialExecution), model
        problems = lower(model, _CONTROLLER)
    assert isinstance(problems, tuple), problems
    assert problems[0].path == ("objective",)
    assert "outside the plant equilibrium" in problems[0].reason


def test_lower_names_the_gru_that_makes_the_plant_nonlinear():
    with jax.enable_x64(True):
        model = _fixture(nonlinear=True)
        assert isinstance(model, PreparedTrialExecution), model
        problems = lower(model, _CONTROLLER)
    assert isinstance(problems, tuple)
    assert problems[0].model_address is not None
    assert problems[0].model_address.to_authored_text() == "component.plant"


@pytest.mark.parametrize(("varies", "address"), [
    ("command", "wire.state#carry"),
    ("measurement", "in.controller.measurement"),
])
def test_lower_locates_first_time_varying_plant_derivative(varies, address):
    with jax.enable_x64(True):
        model = _fixture(noise=False, varies=varies)
        assert isinstance(model, PreparedTrialExecution), model
        problems = lower(model, _CONTROLLER)
    assert isinstance(problems, tuple)
    assert problems[0].model_address is not None
    assert problems[0].model_address.to_authored_text() == address
    assert "zero-based step 2" in problems[0].reason
