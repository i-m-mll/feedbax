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
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.linear import LinearProblem, lower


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


def _fixture(*, share_goal=True, noise=True, nonlinear=False, varies=None, weights=("1", "1")):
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
        "offset": _leaf("Gain", gain=0.5 if share_goal else 0.0),
        "update": _leaf("Sum"),
        "measurement": _leaf("Subtract"),
        "controller": controller,
        "register": _register(),
    }
    wires = {
        "state": _wire("update.output", "register.next", start=2.0),
        "previous": _wire("register.previous", "plant.input"),
        "decay": _wire("plant.output", "update.a"),
        "ref-offset": _wire("inputs.ref", "offset.input"),
        "equilibrium": _wire("offset.output", "update.b"),
        "drive": _wire("controller.command", "update.c"),
        "subtract": _wire("offset.output", "measurement.b"),
        "measure": _wire("update.output", "measurement.a"),
        "sense": _wire("measurement.out", "controller.measurement"),
        "ref-controller": _wire("inputs.ref", "controller.reference"),
        "observe": _wire("update.output", "outputs.next"),
        "effort": _wire("controller.command", "outputs.command"),
    }
    if noise:
        components.update({
            "noise": _leaf("Noise", std=0.25, shape=[1]),
            "command-noise": _leaf("Noise", std=0.5, shape=[1]),
            "scale-noise": _leaf("Multiply"),
            "motor": _leaf("Sum"),
        })
        wires["noise-addition"] = _wire("noise.output", "update.d")
        wires["noise-sample"] = _wire("command-noise.output", "scale-noise.a")
        wires["noise-scale"] = _wire("controller.command", "scale-noise.b")
        wires["motor-command"] = _wire("controller.command", "motor.a")
        wires["motor-noise"] = _wire("scale-noise.output", "motor.b")
        wires["drive"] = _wire("motor.output", "update.c")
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
        wires["coefficient"] = _wire("inputs.coefficient", "scheduled.a")
        if varies == "command":
            wires["scaled-command"] = _wire("controller.command", "scheduled.b")
            wires["drive"] = _wire("scheduled.output", "update.c")
        else:
            wires["scaled-measurement"] = _wire("measurement.out", "scheduled.b")
            wires["sense"] = _wire("scheduled.output", "controller.measurement")
    model = ModelDocument.model_validate({
        "step_seconds": 0.1, "ports": {"inputs": inputs, "outputs": _ports("next", "command")},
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
        "tracking": {"measure": "sqnorm(outputs.next - goal)", "reduction": "sum", "weight": weights[0]},
        "effort": {"measure": "sqnorm(outputs.command)", "reduction": "sum", "weight": weights[1]},
    }}).lower()
    bundle = load_application().bundle
    return compile_trial_execution(
        model, task, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
        objective=objective, initialization_key=jax.random.key(4),
    )


_CONTROLLER = ModelAddress(composites=(), element=ComponentElement(kind="component", id="controller"))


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
        expected = 0.1**2 + 0.85**2 + 0.225**2 + 0.4**2 + 0.8**2 + 0.2**2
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
            problem.cost.evaluate(jnp.array([[0.0], [2.0], [0.0], [0.0]]), jnp.zeros((3, 1))),
            1e6, rtol=1e-12, atol=0,
        )
        np.testing.assert_allclose(
            problem.cost.R[:, 0, 0], np.full(3, 1e6 + 1e-6),
            rtol=0, atol=1e-10,
        )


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
