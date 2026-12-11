import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.compiler.serialization import graph_to_spec
from feedbax.contracts.model_address import ComponentPortAddress, ModelAddress, PortElement
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import TaskDocument
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.model_checkpoint import ModelParameterLayout
from feedbax.linear import Linearization, linearize
from feedbax.runtime.raw_state import bind_raw_state
from feedbax.tasks.document import TaskParameters
from tests.support.application_registry import application_registries
from tests.support.linearize import _trial


def _compile(gain, steps=3):
    bundle = application_registries()
    model = ModelDocument.model_validate({
        "step_seconds": 0.01,
        "ports": {
            "inputs": [{"id": "drive", "name": "Drive", "type": {"shape": [2]}}],
            "outputs": [{"id": "response", "name": "Response", "type": {"shape": [1]}}],
        },
        "interior": {
            "components": {
                "gain": {"kind": "leaf", "name": "Gain", "type": "feedbax.MatrixGain", "fields": {"gain": gain}},
            },
            "wires": {
                "drive": {
                    "source": {"owner": "inputs", "port": "drive"},
                    "target": {"owner": "component", "component": "gain", "port": "input"},
                },
                "read": {
                    "source": {"owner": "component", "component": "gain", "port": "output"},
                    "target": {"owner": "outputs", "port": "response"},
                },
            },
        },
    })
    authored = StoredModelDocument.from_lowered(model, bundle.components)
    model = StoredModelDocument.model_validate_json(authored.model_dump_json()).lower(bundle.components)
    task = TaskDocument.model_validate({
        "id": "scale",
        "variables": [],
        "epochs": [{"id": "main", "name": "Main", "end": {
            "kind": "length", "length": {"kind": "literal", "value": steps, "unit": "st"},
        }}],
        "signals": [{
            "id": "drive", "name": "Drive", "type": {"base": "real", "shape": [2]},
            "cells": [{"id": "drive", "first_epoch": "main", "last_epoch": "main", "value": {
                "kind": "call", "function": "vector", "args": [
                    {"kind": "literal", "value": 2}, {"kind": "literal", "value": 5},
                ],
            }}],
        }],
    })
    return compile_trial_execution(
        model, task, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
    )


def _rollout(graph, steps, state=None):
    key = jax.random.key(1)
    if state is None:
        state = graph.init_state(key=key)
    values, state, _ = graph.rollout_with_trace(
        {"Drive": jnp.broadcast_to(jnp.array([2.0, 5.0]), (steps, 2))},
        state, key=key, n_steps=steps, trace=(),
    )
    return values["Response"], state


def test_matrix_gain_resumes_at_the_next_matrix_after_two_steps():
    gains = [[[1, 0]], [[0, -2]], [[3, -1]]]
    built = _compile(gains)
    assert isinstance(built, PreparedTrialExecution), built
    assert not ModelParameterLayout.from_model(built.lowered, built.executable.graph).addresses
    first, state = _rollout(built.executable.graph, 2)
    resumed, _ = _rollout(built.executable.graph, 1, state)
    np.testing.assert_array_equal(first, [[2.0], [-10.0]])
    np.testing.assert_array_equal(resumed, [[1.0]])


@pytest.mark.parametrize(("steps", "weights", "response"), [
    (None, [[3., -1.]], [[1.], [1.], [1.]]),
    (3, [[[3., -1.]], [[0., 1.]], [[2., 0.]]], [[1.], [5.], [4.]]),
])
def test_parameter_gain_takes_weights_without_losing_its_authored_configuration(steps, weights, response):
    gain = {"kind": "parameter", "outputs": 1}
    if steps is not None:
        gain["steps"] = steps
    built = _compile(gain)
    assert isinstance(built, PreparedTrialExecution), built
    layout = ModelParameterLayout.from_model(built.lowered, built.executable.graph)
    address, = layout.addresses
    values, _ = _rollout(built.executable.graph, 3)
    np.testing.assert_array_equal(values, [[0.0], [0.0], [0.0]])
    filled = layout.apply({address: jnp.array(weights)})
    values, _ = _rollout(filled, 3)
    np.testing.assert_array_equal(values, response)
    restored = graph_to_spec(filled, application_registries().components).nodes["gain"].params["gain"]
    assert restored == {"kind": "parameter", "outputs": 1, "steps": steps}


def test_encoded_matrix_gain_rolls_out_without_losing_its_array_declaration():
    gain = {
        "schema_id": "feedbax.spec.component_param.array_value",
        "schema_version": "feedbax.spec.component_param.array_value.v1",
        "encoding": "constant", "value": 3.0, "shape": [1, 2], "dtype": "float32", "nonfinite": "forbid",
    }
    built = _compile(gain)
    assert isinstance(built, PreparedTrialExecution), built
    values, _ = _rollout(built.executable.graph, 3)
    np.testing.assert_array_equal(values, [[21.0], [21.0], [21.0]])
    restored = graph_to_spec(built.executable.graph, application_registries().components)
    assert restored.nodes["gain"].params["gain"] == gain


@pytest.mark.parametrize("gain", [
    [[1, 0]],
    [[[1, 0]], [[0, -2]], [[3, -1]]],
])
def test_evaluate_rolls_out_matrix_gain_without_recording_a_clock(gain):
    built = _compile(gain)
    assert isinstance(built, PreparedTrialExecution), built
    graph = built.executable.graph
    layout = bind_raw_state(graph, built.executable.resolved.graph)
    evaluated = built.execution.evaluate(
        graph, None, TaskParameters(), key=jax.random.key(1), trial_ids=("one",), capture_state=layout.capture,
    )
    assert evaluated.history == {}


def test_linearize_scheduled_gain_uses_the_matrix_at_each_nominal_step():
    gains = [[[1, 0]], [[0, -2]], [[3, -1]]]
    built = _compile(gains)
    assert isinstance(built, PreparedTrialExecution), built
    drive, response = (
        ModelAddress(composites=(), element=PortElement(kind="port", end=ComponentPortAddress(
            owner="component", component="gain", port=port, direction=port,
        )))
        for port in ("input", "output")
    )
    result = linearize(built, _trial(built), inputs=[drive], outputs=[response])
    assert isinstance(result, Linearization), result
    assert not result.layout
    np.testing.assert_array_equal(result.D, gains)


@pytest.mark.parametrize("gain", [
    [[[1, 0]], [[0, 1]]],
    {"kind": "parameter", "outputs": 1, "steps": 2},
])
def test_longer_task_is_refused_at_the_matrix_gain_before_rollout(gain):
    problems = _compile(gain)
    assert isinstance(problems, tuple), problems
    problem, = problems
    assert problem.model_address is not None
    assert problem.model_address.stored_path() == ("interior", "components", "gain")
