import jax
import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.compiler.model_templates import instantiate_model_template
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.request_specs import SynthesisRequestSpec
from feedbax.contracts.task_document import TaskDocument
from feedbax.contracts.training import TrialDocuments
from feedbax.execution.trial_execution import sample_trial
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.synthesis import PreparedSynthesis, synthesize_model
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.runtime.graph import GraphTraceRequest
from feedbax.tasks.document import TaskParameters


def _matrix(rows, columns, first):
    value = np.zeros((rows, columns))
    value[0, 0] = first
    return value.tolist()


def _endpoint(text):
    owner, port = text.split(".")
    if owner in {"inputs", "outputs"}:
        return {"owner": owner, "port": port}
    return {"owner": "component", "component": owner, "port": port}


def _wire(source, target):
    return {"source": _endpoint(source), "target": _endpoint(target)}


def _model(components, connected):
    controller = instantiate_model_template("feedbax.LinearController", components, .01)
    assert controller.interior.kind == "graph"
    gains = {
        "A": _matrix(4, 4, 1.5),
        "B": _matrix(4, 2, .25),
        "H": _matrix(4, 4, 2),
        "L": [_matrix(4, 4, value) for value in [.5, .25, .125]],
        "K": [_matrix(2, 4, value) for value in [1, 2, 3]],
        "X": _matrix(4, 1, .5),
        "Y": _matrix(4, 1, .75),
        "x0": _matrix(4, 1, 2),
    }
    document = controller.model_dump(mode="json")
    for name, gain in gains.items():
        document["interior"]["components"][name]["fields"]["gain"] = gain
    inputs = [{"id": "measurement", "name": "Measurement", "type": {"shape": [4]}}]
    wires = {
        "measurement": _wire("inputs.measurement", "controller.measurement"),
        "estimate": _wire("controller.estimate", "outputs.estimate"),
        "command": _wire("controller.command", "outputs.command"),
    }
    if connected:
        inputs.append({"id": "reference", "name": "Reference", "type": {"shape": [1]}})
        wires["reference"] = _wire("inputs.reference", "controller.reference")
    return ModelDocument.model_validate({
        "step_seconds": .01,
        "ports": {"inputs": inputs, "outputs": [
            {"id": "estimate", "name": "Estimate", "type": {"shape": [4]}},
            {"id": "command", "name": "Command", "type": {"shape": [2]}},
        ]},
        "interior": {"components": {"controller": document}, "wires": wires},
    })


def _task(connected):
    def cell(epoch, value):
        return {"id": epoch, "first_epoch": epoch, "last_epoch": epoch, "value": {
            "kind": "call", "function": "vector", "args": [
                {"kind": "literal", "value": number} for number in value
            ],
        }}

    epochs = ("first", "second", "third")
    signals = [{
        "id": "measurement", "name": "Measurement", "type": {"base": "real", "shape": [4]},
        "cells": [cell(epoch, [number, 0, 0, 0]) for epoch, number in zip(epochs, (5, 7, 0), strict=True)],
    }]
    if connected:
        signals.append({
            "id": "reference", "name": "Reference", "type": {"base": "real", "shape": [1]},
            "cells": [cell(epoch, [4]) for epoch in epochs],
        })
    return TaskDocument.model_validate({
        "id": "observer-task",
        "variables": [],
        "epochs": [{"id": epoch, "name": epoch, "end": {
            "kind": "length", "length": {"kind": "literal", "value": 1, "unit": "st"},
        }} for epoch in epochs],
        "signals": signals,
    })


@pytest.mark.parametrize(("connected", "estimates", "commands"), [
    pytest.param(True, [0, 1, 1.5], [0, -2, -4.5], id="driven"),
    pytest.param(False, [2, 3, 3.25], [-2, -6, -9.75], id="default"),
])
def test_library_controller_rolls_out_the_shifted_estimate_from_schedule_step_zero(connected, estimates, commands):
    bundle = load_application().bundle
    with jax.enable_x64(True):
        prepared = compile_trial_execution(
            _model(bundle.components, connected), _task(connected), bundle.components,
            bundle.expression_functions, python_tasks=bundle.python_tasks,
        )
        assert isinstance(prepared, PreparedTrialExecution), prepared
        execution, graph = prepared.execution, prepared.executable.graph
        key = jax.random.key(2)
        trial = sample_trial(execution.task, TaskParameters(), key, key)
        inputs = {port: trial.inputs[signal] for port, signal in execution.input_bindings}
        reset = execution.reset.prepare(
            graph, trial.inits, key=key, inputs=inputs, input_series=True, reset_values=trial.variables,
        )
        result, _, _, _ = graph.rollout_with_trace_and_history(
            inputs, reset.state, key=key, n_steps=3, trace=(), cycle_init=reset.cycle_init,
        )
    np.testing.assert_allclose(result["Estimate"][:, 0], estimates, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["Command"][:, 0], commands, rtol=0, atol=1e-12)


def _direct_measurement_request(components):
    controller = instantiate_model_template("feedbax.LinearController", components, .01).model_dump(mode="json")
    for name in ("A", "B", "H", "L", "K", "X", "Y", "x0"):
        gain = controller["interior"]["components"][name]["fields"]["gain"]
        gain["outputs"] = 1
        if name in ("K", "L", "H"):
            gain["steps"] = 3
    model = ModelDocument.model_validate({
        "step_seconds": .01,
        "ports": {"outputs": [
            {"id": "position", "name": "position", "type": {"shape": [1]}},
            {"id": "command", "name": "command", "type": {"shape": [1]}},
        ]},
        "interior": {
            "components": {
                "controller": controller,
                "initial-state": {
                    "kind": "leaf", "name": "Initial state", "type": "feedbax.Constant", "fields": {"value": [2.0]},
                },
                "plant": {"kind": "leaf", "name": "Advance", "type": "feedbax.Sum"},
                "state": {"kind": "leaf", "name": "Current state", "type": "feedbax.Input"},
            },
            "wires": {
                "reset": _wire("plant.output", "state.input") | {"attachments": [{
                    "kind": "delay", "id": "state-register", "delay": {"value": 1, "unit": "st"},
                    "initial_source": {"kind": "wire", "source": _endpoint("initial-state.output")},
                }]},
                "integrate": _wire("state.output", "plant.in_0"),
                "measure": _wire("plant.output", "controller.measurement"),
                "actuate": _wire("controller.command", "plant.in_1"),
                "position": _wire("plant.output", "outputs.position"),
                "command": _wire("controller.command", "outputs.command"),
            },
        },
    })
    task = TaskDocument.model_validate({
        "id": "hold", "variables": [], "signals": [], "epochs": [{"id": "hold", "name": "Hold", "end": {
            "kind": "length", "length": {"kind": "literal", "value": 3, "unit": "st"},
        }}],
    })
    objective = StoredObjectiveDocument.model_validate({"id": "quadratic", "terms": {
        signal: {"measure": f"sqnorm(outputs.{signal})", "reduction": "sum"}
        for signal in ("position", "command")
    }}).lower()
    return SynthesisRequestSpec(
        trial_documents=TrialDocuments(model=model, task=task, objective=objective),
        method="feedbax.lqg", settings={},
    )


def test_lqg_cancels_same_step_command_innovation_and_minimizes_the_hold_cost(tmp_path):
    bundle = load_application().bundle
    with jax.enable_x64(True):
        synthesized = synthesize_model(
            _direct_measurement_request(bundle.components), registry=bundle,
            artifacts=ImmutableArtifactBlobProvider(tmp_path),
        )
        assert isinstance(synthesized, PreparedSynthesis), synthesized
        model = synthesized.model
        key = jax.random.key(0)
        outputs, _, traces, _ = model.rollout_with_trace_and_history({}, model.init_state(key=key), key=key, n_steps=3, trace=(
            GraphTraceRequest("port", "innovation", scope=("controller",), node="innovation", port="out"),
        ))

    # For x[t+1] = x[t] + u[t], x[0] = 2 and three post-step costs
    # x[t+1]² + u[t]², completing the squares gives minimum cost 32/13.
    np.testing.assert_allclose(traces["innovation"], 0, rtol=0, atol=1e-12)
    command, position = (np.asarray(outputs[name]) for name in ("command", "position"))
    np.testing.assert_allclose(command[:, 0], np.array([-16, -6, -2]) / 13, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.sum(position ** 2 + command ** 2), 32 / 13, rtol=0, atol=1e-12)
