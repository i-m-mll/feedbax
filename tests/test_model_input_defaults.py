import jax
import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.project import Project
from feedbax.contracts.task_document import TaskDocument
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.model_checkpoint import ModelParameterLayout
from feedbax.planner.project_plan import compile_project
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project


def _endpoint(text):
    owner, port = text.split(".")
    if owner in {"inputs", "outputs"}:
        return {"owner": owner, "port": port}
    return {"owner": "component", "component": owner, "port": port}


def _wire(source, target):
    return {"source": _endpoint(source), "target": _endpoint(target)}


def _model(driven):
    result = {"id": "result", "name": "Result", "type": {"shape": [1]}}
    source = {"id": "source", "name": "Source", "type": {"shape": [1]}}
    inside = {
        "kind": "composite", "name": "Adder",
        "ports": {
            "inputs": [source | {"default": {"value": [.25]}}],
            "outputs": [result],
        },
        "interior": {
            "components": {
                "offset": {"kind": "leaf", "name": "Offset", "type": "feedbax.Constant", "fields": {"value": [3.75]}},
                "sum": {"kind": "leaf", "name": "Sum", "type": "feedbax.Sum"},
            },
            "wires": {
                "source": _wire("inputs.source", "sum.a"),
                "offset-feed": _wire("offset.output", "sum.b"),
                "result": _wire("sum.output", "outputs.result"),
            },
        },
    }
    wires = {"result": _wire("adder.result", "outputs.result")}
    if driven:
        wires["source"] = _wire("inputs.source", "adder.source")
    return ModelDocument.model_validate({
        "step_seconds": .01, "ports": {
            "inputs": [source | {"default": {"value": [2.5]}}] if driven else [], "outputs": [result],
        },
        "interior": {"components": {"adder": inside}, "wires": wires},
    })


@pytest.mark.parametrize(("driven", "expected"), [(False, 4.0), (True, 6.25)])
@pytest.mark.parametrize("bits", [32, 64])
def test_model_defaults_feed_an_unwired_composite_port_and_respect_an_existing_driver(driven, expected, bits):
    bundle = load_application().bundle
    task = TaskDocument.model_validate({
        "id": "hold", "variables": [], "signals": [], "epochs": [{"id": "hold", "name": "Hold", "end": {
            "kind": "length", "length": {"kind": "literal", "value": 2, "unit": "st"},
        }}],
    })
    with jax.enable_x64(bits == 64):
        prepared = compile_trial_execution(
            _model(driven), task, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
        )
        assert isinstance(prepared, PreparedTrialExecution), prepared
        graph = prepared.executable.graph
        key = jax.random.key(0)
        rollout, _, _ = graph.rollout_with_trace({}, graph.init_state(key=key), n_steps=2, key=key, trace=())
        layout = ModelParameterLayout.from_model(prepared.lowered, graph)
    assert not layout.arrays
    assert rollout["Result"].dtype == np.dtype(f"float{bits}")
    np.testing.assert_array_equal(rollout["Result"], [[expected], [expected]])


def test_named_model_default_is_admitted_for_train_synthesize_and_evaluate():
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    source = raw["steps"]["train"]["base"]["inline"]["trial_documents"]
    model = raw["documents"][source["model"]["document"]]["payload"]
    task = raw["documents"][source["task"]["document"]]["payload"]
    model["ports"]["inputs"]["target_pos"]["default"] = {"value": [0.0, 0.0]}
    del task["signals"]["target_pos"]
    raw["steps"]["fit"] = {
        "kind": "synthesize", "label": "Fit", "base": {"inline": {
            **source, "method": "feedbax.constant_parameters",
        }},
    }
    raw["steps"]["check"] = managed_evaluation_step("train")
    plan = compile_project(Project.model_validate(raw))

    assert not plan.diagnostics, plan.diagnostics
    assert {run.kind for run in plan.runs} == {"train", "synthesize", "evaluate"}
    assert not any(run.admission_problem for run in plan.runs)
