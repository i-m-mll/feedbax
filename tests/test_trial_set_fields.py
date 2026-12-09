"""A Set in trials must switch the authored model without changing off trials."""

from copy import deepcopy
from dataclasses import replace

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from feedbax.builtins.training import StandardTrainingSettings, supervised_gradient
from feedbax.application.composition import application_python_tasks
from feedbax.component_registry import ComponentRegistry
from feedbax.compiler.set_fields import lower_trial_sets
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_document import GraphInterior, InterventionAttachment, ModelDocument
from feedbax.contracts.project import Project, RootDocument
from feedbax.contracts.project_sweep import TrialSetField
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.contracts.stored_model import StoredModelDocument, stored_model_attachment
from feedbax.contracts.task_document import SetInterventionKey, StoredTaskDocument, TaskDocument
from feedbax.execution.trial_record import intervention_windows
from feedbax.execution.trial_resolution import (
    PreparedTrialExecution, PreviewTrialSource, compile_trial_execution, preview_trial_source,
)
from feedbax.planner.project_plan import compile_project
from feedbax.runtime._graph_key_schedule import model_initialization_key
from feedbax.tasks.document import TaskParameters
from feedbax.training.method_runtime import TrainingContext, TrainingLoop, initialize_method
from feedbax.training.methods import TrainingMethodRegistry
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from tests.test_document_train_pair import authored_documents, document_project



def _intervention_fixture(attachments, variables):
    model = ModelDocument.model_validate({
        "step_seconds": 0.01,
        "ports": {
            "inputs": [{"id": "drive", "name": "drive", "type": {"shape": [2]}}],
            "outputs": [{"id": "command", "name": "command", "type": {"shape": [2]}}],
        },
        "interior": {
            "components": {"relay": {"kind": "leaf", "name": "Relay", "type": "feedbax.Input"}},
            "wires": {
                "in": {"source": {"owner": "inputs", "port": "drive"},
                       "target": {"owner": "component", "component": "relay", "port": "input"}},
                "out": {
                    "source": {"owner": "component", "component": "relay", "port": "output"},
                    "target": {"owner": "outputs", "port": "command"},
                    "attachments": attachments,
                },
            },
        },
    })
    task = TaskDocument.model_validate({
        "id": "task", "fixed_steps": 5,
        "variables": variables,
        "epochs": [{"id": "move", "name": "Move", "end": {"kind": "length", "length": {
            "kind": "literal", "value": 5, "unit": "st",
        }}}],
        "signals": [{
            "id": "drive", "name": "drive", "type": {"base": "real", "shape": [2]},
            "cells": [{"id": "drive", "first_epoch": "move", "last_epoch": "move", "value": {
                "kind": "call", "function": "vector",
                "args": [{"kind": "literal", "value": value} for value in (1.0, 2.0)],
            }}],
        }],
    })
    return model, task


@pytest.mark.parametrize("operation, slot, parameter, changed, source", [
    ("scale", "factor", 3.0, [3.0, 6.0], "task"),
    ("add", "value", 3.0, [4.0, 5.0], "task"),
    ("clamp", "high", 1.5, [1.0, 1.5], "task"),
    pytest.param("add", "value", 0.002, [1.002, 2.002], "literal", id="scalar-float64"),
    pytest.param("scale", "factor", 0.002, [0.002, 0.004], "literal", id="scale-float64"),
    pytest.param("clamp", "high", 1.002, [1.0, 1.002], "literal", id="clamp-float64"),
    pytest.param("add", "value", [0.002, 0.0], [1.002, 2.0], "set", id="set-vector-float64"),
])
def test_timed_intervention_reads_its_operand_on_its_exact_window(operation, slot, parameter, changed, source):
    functions, *_ = authored_documents()
    operand = {"kind": "task", "variable": "gain"} if source == "task" else {"kind": "value", "value": parameter}
    operands = {slot: operand}
    if operation == "clamp":
        operands["low"] = {"kind": "value", "value": -1.0}
    attachment = {
        "kind": "intervention", "operation": operation, "operands": operands,
        "window": {"spans": [{
            "kind": "interval",
            "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": {"value": 2, "unit": "st"}},
            "end": {"offset": {"value": 2, "unit": "st"}},
        }]},
    }
    model, task = _intervention_fixture(
        [] if source == "set" else [{"id": "pulse", **attachment}],
        [{
            "id": "gain", "name": "gain", "type": {"base": "real"}, "value": {"kind": "literal", "value": parameter},
        }] if source == "task" else [],
    )
    with jax.enable_x64(source != "task" or jax.config.x64_enabled):
        registry = ComponentRegistry()
        if source == "set":
            stored = stored_model_attachment(InterventionAttachment.model_validate(attachment | {"id": "pulse"}))
            bank = RootDocument(label="Document", schema=SET_DOCUMENT_SCHEMA_ID, payload={"entries": {"pulse": {
                "label": "Pulse",
                "differences": {"/interior/wires/out/attachments": {"value": {"pulse": stored.model_dump(mode="json")}}},
            }}})
            field = TrialSetField.model_validate({"axis": {"set": "bank"}, "sampling": {"kind": "weighted", "none": 0}})
            model, task, _ = lower_trial_sets(model, task, {"bank": field}, {"bank": bank}.get, registry, functions=functions)
        compiled = compile_trial_execution(
            model, task, registry, functions, python_tasks=application_python_tasks(),
        )
        assert isinstance(compiled, PreparedTrialExecution), compiled
        trial = compiled.execution.task.ahead(TaskParameters(), jr.key(0), jr.key(1))
        graph = compiled.executable.graph
        inputs = {port: trial.inputs[signal] for port, signal in compiled.execution.input_bindings}
        reset = compiled.execution.reset.prepare(graph, trial.inits, key=jr.key(2), inputs=inputs)
        after, _ = graph(inputs, reset.state, key=jr.key(3), n_steps=5, cycle_init=reset.cycle_init)
        nominal = [1.0, 2.0]
        np.testing.assert_array_equal(after["command"], [nominal, nominal, changed, changed, nominal])


_PULSE = {
    "kind": "intervention", "operation": "add", "operands": {"value": {"kind": "value", "value": [0.5, 0.0]}},
    "window": {"spans": [{
        "kind": "interval",
        "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": {"value": 2, "unit": "st"}},
        "end": {"offset": {"value": 2, "unit": "st"}},
    }]},
}


def _fan_out_fixture():
    """`drive` reaches a gain (into `command`) and `aim`, through an Identity named `target`."""
    model, task = _intervention_fixture([], [])
    model = model.model_copy(update={
        "ports": model.ports.model_validate(model.ports.model_dump() | {"outputs": [
            {"id": "command", "name": "command", "type": {"shape": [2]}},
            {"id": "aim", "name": "aim", "type": {"shape": [2]}},
        ]}),
        "interior": GraphInterior.model_validate({
            "components": {
                "target": {"kind": "leaf", "name": "Target", "type": "feedbax.Identity"},
                "gain": {"kind": "leaf", "name": "Gain", "type": "feedbax.Scale", "fields": {"scale": 2.0}},
            },
            "wires": {
                "target-in": {"source": {"owner": "inputs", "port": "drive"},
                              "target": {"owner": "component", "component": "target", "port": "input"}},
                "a": {"source": {"owner": "component", "component": "target", "port": "output"},
                      "target": {"owner": "component", "component": "gain", "port": "input"}},
                "b": {"source": {"owner": "component", "component": "target", "port": "output"},
                      "target": {"owner": "outputs", "port": "aim"}},
                "c": {"source": {"owner": "component", "component": "gain", "port": "output"},
                      "target": {"owner": "outputs", "port": "command"}},
            },
        }),
    })
    return model, task


@pytest.mark.parametrize("path, owner", [
    ("/interior/wires/target-in/attachments", {"kind": "wire", "id": "target-in"}),
    ("/interior/attachments/sources/drive", {"kind": "port", "end": {"owner": "inputs", "port": "drive"}}),
    ("/interior/components/target/attachments/sources/output", {"kind": "port", "end": {
        "owner": "component", "component": "target", "port": "output", "direction": "output",
    }}),
], ids=["wire", "model-input", "component-output"])
def test_a_set_entry_places_an_intervention_on_any_chain_owner(path, owner):
    functions, *_ = authored_documents()
    registry = ComponentRegistry()
    model, task = _fan_out_fixture()
    stored = stored_model_attachment(InterventionAttachment.model_validate(_PULSE | {"id": "pulse"}))
    bank = RootDocument(label="Document", schema=SET_DOCUMENT_SCHEMA_ID, payload={"entries": {"pulse": {
        "label": "Pulse", "differences": {path: {"value": {"pulse": stored.model_dump(mode="json")}}},
    }}})
    field = TrialSetField.model_validate({"axis": {"set": "bank"}, "sampling": {"kind": "weighted", "none": 0}})
    model, task, _ = lower_trial_sets(model, task, {"bank": field}, {"bank": bank}.get, registry, functions=functions)
    compiled = compile_trial_execution(model, task, registry, functions, python_tasks=application_python_tasks())
    assert isinstance(compiled, PreparedTrialExecution), compiled
    trial = compiled.execution.task.ahead(TaskParameters(), jr.key(0), jr.key(1))
    graph = compiled.executable.graph
    inputs = {port: trial.inputs[signal] for port, signal in compiled.execution.input_bindings}
    reset = compiled.execution.reset.prepare(graph, trial.inits, key=jr.key(2), inputs=inputs)
    after, _ = graph(inputs, reset.state, key=jr.key(3), n_steps=5, cycle_init=reset.cycle_init)
    nominal, jumped = [1.0, 2.0], [1.5, 2.0]
    aim = [nominal, nominal, jumped, jumped, nominal]
    np.testing.assert_allclose(after["aim"], aim)
    np.testing.assert_allclose(after["command"], 2 * np.asarray(aim))

    address = ModelAddress.model_validate({"composites": [], "element": {"kind": "attachment", "id": "pulse", "parent": owner}})
    windows = intervention_windows(trial.inputs, task)
    key = SetInterventionKey(address=address, axis="bank", entry="pulse").to_text()
    assert list(windows) == [key]
    assert np.flatnonzero(windows[key]).tolist() == [2, 3]


def _windowed_scale_project(depth: int) -> Project:
    functions, _, _, objective = authored_documents()
    flat, task = _intervention_fixture([], [])
    scope = tuple(f"stage-{index}" for index in range(depth))
    model = flat
    for name in reversed(scope):
        model = model.model_copy(update={"interior": GraphInterior.model_validate({
            "components": {name: {"kind": "composite", "name": name, "ports": model.ports,
                                  "interior": model.interior}},
            "wires": {
                "in": {"source": {"owner": "inputs", "port": "drive"},
                       "target": {"owner": "component", "component": name, "port": "drive"}},
                "out": {"source": {"owner": "component", "component": name, "port": "command"},
                        "target": {"owner": "outputs", "port": "command"}},
            },
        })})

    wire_path = "".join(f"/interior/components/{name}" for name in scope) + "/interior/wires/out"
    raw = document_project((functions, model, task, objective), evaluation=True)
    raw["documents"]["bank"] = {"label": "Bank", "schema": SET_DOCUMENT_SCHEMA_ID, "payload": {
        "entries": {"pulse": {"label": "Scale pulse", "differences": {
            f"{wire_path}/attachments": {"value": {"pulse": {
                "kind": "intervention", "operation": "scale",
                "operands": {"factor": {"kind": "value", "value": 3}},
                "window": {"spans": [{
                    "kind": "interval",
                    "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": "2 st"},
                    "end": {"offset": "2 st"},
                }]},
            }}},
        }}},
    }}
    placement = {"axis": {"set": "bank"}, "sampling": {"kind": "weighted", "none": 0}}
    train = raw["steps"]["train"]
    train["base"]["inline"]["trial_documents"]["input_bindings"] = {"drive": "drive"}
    evaluate = raw["steps"]["baseline"]
    evaluate["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    evaluate["set_fields"] = {"bank": placement}
    return Project.model_validate(raw)


def test_trial_set_scales_the_same_rollout_at_each_composite_depth():
    functions, *_ = authored_documents()
    registry = ComponentRegistry()
    outputs = []
    for depth in range(3):
        project = _windowed_scale_project(depth)
        plan = compile_project(project)
        assert not plan.diagnostics, (depth, plan.diagnostics)
        (evaluate,) = (run for run in plan.runs if run.key.step == "baseline")
        assert evaluate.admission_problem is None, (depth, evaluate.admission_problem)

        model = StoredModelDocument.model_validate(project.documents["reach-model"].payload).lower(registry)
        task = StoredTaskDocument.model_validate(project.documents["task"].payload).lower()
        lowered, paired, _ = lower_trial_sets(
            model, task, project.steps["baseline"].set_fields,
            project.documents.get, registry, functions=functions,
        )
        compiled = compile_trial_execution(
            lowered, paired, registry, functions, python_tasks=application_python_tasks(),
        )
        assert isinstance(compiled, PreparedTrialExecution), (depth, compiled)
        trial = compiled.execution.task.ahead(TaskParameters(), jr.key(0), jr.key(1))
        graph = compiled.executable.graph
        inputs = {port: trial.inputs[signal] for port, signal in compiled.execution.input_bindings}
        reset = compiled.execution.reset.prepare(graph, trial.inits, key=jr.key(2), inputs=inputs)
        after, _ = graph(inputs, reset.state, key=jr.key(3), n_steps=5, cycle_init=reset.cycle_init)
        outputs.append(after["command"])

    base = [[1.0, 2.0], [1.0, 2.0], [3.0, 6.0], [3.0, 6.0], [1.0, 2.0]]
    np.testing.assert_array_equal(outputs[0], base)
    np.testing.assert_array_equal(outputs[1], outputs[0], err_msg="one composite")
    np.testing.assert_array_equal(outputs[2], outputs[0], err_msg="two composites")


def test_trial_set_still_refuses_a_target_change_on_the_inner_wire():
    project = _windowed_scale_project(2).model_dump(mode="json", by_alias=True, exclude_unset=True)
    differences = project["documents"]["bank"]["payload"]["entries"]["pulse"]["differences"]
    (attachment_path,) = differences
    differences[attachment_path.removesuffix("/attachments") + "/target"] = {"value": {
        "owner": "component", "component": "relay", "port": "input",
    }}
    plan = compile_project(Project.model_validate(project))
    assert [run.key.step for run in plan.runs] == ["train"]
    (row,) = (row for row in plan.rows if row.key.step == "baseline")
    (problem,) = row.problems
    assert problem.path == "/set_fields/bank/entries/pulse"


def test_curl_set_entry_uses_its_amplitude_and_onset_draws():
    registry = ComponentRegistry()
    functions, *_ = authored_documents()

    def port(owner, id_, component=None):
        return {"owner": owner, "port": id_} | ({"component": component} if component else {})

    def wire(a, b):
        return {"source": a, "target": b}

    def address(kind, **fields):
        return ModelAddress.model_validate({"composites": [], "element": {"kind": kind, **fields}}).to_authored_text()

    command = port("component", "output", "drive")
    effector = port("component", "effector", "plant")
    model = ModelDocument.model_validate({
        "step_seconds": 0.01,
        "ports": {
            "inputs": [{"id": "drive", "name": "drive", "type": {"shape": [2]}}],
            "outputs": [{"id": "force", "name": "force", "type": {"shape": [2]}},
                        {"id": "effector", "name": "effector", "type": {}}],
        },
        "interior": {
            "components": {
                "drive": {"kind": "leaf", "name": "Drive", "type": "feedbax.Input"},
                "plant": {"kind": "leaf", "name": "Plant", "type": "feedbax.PointMass"},
            },
            "wires": {
                "input": wire(port("inputs", "drive"), port("component", "input", "drive")),
                "force": wire(command, port("component", "force", "plant")),
                "show-force": wire(command, port("outputs", "force")),
                "motion": wire(effector, port("outputs", "effector")),
            },
        },
    })
    task = TaskDocument.model_validate({
        "id": "trial", "variables": [],
        "epochs": [{"id": "move", "name": "Move", "end": {"kind": "length", "length": {
            "kind": "literal", "value": 10, "unit": "st",
        }}}],
        "signals": [{"id": "drive", "name": "drive", "type": {"base": "real", "shape": [2]},
                     "cells": [{"id": "force", "first_epoch": "move", "last_epoch": "move", "value": {
                         "kind": "call", "function": "vector",
                         "args": [{"kind": "literal", "value": n} for n in (1.0, 0.0)],
                     }}]}],
    })
    intervention = {"kind": "attachment", "id": "pulse", "parent": {"kind": "wire", "id": "input"}}
    bank = RootDocument(label="Document", schema=SET_DOCUMENT_SCHEMA_ID, payload={"entries": {"curl": {
        "label": "Curl",
        "task_variables": {
            "amp": {"label": "Amplitude", "type": {"base": "real"}, "value": "choice(1, 2)"},
            "onset": {"label": "Onset", "type": {"base": "real", "dimensions": {"time": 1}},
                      "value": "choice(0.02 s, 0.04 s)"},
        },
        "task_links": {
            address(
                "field", parent={"kind": "component", "id": "curl"}, path=["fields", "scale"],
            ): "amp",
            address(
                "field", parent=intervention, path=["window", "spans", 0, "start", "offset"],
            ): "onset",
        },
        "differences": {
            "/interior/components/curl": {"value": {
                "kind": "leaf", "label": "Curl", "type": "feedbax.CurlField", "fields": {"active": True},
            }},
            "/interior/wires/curl-input": {"value": wire(effector, port("component", "effector", "curl"))},
            "/interior/wires/input/attachments": {"value": {"pulse": {
                "kind": "intervention", "operation": "add", "operands": {"value": {
                    "kind": "wire", "source": port("component", "force", "curl"),
                }},
                "window": {"spans": [{
                    "kind": "interval", "start": {
                        "anchor": {"kind": "epoch", "epoch": "move", "edge": "start"},
                        "offset": "0 st",
                    }, "end": {"offset": "2 st"},
                }]},
            }}},
        },
    }}})
    sampled = TrialSetField.model_validate({"axis": {"set": "bank"}, "sampling": {"kind": "weighted"}})
    model, task, _ = lower_trial_sets(model, task, {"bank": sampled}, {"bank": bank}.get, registry, functions=functions)
    execution = compile_trial_execution(model, task, registry, functions, python_tasks=application_python_tasks())
    assert isinstance(execution, PreparedTrialExecution), execution
    parameters = TaskParameters()
    trials, keys = execution.execution.sample_trials(parameters, run_key=jr.key(1), update_key=jr.key(2), count=16)
    graph = execution.executable.graph

    def rollout(trial, key):
        inputs = {port: trial.inputs[signal] for port, signal in execution.execution.input_bindings}
        reset = execution.execution.reset.prepare(graph, trial.inits, key=key, inputs=inputs)
        return graph(inputs, reset.state, key=key, n_steps=10, cycle_init=reset.cycle_init)[0]

    outputs = jax.vmap(rollout)(trials, keys)
    velocity = np.asarray(outputs["effector"].vel)
    input_velocity = np.concatenate((np.zeros_like(velocity[:, :1]), velocity[:, :-1]), axis=1)
    names = {variable.name: variable.id for variable in task.variables}
    amps = np.asarray(trials.variables[names["curl · Amplitude"]])
    onset = np.rint(np.asarray(trials.variables[names["curl · Onset"]]) / 0.01).astype(int)
    selected = np.asarray(trials.variables["bank"], dtype=bool)
    assert set(onset) == {2, 4} and set(amps) == {1.0, 2.0} and set(selected) == {False, True}
    steps = np.arange(10)
    gate = selected[:, None] & (onset[:, None] <= steps) & (steps < onset[:, None] + 2)
    curl = amps[:, None, None] * input_velocity[..., ::-1] * np.array([-1.0, 1.0])
    expected = np.array([1.0, 0.0]) + np.where(gate[..., None], curl, 0.0)
    dtype = np.dtype("float64" if jax.config.x64_enabled else "float32")
    assert amps.dtype == outputs["force"].dtype == velocity.dtype == dtype
    tolerance = 8 * np.finfo(dtype).eps
    np.testing.assert_allclose(outputs["force"], expected, rtol=tolerance, atol=tolerance)


def _conditioned_project(sampling):
    authored = authored_documents()
    raw = document_project(authored)
    task = raw["documents"]["task"]["payload"]
    task["variables"]["trial-kind"] = {
        "label": "trial_kind", "type": {"base": "integer"},
        "value": "choice(0, 1, 2)",
    }
    placements = {}
    for kind, axis in enumerate(("reach", "hold")):
        bank = f"{axis}-bank"
        raw["documents"][bank] = {"label": "Document", "schema": "feedbax.set_document.v2", "payload": {
            "entries": {"first": {"label": "First"}, "second": {"label": "Second"}},
        }}
        placements[axis] = {
            "axis": {"set": bank}, "sampling": sampling,
            "condition": f"'trial-kind' == {kind}",
        }
    raw["steps"]["train"]["set_fields"] = placements
    return authored[0], raw


@pytest.mark.parametrize("sampling", [{"kind": "weighted", "none": 0}, {"kind": "cooccurring"}])
def test_trial_set_conditions_select_none_and_preserve_the_eligible_draws(sampling):
    functions, raw = _conditioned_project(sampling)

    def sample():
        plan = compile_project(Project.model_validate(raw))
        assert not plan.diagnostics, plan.diagnostics
        (run,) = plan.runs
        assert run.admission_problem is None, run.problems
        documents = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec.trial_documents
        compiled = compile_trial_execution(
            documents.model, documents.task, ComponentRegistry(), functions, python_tasks=application_python_tasks(),
            input_bindings=documents.input_bindings,
        )
        assert isinstance(compiled, PreparedTrialExecution), compiled
        trials, _ = compiled.execution.sample_trials(TaskParameters(), run_key=jr.key(17), update_key=jr.key(31), count=120)
        selected = {item.id: item.set_choices for item in documents.task.variables if item.set_choices is not None}
        return trials.variables, selected

    conditional, selected = sample()
    for placement in raw["steps"]["train"]["set_fields"].values():
        del placement["condition"]
    unconditional, original = sample()
    assert selected == original
    kinds = np.asarray(conditional["trial-kind"])
    assert set(kinds) == {0, 1, 2}
    np.testing.assert_array_equal(kinds, unconditional["trial-kind"])
    for variable, choices in selected.items():
        active = kinds == ("reach-bank", "hold-bank").index(choices.set)
        assert np.asarray(conditional[variable])[active].any()
        np.testing.assert_array_equal(conditional[variable], np.where(active, unconditional[variable], 0))


@pytest.mark.parametrize(("sampling", "condition"), [
    ({"kind": "listed"}, True),
    ({"kind": "weighted"}, 2),
    ({"kind": "weighted"}, "reach"),
    ({"kind": "weighted"}, "'step-flag'"),
])
def test_trial_set_condition_problem_names_the_placement(sampling, condition):
    _, raw = _conditioned_project(sampling)
    raw["documents"]["task"]["payload"]["variables"]["step-flag"] = {
        "label": "step_flag", "type": {"base": "boolean"},
        "value": "time > 0 s",
    }
    raw["steps"]["train"]["set_fields"] = {
        "reach": raw["steps"]["train"]["set_fields"]["reach"] | {"condition": condition},
    }
    plan = compile_project(Project.model_validate(raw))
    (row,) = plan.rows
    assert any(problem.path == "/set_fields/reach/condition" for problem in row.problems), (
        row.problems
    )


def test_weighted_set_switches_real_training_trials_at_the_window_boundaries():
    functions, model, task, objective = authored = authored_documents()
    raw = document_project(authored)
    window = {"spans": [{
        "kind": "interval",
        "start": {
            "anchor": {"kind": "epoch", "edge": "start", "epoch": "move"},
            "offset": "choice(15 st, 30 st, 45 st)",
        },
        "end": {"offset": "5 st"},
    }]}
    entries = {
        name: {"label": name.upper(), "differences": {"/interior/wires/effector-wire/attachments": {
            "value": {name: {
                "kind": "intervention", "operation": "add", "operands": {"value": {"kind": "value", "value": vector}},
                "window": window,
            }},
        }}}
        for name, vector in {"x": "[1, 0]", "y": "[0, 2]", "z": "[-3, -3]"}.items()
    }
    raw["documents"]["bank"] = {"label": "Bank", "schema": "feedbax.set_document.v2", "payload": {"entries": entries}}
    raw["steps"]["train"]["set_fields"] = {"bank": {
        "axis": {"set": "bank"},
        "sampling": {"kind": "weighted", "weights": {"x": 2, "y": 3, "z": 4}, "none": 1},
    }}
    plan = compile_project(Project.model_validate(raw))
    assert not plan.diagnostics, plan.diagnostics
    (run,) = plan.runs
    assert run.admission_problem is None, run.problems
    document = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec.trial_documents
    registry = ComponentRegistry()
    seed = 4

    def prepare(model, task):
        result = compile_trial_execution(
            model, task, registry, functions, python_tasks=application_python_tasks(),
            objective=objective, input_bindings=document.input_bindings,
            initialization_key=model_initialization_key(seed),
        )
        assert isinstance(result, PreparedTrialExecution), result
        return result

    compiled = prepare(document.model, document.task)
    nominal = prepare(model, task)
    parameters = TaskParameters()
    representative = preview_trial_source(
        document.model, document.task, registry, functions, python_tasks=application_python_tasks(),
        input_bindings=document.input_bindings, nominal=True,
    )
    assert isinstance(representative, PreviewTrialSource), representative
    assert int(representative.task.ahead(parameters, jr.key(0), jr.key(0)).variables["bank"]) == 3
    sampled, _ = compiled.execution.sample_trials(parameters, run_key=jr.key(0), update_key=jr.key(1), count=2000)
    variable = next(variable for variable in document.task.variables if variable.id == "bank")
    assert variable.set_choices.set == "bank"
    assert variable.set_choices.entries == (None, "x", "y", "z")
    assert np.allclose(np.bincount(sampled.variables["bank"], minlength=4) / 2000, [0.1, 0.2, 0.3, 0.4], atol=0.035)
    observed_perturbations = np.asarray(sampled.variables["bank"][:64])
    assert set(observed_perturbations) == {0, 1, 2, 3}
    methods = TrainingMethodRegistry()
    methods.register_declaration(
        supervised_gradient, callable_declaration(supervised_gradient),
        key="feedbax.supervised_gradient", source=DistributionSource("feedbax", "feedbax", "0.2.0"),
    )
    method = methods.resolve("feedbax.supervised_gradient")
    settings = StandardTrainingSettings.model_validate({
        "optimizer": {"type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.003}},
    })

    def inspect_update(state, ctx):
        updated, metrics = supervised_gradient(state, ctx)
        trials, keys = ctx.sample_trials()
        (union_output,) = ctx.rollout(state.model, trials, keys).values()
        (base_output,) = nominal.execution.rollout_batch(nominal.executable.graph, trials, keys)[0].values()
        return updated, {
            **metrics, "delta": union_output - base_output, "bank": trials.variables["bank"],
            "move": trials.epochs.starts[:, -1],
        }

    graph = compiled.executable.graph
    initial = initialize_method(method, settings, models=(graph,), seed=seed, replica_ids=("0",))
    result = TrainingLoop(
        replace(method, update=inspect_update), settings, execution=compiled.execution,
        objective=compiled.objective, batch_size=64, seed=seed, replica_ids=("0",),
    ).run_block(initial, completed=0, count=1)
    assert result.completed == 1 and not result.rejected
    recorded = np.asarray(result.metrics["bank"][0, 0])
    movements = np.asarray(result.metrics["move"][0, 0])
    deltas = np.asarray(result.metrics["delta"][0, 0])
    assert set(recorded) == {0, 1, 2, 3}
    assert len(set(movements)) > 1
    starts = set()
    deviations = ((0, 0), (1, 0), (0, 2), (-3, -3))
    for entry, movement, delta in zip(recorded, movements, deltas, strict=True):
        changed = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-6)
        expected = np.zeros_like(delta)
        if entry:
            onset = int(changed[0])
            starts.add(onset - movement)
            assert onset - movement in (15, 30, 45)
            expected[onset:onset + 5] = deviations[entry]
        np.testing.assert_allclose(
            delta, expected, rtol=1e-5, atol=1e-6,
        )
    assert starts == {15, 30, 45}



def test_set_free_twin_keeps_trial_values_and_matches_the_unmodified_train():
    authored = authored_documents()
    functions, _, _, _ = authored
    raw = document_project(authored)

    def training(data):
        plan = compile_project(Project.model_validate(data))
        assert not plan.diagnostics, plan.diagnostics
        run, = plan.runs
        assert run.admission_problem is None, run.problems
        request = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
        documents = request.trial_documents
        prepared = compile_trial_execution(
            documents.model, documents.task, ComponentRegistry(), functions,
            python_tasks=application_python_tasks(), objective=documents.objective,
            input_bindings=documents.input_bindings, initialization_key=model_initialization_key(4),
        )
        assert isinstance(prepared, PreparedTrialExecution), prepared
        return request, prepared

    plain_request, plain = training(raw)
    for bank, vector in (("choice-bank", "[1, 0]"), ("switch-bank", "[0, 2]")):
        raw["documents"][bank] = {
            "label": "Document",
            "schema": "feedbax.set_document.v2",
            "payload": {"entries": {"pulse": {"label": "Pulse", "differences": {
                "/interior/wires/effector-wire/attachments": {"value": {bank: {
                    "kind": "intervention", "operation": "add", "operands": {"value": {"kind": "value", "value": vector}},
                }}},
            }}}},
        }
    raw["steps"]["train"]["set_fields"] = {
        "choice": {"axis": {"set": "choice-bank"}, "sampling": {"kind": "listed"}},
        "switch": {"axis": {"set": "switch-bank"}, "sampling": {
            "kind": "cooccurring", "weights": {"pulse": {"on": 1, "off": 0}},
        }},
    }
    union_request, union = training(raw)
    key = jr.key(7)
    parameters = TaskParameters(variables={"catch": jnp.asarray(False)})

    def context(request, prepared):
        return TrainingContext(
            request.settings, jnp.uint32(0), 0, jr.key(1), jr.key(2),
            prepared.execution, prepared.objective, parameters, 8,
        )

    plain_ctx = context(plain_request, plain)
    union_ctx = context(union_request, union)
    baseline, baseline_keys = plain_ctx.sample_trials(key=key)
    assert plain_ctx.n_steps == union_ctx.n_steps == baseline.inputs["target_pos"].shape[1]
    assert plain.executable.graph.input_shapes["task-input"] == (2,)
    assert union.executable.graph.input_shapes["task-input"] == (2,)
    plain_twin, plain_keys = plain_ctx.sample_trials(key=key, set_fields=False)
    perturbed, perturbed_keys = union_ctx.sample_trials(key=key)
    twin, keys = union_ctx.sample_trials(key=key, set_fields=False)
    for other in (baseline_keys, plain_keys, perturbed_keys):
        np.testing.assert_array_equal(jr.key_data(keys), jr.key_data(other))
    switch_ids = perturbed.variables.keys() - baseline.variables.keys()
    assert len(switch_ids) == 2 and "choice" in switch_ids
    for name in switch_ids:
        np.testing.assert_array_equal(perturbed.variables[name], 1)
        np.testing.assert_array_equal(twin.variables[name], 0)
        assert twin.variables[name].dtype == perturbed.variables[name].dtype
    assert perturbed.variables["choice"].dtype.kind == "i"
    assert all(perturbed.variables[name].dtype.kind == "b" for name in switch_ids - {"choice"})
    np.testing.assert_array_equal(twin.variables["catch"], False)
    for trial in (plain_twin, perturbed, twin):
        for field in ("variables", "inits", "inputs", "present", "variable_defined"):
            for name, expected in (getattr(baseline, field) or {}).items():
                np.testing.assert_array_equal(getattr(trial, field)[name], expected)
        for actual, expected in zip(trial.epochs, baseline.epochs, strict=True):
            np.testing.assert_array_equal(actual, expected)

    (plain_output,) = plain_ctx.rollout(plain.executable.graph, baseline, keys).values()
    (twin_output,) = union_ctx.rollout(union.executable.graph, twin, keys).values()
    (perturbed_output,) = union_ctx.rollout(union.executable.graph, perturbed, keys).values()
    np.testing.assert_array_equal(twin_output, plain_output)
    assert np.any(np.asarray(perturbed_output) != plain_output)


def _derived_train_project(derived_fields):
    _, raw = _conditioned_project({"kind": "weighted", "none": 1})
    raw["steps"]["derived"] = {"kind": "train", "label": "Derived", "base": {"step": "train"}} | (
        {"set_fields": derived_fields} if derived_fields is not None else {}
    )
    return raw


def _requests(raw):
    plan = compile_project(Project.model_validate(raw))
    assert not plan.diagnostics, plan.diagnostics
    return {run.key.step: run.request_id for run in plan.runs}, plan


def test_a_step_based_on_another_uses_its_sets_in_trials_and_changes_them_by_name():
    inherited, plan = _requests(_derived_train_project(None))
    sets = {
        item.set_choices.set
        for item in decode_request(plan.requests[inherited["derived"]], plan.documents.__getitem__)
        .spec.trial_documents.task.variables if item.set_choices is not None
    }
    assert sets == {"reach-bank", "hold-bank"}
    assert inherited["derived"] == inherited["train"]

    restating = _derived_train_project(None)
    restating["steps"]["derived"]["set_fields"] = deepcopy(restating["steps"]["train"]["set_fields"])
    assert _requests(restating)[0]["derived"] == inherited["derived"]

    removed, _ = _requests(_derived_train_project({"hold": None}))
    reach_only = _derived_train_project(None)
    del reach_only["steps"]["train"]["set_fields"]["hold"]
    assert removed["derived"] == _requests(reach_only)[0]["train"] != inherited["train"]


def test_an_evaluate_based_on_another_compiles_its_sets_in_trials_restated_or_not():
    from tests.support.compile_projects import set_entries

    def requests(derived_fields, base_fields="keep"):
        raw = set_entries(2, 1).model_dump(mode="json", by_alias=True, exclude_unset=True)
        if base_fields != "keep":
            raw["steps"]["baseline"]["set_fields"] = base_fields
        raw["steps"]["derived"] = {"kind": "evaluate", "label": "Derived", "base": {"step": "baseline"}} | (
            {"set_fields": derived_fields} if derived_fields is not None else {}
        )
        return _requests(raw)[0]

    inherited = requests(None)
    assert inherited["derived"] == inherited["baseline"]
    restated = requests({"bank": {"axis": {"set": "bank"}, "sampling": {"kind": "weighted", "none": 0}}})
    assert restated["derived"] == inherited["derived"]
    assert requests({"bank": None})["derived"] == requests(None, {})["baseline"] != inherited["baseline"]


def _bank_use(none=0):
    return {"axis": {"set": "bank"}, "sampling": {"kind": "weighted", "none": none}}


def _bank_evaluate(seeds=1, *, fields="keep", **sweep):
    """The ``set_entries`` Evaluate ``baseline`` over ``seeds`` seeds, its step-wide Set use kept or replaced, and its
    sweep given ``sweep``'s members beside the seed axis."""
    from tests.support.compile_projects import set_entries

    raw = set_entries(2, seeds).model_dump(mode="json", by_alias=True, exclude_unset=True)
    baseline = raw["steps"]["baseline"]
    if fields != "keep":
        baseline["set_fields"] = fields
        if not fields:
            del baseline["set_fields"]
    for member, value in sweep.items():
        baseline["sweep"].setdefault(member, {}).update(value)
    return raw


def _bank_axis(patches):
    return {"banked": {"optional": True, "label": "Bank", "values": {"on": {"label": "With bank", "patches": patches}}}}


def _runs(raw, step):
    plan = compile_project(Project.model_validate(raw))
    assert not plan.diagnostics, plan.diagnostics
    return {run.key.row: run.request_id for run in plan.runs if run.key.step == step}, plan


def test_an_axis_value_puts_a_set_in_trials_on_its_runs_only():
    from feedbax.contracts.project_sweep import patched_set_fields

    patched = _bank_evaluate(fields={}, axes=_bank_axis({"set_fields.bank": {"value": _bank_use()}}))
    runs, plan = _runs(patched, "baseline")
    plain = set(_runs(_bank_evaluate(fields={}), "baseline")[0].values())
    stepwide = set(_runs(_bank_evaluate(), "baseline")[0].values())
    assert set(runs.values()) == plain | stepwide and len(runs) == 2 and plain != stepwide
    uses = {row.key.row: row.set_fields for row in plan.rows if row.key.step == "baseline"}
    assert sorted(len(fields) for fields in uses.values()) == [0, 1]
    assert dict(patched_set_fields(Project.model_validate(patched).steps["baseline"].sweep)) == {
        "bank": TrialSetField.model_validate(_bank_use()),
    }

    _, train = _conditioned_project({"kind": "weighted", "none": 1})
    stepwide = _requests(train)[0]["train"]
    hold = train["steps"]["train"]["set_fields"].pop("hold")
    plain = _requests(train)[0]["train"]
    train["steps"]["train"]["sweep"] = {"axes": _bank_axis({"set_fields.hold": {"value": hold}})}
    runs, _ = _runs(train, "train")
    assert set(runs.values()) == {plain, stepwide} and len(runs) == 2


def test_an_exception_replaces_or_removes_a_use_on_the_runs_it_chooses():
    replaced = _bank_use(none=1)
    exceptions = {
        "replace": {"where": {"rule": "seed=0"}, "patches": {"set_fields.bank": {"value": replaced}}},
        "remove": {"where": {"rule": "seed=1"}, "patches": {"set_fields.bank": {"op": "remove"}}},
    }
    runs, plan = _runs(_bank_evaluate(2, exceptions=exceptions), "baseline")
    by_seed = {row.coordinates["seed"].value: row.key.row for row in plan.rows if row.key.step == "baseline"}
    stepwide = _runs(_bank_evaluate(2, fields={"bank": replaced}), "baseline")[0]
    unused = _runs(_bank_evaluate(2, fields={}), "baseline")[0]
    assert runs[by_seed[0]] == stepwide[by_seed[0]]
    assert runs[by_seed[1]] == unused[by_seed[1]]
    assert len({*runs.values(), *_runs(_bank_evaluate(2), "baseline")[0].values()}) == 4


def test_a_listed_axis_sweeps_one_weight_of_a_use():
    path = "set_fields.bank.sampling.weights.pulse-0"
    axes = {"weight": {"path": path, "values": [2, 5]}}
    runs, plan = _runs(_bank_evaluate(axes=axes), "baseline")
    swept = {row.coordinates["weight"].value: runs[row.key.row] for row in plan.rows if row.key.step == "baseline"}
    for weight, request in swept.items():
        written = _bank_use() | {"sampling": {"kind": "weighted", "none": 0, "weights": {"pulse-0": weight}}}
        (alone,) = _runs(_bank_evaluate(fields={"bank": written}), "baseline")[0].values()
        assert request == alone
    assert len(set(swept.values())) == 2


@pytest.mark.parametrize(("path", "write", "detail"), [
    ("set_fields.bank", {"value": {"axis": "bank"}}, "The value is not a use of a Set in trials."),
    ("set_fields.bank", {"value": {"axis": {"set": "task"}, "sampling": {"kind": "listed"}}}, "Choose a Set document."),
    ("set_fields.other.sampling.none", {"value": 2}, "The run does not use this Set in trials."),
    ("set_fields.other", {"op": "remove"}, "The run does not use this Set in trials."),
    ("set_fields.bank.sampling.weights.pulse-0", {"op": "remove"}, "The use of this Set in trials has no such member."),
    ("set_fields.seed", {"value": _bank_use()}, "The step has an axis of this name."),
])
def test_a_refused_set_patch_is_one_problem_on_the_value_that_wrote_it(path, write, detail):
    raw = _bank_evaluate(axes=_bank_axis({path: write}))
    raw["steps"]["derived"] = {"kind": "evaluate", "label": "Derived", "base": {"step": "baseline"}}
    plan = compile_project(Project.model_validate(raw))
    problems = [problem for problem in plan.diagnostics if problem.detail == detail]
    assert [(problem.step, problem.path, problem.authored_file, problem.authored_path) for problem in problems] == [
        ("baseline", path, "steps/baseline.json", f"/sweep/axes/banked/values/on/patches/{path}/value"),
    ], plan.diagnostics


def test_a_based_step_inherits_an_axis_that_puts_a_set_in_trials():
    from feedbax.contracts.project import step_set_fields

    raw = _bank_evaluate(fields={}, axes=_bank_axis({"set_fields.bank": {"value": _bank_use()}}))
    raw["steps"]["derived"] = {"kind": "evaluate", "label": "Derived", "base": {"step": "baseline", "optional": True}}
    plan = compile_project(Project.model_validate(raw))
    assert not plan.diagnostics, plan.diagnostics
    requests = {step: {run.request_id for run in plan.runs if run.key.step == step} for step in ("baseline", "derived")}
    assert requests["derived"] == requests["baseline"] and len(requests["derived"]) == 2
    assert step_set_fields(Project.model_validate(raw).steps, "derived") == {}


def test_an_analyze_axis_value_cannot_put_a_set_in_trials():
    from tests.support.compile_projects import branching

    raw = branching().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["bank"] = {"label": "Bank", "schema": SET_DOCUMENT_SCHEMA_ID, "payload": {"entries": {}}}
    raw["steps"]["velocity"]["sweep"] = {"axes": _bank_axis({"set_fields.bank": {"value": _bank_use()}})}
    plan = compile_project(Project.model_validate(raw))
    assert [(problem.step, problem.authored_path) for problem in plan.diagnostics
            if problem.detail == "An Analyze step cannot use a Set in trials."] == [
        ("velocity", "/sweep/axes/banked/values/on/patches/set_fields.bank/value"),
    ], plan.diagnostics


def test_an_exception_names_the_set_it_puts_in_or_takes_out_of_trials_by_label(tmp_path):
    from feedbax.web.services.project_folder import ProjectFolderService
    from feedbax.web.services.project_plan import plan_map
    from tests.test_canonical_evaluate_admission import _save_project

    raw = _bank_evaluate(2, exceptions={
        "remove": {"where": {"rule": "seed=1"}, "patches": {"set_fields.bank": {"op": "remove"}}},
        "weight": {"where": {"rule": "seed=0"}, "patches": {"set_fields.bank.sampling.none": {"value": 2}}},
    })
    raw["documents"]["other"] = raw["documents"]["bank"] | {"label": "Other bank"}
    raw["steps"]["baseline"]["sweep"]["exceptions"]["add"] = {
        "where": {"rule": "seed=0"}, "patches": {"set_fields.other": {"value": _bank_use() | {"axis": {"set": "other"}}}},
    }
    folders = ProjectFolderService(tmp_path)
    _save_project(folders, "sets", Project.model_validate(raw))
    (step,) = (step for step in plan_map(folders.read_plan("sets", revision=None)).steps if step.step_id == "baseline")
    assert {exception.id: exception.field_labels for exception in step.exceptions} == {
        "remove": {"set_fields.bank": "Bank"},
        "weight": {"set_fields.bank.sampling.none": "Bank"},
        "add": {"set_fields.other": "Other bank"},
    }
