"""An Evaluate runs any Model its subject's values fit, whatever else differs from the subject's Model."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest

from feedbax._recent import forget_every_recent
from feedbax.compiler.model_attachment import _graph_edits
from feedbax.contracts.graph import GraphSpec
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project import Project
from feedbax.jobs import JobService
from feedbax.planner.project_plan import RunKey
from feedbax.training.evaluation_variant import resolve_evaluation_variant
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.builtin_operations import VELOCITY
from tests.support.evaluate_observations import _output
from tests.support.evaluate_documents import TASK, _data, _evaluated, _model, _model_problems, _own, _plan, _reads, with_mass
from tests.support.host import run_rows
from tests.support.saved_project import save_project


def _port(component, port):
    return {"owner": "component", "component": component, "port": port}


def _leaf(type_, **fields):
    return {"kind": "leaf", "label": type_, "type": type_, "fields": fields}


def _wire(source, target):
    return {"source": source, "target": target}


def _gate(factor, **fields):
    """A composite that multiplies what goes through it by ``factor``."""
    return {
        "kind": "composite", "label": "Gate",
        "ports": {
            "inputs": {"in": {"label": "In", "type": {"shape": [2]}}},
            "outputs": {"out": {"label": "Out", "type": {"shape": [2]}}},
        },
        "interior": {
            "components": {"scale": _leaf("feedbax.Scale", scale=factor, **fields)},
            "wires": {
                "in": _wire({"owner": "inputs", "port": "in"}, _port("scale", "input")),
                "out": _wire(_port("scale", "output"), {"owner": "outputs", "port": "out"}),
            },
        },
    }


def _gated(content, factor, **fields):
    """``content`` with the force on the plant through a composite."""
    interior = content["interior"]
    interior["components"]["gate"] = _gate(factor, **fields)
    interior["wires"]["drive"]["target"] = _port("gate", "in")
    interior["wires"]["gated"] = _wire(_port("gate", "out"), _port("plant", "force"))
    return content


def _pushed(content):
    """``content`` with the plant driven by a public input in place of the readout."""
    content["ports"]["inputs"]["push"] = {"label": "Push", "type": {"shape": [2]}}
    content["interior"]["wires"]["drive"] = _wire({"owner": "inputs", "port": "push"}, _port("plant", "force"))
    return content


def _named(data, content, name="named"):
    data["documents"][name] = {"label": "Named", "schema": data["documents"]["model"]["schema"], "payload": content}
    return name


def _with_push_signal(data):
    task = deepcopy(data["documents"][TASK])
    task["payload"]["signals"]["push"] = {
        "label": "Push", "type": {"base": "real", "shape": [2], "dimensions": {"mass": 1, "length": 1, "time": -2}},
        "cells": {"move": {"first_epoch": "move", "last_epoch": "move", "value": "[1, 0]"}},
    }
    data["documents"]["push-task"] = task
    _reads(data, "check", "task", "push-task")


def _node(type_="feedbax.Input", params=None, inputs=("input",), outputs=("output",)):
    return {"type": type_, "params": params or {}, "input_ports": list(inputs), "output_ports": list(outputs)}


def _graph(**members):
    return {
        "step_seconds": 0.01, "nodes": {"a": _node(), "b": _node()}, "input_ports": ["in"], "output_ports": ["out"],
        "wires": [{"id": "ab", "source_node": "a", "source_port": "output", "target_node": "b", "target_port": "input"}],
        "input_bindings": {"in": ["a", "input"]}, "output_bindings": {"out": ["b", "output"]},
    } | members


def _change(**members):
    def change(graph):
        for name, value in members.items():
            graph[name] = value(graph.get(name)) if callable(value) else value
    return change


def _held(graph, child):
    graph["nodes"]["c"] = _node("feedbax.Subgraph", inputs=child.get("input_ports", ()), outputs=child.get("output_ports", ()))
    graph["subgraphs"] = (graph.get("subgraphs") or {}) | {"c": child}


def _physical(graph):
    graph["nodes"]["c"] = _node("feedbax.AcausalSystem", inputs=(), outputs=())
    graph["subgraphs"] = (graph.get("subgraphs") or {}) | {"c": {
        "schema_id": "feedbax.spec.acausal_graph", "solver": {"solver_type": "euler", "dt": 0.01}, "physical_domain": "translational",
        "nodes": {"mass": {"type": "feedbax.Mass", "params": {"mass": 1.0}}},
    }}


_CHANGES = {
    "composite": lambda graph: _held(graph, _graph(step_seconds=None)),
    "composite changed inside": lambda graph: _held(graph, _graph(step_seconds=None, subgraphs={"d": _graph(step_seconds=None)})),
    "public input added": _change(
        input_ports=["in", "more"], input_bindings=lambda held: held | {"more": ["b", "input"]}, wires=[],
    ),
    "public input removed": _change(input_ports=[], input_bindings={}),
    "public input rebound": _change(input_bindings={"in": ["b", "input"]}, wires=[]),
    "clock": _change(step_seconds=0.02),
    "no clock": _change(step_seconds=None),
    "output ports": _change(output_ports=["out", "raw"], output_bindings=lambda held: held | {"raw": ["a", "output"]}),
    "output rebound": _change(output_bindings={"out": ["a", "output"]}),
    "parameters": lambda graph: graph["nodes"].update(b=_node(params={"size": 2})),
    "component type": lambda graph: graph["nodes"].update(b=_node("feedbax.Scale")),
    "component removed": lambda graph: (graph["nodes"].pop("b"), graph.update(wires=[], output_bindings={"out": ["a", "output"]})),
    "derived dimensions": _change(derived_dimensions=[{"node": "b", "param": "size", "port": "input"}]),
    "user ports": _change(user_ports={"b": {"inputs": ["x"], "outputs": []}}),
}


def _keyed(graph):
    """A graph's content. The order its wires are listed in says nothing."""
    return graph.model_dump(mode="json", exclude={"wires", "subgraphs"}) | {
        "wires": {wire.authored_id(): wire.model_dump(mode="json") for wire in graph.wires},
        "subgraphs": None if graph.subgraphs is None else {
            name: _keyed(child) if isinstance(child, GraphSpec) else child.model_dump(mode="json")
            for name, child in graph.subgraphs.items()
        },
    }


def test_the_changes_between_two_graphs_turn_one_into_the_other(monkeypatch):
    """Caught: a field of a graph that an Evaluate's changes do not state, or that the worker does not apply.

    Each pair differs by up to two of the changes, both ways round; a component's type needs no declaration here."""
    from feedbax.training import evaluation_variant

    monkeypatch.setattr(evaluation_variant, "model_owner_problem", lambda *args: None)
    components = application_registries().components
    graphs = {}
    for count in range(3):
        for names in combinations(_CHANGES, count):
            content = deepcopy(_graph())
            try:
                for name in names:
                    _CHANGES[name](content)
            except KeyError:
                continue
            graphs[names] = GraphSpec.model_validate(content)
    content = deepcopy(_graph())
    _physical(content)
    graphs["physical"] = GraphSpec.model_validate(content)
    missing = GraphSpec.model_fields.keys() - {
        name for graph in graphs.values() for name in GraphSpec.model_fields
        if getattr(graph, name) != getattr(graphs[()], name)
    }
    assert missing == {"schema_id", "schema_version", "parameter_constraints", "metadata"}
    for before in (graphs[()], graphs["physical"], graphs[("composite",)], graphs[("composite changed inside",)]):
        for names, after in graphs.items():
            for source, target in ((before, after), (after, before)):
                edits = tuple(sorted(_graph_edits(source, target), key=lambda edit: edit.path))
                applied = resolve_evaluation_variant(source, None, edits, components=components).graph
                assert _keyed(applied) == _keyed(target), names
                assert bool(edits) == (_keyed(source) != _keyed(target)), names


def _run(inline_host, tmp_path, data):
    """The plan and the kept dataset of the project's Evaluate, after its Train."""
    plan, (result,) = _run_all(inline_host, tmp_path, data, ("check",))
    return plan, result


def _run_all(inline_host, tmp_path, data, steps):
    registry = application_registries()
    folders = ProjectFolderService(tmp_path / "projects", registry)
    save_project(folders.root / "any-model", Project.model_validate(data))
    plan = folders.read_plan("any-model", revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    jobs = JobService(inline_host, registry)
    run_rows(jobs, folders, plan, [RunKey("default", "fee", "default")])
    results = []
    for step in steps:
        (row,) = run_rows(jobs, folders, plan, [RunKey("default", step, "default")])
        results.append(jobs.read_evaluation_result(store=plan.store_path, job_id=row["id"]))
    return plan, results


@pytest.mark.parametrize("case", ["added", "removed", "clock", "input"])
def test_an_evaluate_runs_a_model_that_differs_from_its_subjects_by(case, inline_host, tmp_path):
    """Caught: a Model refused, or run with its subject's graph, clock or inputs, though the trained values fit it."""
    data = _data()
    content = _model(data)
    if case == "added":
        _gated(content, 0.0)
    elif case == "removed":
        _gated(data["documents"]["model"]["payload"], 0.0, fixed=True)
    elif case == "clock":
        data["documents"][TASK]["payload"]["epochs"]["move"]["end"]["length"] = "0.8 s"
        content["step_seconds"] = "0.02 s"
    else:
        _pushed(content)
        _with_push_signal(data)
    _reads(data, "check", "model", _named(data, content))
    data["steps"]["check"]["keep_outputs"] = {VELOCITY: True}
    plan, result = _run(inline_host, tmp_path, data)
    assert _evaluated(plan.plan) == {"default": _own(content)}
    with result.open([VELOCITY]) as states, result.open() as dataset:
        velocity = np.asarray(states.data(VELOCITY))
        steps = set(np.asarray(dataset.data("epoch_end")).ravel().tolist())
    match case:
        case "added":
            assert not velocity.any()
        case "removed":
            assert velocity.any()
        case "clock":
            assert steps == {40}
        case "input":
            # 1 N on 1 kg for 80 steps of 0.01 s.
            np.testing.assert_allclose(velocity[..., -1, 0], 0.8, rtol=1e-3)
            assert not velocity[..., 1].any()


def test_trained_values_inside_a_composite_the_named_model_lacks_are_the_evaluations_problem():
    """Caught: a removed composite taking its trained values with it."""
    data = _data()
    content = _model(data)
    interior = data["documents"]["model"]["payload"]["interior"]
    interior["components"]["gate"] = _gate(1.0)
    interior["components"]["gate"]["interior"]["components"]["scale"] = _leaf("feedbax.Linear", output_size=2)
    interior["wires"]["drive"]["target"] = _port("gate", "in")
    interior["wires"]["gated"] = _wire(_port("gate", "out"), _port("plant", "force"))
    _reads(data, "check", "model", _named(data, content))
    plan = _plan(data)
    assert [run.key.step for run in plan.runs] == ["fee"]
    assert _model_problems(plan) == {("check", "default"): "No place for Gate · feedbax.Linear."}


def _scores(data, port):
    """The Evaluate scores only the last value of a signal port of its Model."""
    address = ModelAddress.model_validate(port).to_authored_text()
    data["documents"]["own"] = {
        "label": "Own", "schema": "feedbax.spec.objective_document.v2",
        "payload": {"id": "own", "terms": {"read": {
            "measure": f"sqnorm({address})", "reduction": "last",
            "measure_type": {"base": "real", "dimensions": {"mass": 2, "length": 2, "time": -4}},
        }}},
    }
    data["steps"]["check"]["inputs"]["objective"] = {"kind": "objective", "source": {"document": "own"}}


def _end(owner, port, *composites):
    return {"composites": list(composites), "element": {"kind": "port", "end": {"owner": owner, "port": port}}}


@pytest.mark.parametrize("case", ["only the named Model has", "both have", "of a composite"])
def test_a_port_is_read_as_the_named_model_declares_it(case, inline_host, tmp_path):
    """Caught: a port evaluated with its subject's declaration, or with none, where the named Model declares it."""
    data = _data()
    content = _model(data)
    newton = {"shape": [2], "unit": "N"}
    port = _end("outputs", "command")
    if case == "only the named Model has":
        content["ports"]["outputs"]["drive"] = {"label": "Drive", "type": newton}
        content["interior"]["wires"]["driven"] = _wire(_port("readout", "output"), {"owner": "outputs", "port": "drive"})
        port = _end("outputs", "drive")
    elif case == "both have":
        content["ports"]["outputs"]["command"]["type"] = newton
    else:
        content = _model(data)
        _gated(data["documents"]["model"]["payload"], 1.0, fixed=True)
        content = _gated(content, 1.0, fixed=True)
        content["interior"]["components"]["gate"]["ports"]["outputs"]["out"]["type"] = newton
        port = {"composites": [], "element": {"kind": "port", "end": _port("gate", "out") | {"direction": "output"}}}
    _reads(data, "check", "model", _named(data, content))
    _scores(data, port)
    declared = _output("drive" if case == "only the named Model has" else "command")
    data["steps"]["check"]["keep_outputs"] = {declared: True}
    plan, result = _run(inline_host, tmp_path, data)
    (run,) = (run for run in plan.plan.runs if run.key.step == "check")
    unit = None if case == "of a composite" else "N"
    assert run.dataset_port.variables[declared].units == unit
    with result.open([declared]) as outputs, result.open() as dataset:
        assert outputs.descriptor.field(declared).units == unit
        last = np.asarray(outputs.data(declared))[..., -1, :]
        score = np.asarray(dataset.data("objective/terms/read"))
    # The term states the measure in N², so it is refused where the port is read without its unit.
    np.testing.assert_allclose(score, (last ** 2).sum(-1).mean(-1), rtol=1e-5)
    assert score.all()


def test_an_evaluations_objective_reads_a_component_only_the_named_model_has(inline_host, tmp_path):
    """Caught: an Objective compiled against the subject's Model, which has no such signal."""
    data = _data()
    content = _model(data)
    interior = content["interior"]
    interior["components"]["half"] = _leaf("feedbax.Scale", scale=0.5, fixed=True)
    interior["wires"]["drive"]["target"] = _port("half", "input")
    interior["wires"]["halved"] = _wire(_port("half", "output"), _port("plant", "force"))
    _reads(data, "check", "model", _named(data, content))
    _scores(data, {"composites": [], "element": {"kind": "port", "end": _port("half", "output") | {"direction": "output"}}})
    data["documents"]["own"]["payload"]["terms"]["read"].pop("measure_type")
    data["steps"]["check"]["keep_outputs"] = {_output("command"): True}
    _, result = _run(inline_host, tmp_path, data)
    with result.open([_output("command")]) as outputs, result.open() as dataset:
        last = np.asarray(outputs.data(_output("command")))[..., -1, :]
        score = np.asarray(dataset.data("objective/terms/read"))
    np.testing.assert_allclose(score, ((0.5 * last) ** 2).sum(-1).mean(-1), rtol=1e-5)
    assert score.all()


def _problems(data):
    """Each Problem of the Evaluate: its row, the document and place it is on, and its text."""
    plan = _plan(data)
    part = plan.parts["default", "check"]
    return [
        *((problem.row, problem.document, problem.authored_path or problem.path, problem.detail)
          for problem in plan.diagnostics if problem.step == "check"),
        *((row.key.row, None, problem.path, problem.refusal.text()) for row in part.rows for problem in row.problems),
    ]


def _unknown_component(content):
    content["interior"]["components"]["extra"] = _leaf("feedbax.Nope") | {"label": "Extra"}


def _loop(content):
    interior = content["interior"]
    interior["components"]["sum"] = _leaf("feedbax.Sum") | {"label": "Mixer"}
    interior["wires"]["drive"]["target"] = _port("sum", "in_0")
    interior["wires"]["again"] = _wire(_port("sum", "output"), _port("sum", "in_1"))
    interior["wires"]["mixed"] = _wire(_port("sum", "output"), _port("plant", "force"))


def _misfit_wire(content):
    content["interior"]["wires"]["drive"]["source"] = _port("cell", "output")


def _no_command(content):
    content["ports"]["outputs"] = {}
    content["interior"]["wires"].pop("command")


@pytest.mark.parametrize(("change", "path", "detail"), [
    (_pushed, "/trial_documents/task", "Model input 'Push' needs a Task signal."),
    (_unknown_component, "/trial_documents/model", "Extra: unknown leaf type 'feedbax.Nope'"),
    (_loop, "/trial_documents/model", "Mixer · Output → Mixer · Operand 2: Add a Delay to a wire in this same-step loop."),
    (_misfit_wire, "/trial_documents/model", "Recurrent controller · Output → Point mass · Force: Signal type does not fit: "
                                             "expected shape (2,), received (4,)"),
    (_no_command, "/inputs/objective/terms/read/measure/args/0", "'outputs.command' is not in scope here."),
])
def test_what_a_named_model_cannot_do_is_a_problem_where_it_is_fixed(change, path, detail):
    """Caught: a Problem on the subject, which nothing is wrong with, or one that names no component."""
    data = _data()
    content = _model(data)
    change(content)
    _reads(data, "check", "model", _named(data, content))
    if change is _no_command:
        _scores(data, _end("outputs", "command"))
    assert _problems(data) == [("default", None, path, detail)]


def test_outputs_and_inherited_bindings_are_those_of_the_named_model():
    """Caught: an output of the subject's Model listed, or the subject's binding of an input that is gone refused."""
    data = _data()
    content = _model(data)
    _no_command(content)
    _pushed(data["documents"]["model"]["payload"])
    _with_push_signal(data)
    data["documents"][TASK] = data["documents"].pop("push-task")
    data["documents"][TASK]["payload"]["signals"]["other"] = data["documents"][TASK]["payload"]["signals"].pop("push")
    data["steps"]["fee"]["base"]["inline"]["trial_documents"]["input_bindings"] = {"push": "other"}
    _reads(data, "check", "task", TASK)
    _reads(data, "check", "model", _named(data, content))
    (run,) = (run for run in _plan(data).runs if run.key.step == "check")
    assert not run.problems, run.problems
    assert _output("command") not in run.dataset_port.variables


@pytest.mark.parametrize("scored", [False, True])
def test_evaluates_of_one_subject_that_name_different_models_share_nothing_one_declares_otherwise(scored):
    """Caught: a plan's shared work joining two Evaluates over one subject that name different Models, so that one has
    the outputs, units, labels or Problems of the other."""
    newton = {"shape": [2], "unit": "N"}

    def unit(content):
        content["ports"]["outputs"]["command"]["type"] = newton

    def added(content):
        content["ports"]["outputs"]["drive"] = {"label": "Drive", "type": newton}
        content["interior"]["wires"]["driven"] = _wire(_port("readout", "output"), {"owner": "outputs", "port": "drive"})

    def renamed(content):
        content["ports"]["outputs"]["command"]["label"] = "Pull"

    changes = {
        "same": lambda content: None, "unit": unit, "added": added, "renamed": renamed, "gone": _no_command,
        "inside": lambda content: _gated(content, 1.0, fixed=True), "number": lambda content: with_mass(content, 2.0),
    }

    def planned(names):
        forget_every_recent()
        data = _data()
        if scored:
            _scores(data, _end("outputs", "command"))
        check = data["steps"].pop("check")
        for name in names:
            content = _model(data)
            changes[name](content)
            data["steps"][name] = deepcopy(check)
            _reads(data, name, "model", _named(data, content, f"{name}-model"))
        plan = _plan(data)
        runs = {run.key.step: run for run in plan.runs}
        return {name: (
            [problem.detail for problem in plan.diagnostics if problem.step == name],
            (run := runs.get(name)) and (run.request_id, run.dataset_port, run.kept_size, run.output_labels, run.problems),
        ) for name in names}

    together = planned(changes)
    for name in changes:
        assert planned([name])[name] == together[name], name
    planned_ports = {name for name, (problems, run) in together.items() if not problems and run is not None and run[1]}
    assert planned_ports == ({"unit"} if scored else set(changes) - {"unit"}), together


def _scaled_by_the_task(content):
    content["interior"]["wires"]["drive"]["attachments"] = {"push": {
        "kind": "intervention", "operation": "Scale", "operands": {"factor": {"kind": "task", "variable": "strength"}},
    }}


def test_interventions_are_those_of_the_named_model(inline_host, tmp_path):
    """Caught: a variable only the subject's intervention reads demanded of the Evaluate's Task, or one the named
    Model's intervention reads and the Task lacks reported on the Model."""
    data = _data()
    content = _model(data)
    data["documents"]["own-task"] = deepcopy(data["documents"][TASK])
    data["documents"][TASK]["payload"]["variables"]["strength"] = {
        "label": "Strength", "type": {"base": "real", "shape": []}, "value": "0.5",
    }
    _scaled_by_the_task(data["documents"]["model"]["payload"])
    _reads(data, "check", "model", _named(data, content))
    _reads(data, "check", "task", "own-task")
    data["steps"]["check"]["keep_outputs"] = {VELOCITY: True}
    _, result = _run(inline_host, tmp_path, data)
    with result.open([VELOCITY]) as states:
        assert np.asarray(states.data(VELOCITY)).any()

    data = _data()
    content = _model(data)
    _scaled_by_the_task(content)
    _reads(data, "check", "model", _named(data, content))
    ((_, _, path, detail),) = _problems(data)
    assert (path, detail) == (
        "payload.trial_documents.task", "An intervention reads Task variable 'strength', which the Task does not have.",
    )


def _learned_gain(data):
    data["documents"]["model"]["payload"]["interior"]["components"]["readout"] = {
        "kind": "leaf", "label": "Motor command", "type": "feedbax.MatrixGain",
        "fields": {"gain": {"kind": "parameter", "outputs": 2}},
    }


_STATED = [[1.0] * 4] * 2


@pytest.mark.parametrize("stated", ["sweep", "Set"])
def test_an_evaluations_own_change_to_a_learned_value_is_a_problem_on_it(stated):
    """Caught: a value the Evaluate states and no run would use, as the trained one takes its place."""
    data = _data()
    _learned_gain(data)
    detail = "Motor command · Gain is learned, and its value comes from the trained Model."
    if stated == "sweep":
        axis = {"path": "{component.readout.fields.gain}", "values": [{"kind": "parameter", "outputs": 2}, _STATED]}
        places = [("model", "/sweep/axes/gain/values/0"), ("model", "/sweep/axes/gain/values/1")]
    else:
        data["documents"]["gains"] = {
            "label": "Gains", "schema": "feedbax.set_document.v2",
            "payload": {"entries": {"unit": {"label": "Unit", "differences": {
                "/interior/components/readout/fields/gain": {"value": _STATED},
            }}}},
        }
        axis = {"set": "gains"}
        places = [("gains", "/payload/entries/unit/differences/~1interior~1components~1readout~1fields~1gain/value")]
    data["steps"]["check"]["sweep"] = {"axes": {"gain": axis}}
    assert [(document, path, text) for _, document, path, text in _problems(data)] == [(*place, detail) for place in places]


@pytest.mark.parametrize(("component", "fields", "detail"), [
    ("readout", {"gain": _STATED}, "Motor command · Gain is learned, and its value comes from the trained Model."),
    ("cell", {"hidden_size": 6}, "The values of Recurrent controller have other shapes here."),
])
def test_a_problem_of_a_component_given_its_fields_whole_is_on_the_field(component, fields, detail):
    """Caught: the Problem on the Model, or on no field, where the edit is of a component that states no field."""
    data = _data()
    _learned_gain(data)
    _reads(data, "check", "model", "model")
    data["steps"]["check"]["sweep"] = {"axes": {"seed": {"values": {"own": {"value": 731, "patches": {
        "params.seed": {"value": 731},
        f"documents.model.payload.interior.components.{component}.fields": {"value": fields},
    }}}}}}
    (problem,) = _plan(data).diagnostics
    assert problem.detail == detail
    assert problem.model_address.stored_path() == ("interior", "components", component, "fields", *fields)


def test_a_learned_value_stated_only_in_the_named_model_gives_way_to_the_trained_one(
    started_gain_bundle, inline_host, tmp_path,
):
    """Caught: the named document refused over where its gain starts, or run with that start."""
    data = _data()
    data["documents"]["model"]["payload"]["interior"]["components"]["readout"] = {
        "kind": "leaf", "label": "Motor command", "type": "started_gain.StartedGain", "fields": {"gain": _STATED},
    }
    content = _model(data)
    content["interior"]["components"]["readout"]["fields"]["gain"] = [[0.0] * 4] * 2
    _reads(data, "check", "model", _named(data, content))
    data["steps"]["own"] = deepcopy(data["steps"]["check"])
    _reads(data, "own", "model", "model")
    for step in ("check", "own"):
        data["steps"][step]["keep_outputs"] = {VELOCITY: True}
    plan, results = _run_all(inline_host, tmp_path, data, ("check", "own"))
    assert len({run.request_id for run in plan.plan.runs if run.key.step != "fee"}) == 2
    velocities = []
    for result in results:
        with result.open([VELOCITY]) as states:
            velocities.append(np.asarray(states.data(VELOCITY)))
    assert velocities[0].any()
    np.testing.assert_array_equal(*velocities)


def test_an_attachment_on_a_learned_gains_output_runs_and_scales(inline_host, tmp_path):
    data = _data()
    data["documents"]["model"]["payload"]["interior"]["components"]["readout"]["fields"]["initialization"] = "random"
    content = _model(data)
    content["interior"]["wires"]["drive"]["attachments"] = {"push": {
        "kind": "intervention", "operation": "Scale", "operands": {"factor": {"kind": "value", "value": 0.0}},
    }}
    _reads(data, "check", "model", _named(data, content))
    data["steps"]["check"]["keep_outputs"] = {VELOCITY: True, _output("command"): True}
    _, result = _run(inline_host, tmp_path, data)
    with result.open([VELOCITY, _output("command")]) as states:
        assert np.asarray(states.data(_output("command"))).any()
        assert not np.asarray(states.data(VELOCITY)).any()
