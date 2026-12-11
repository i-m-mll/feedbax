"""Builders shared by the tests of document task parity."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from feedbax.compiler import GraphDocument, compile_graph
from feedbax.compiler.model_document import ResolvedModelInterface, lower_model_document
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.expression_text import ParsedField, parse
from feedbax.contracts.expression_values import (
    LENGTH,
    TIME,
    Level,
    ScopedValue,
    Site,
    ValueBase,
    ValueType,
)
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.task_document import Length, Rest
from feedbax.expression_builtins import register_builtins
from feedbax.tasks.document import (
    Cell,
    DocumentTask,
    Epoch,
    Link,
    Signal,
    TaskDocument,
    ValidationTrial,
    Variable,
    compile_task,
)
from tests.support.model_document_plan import nested_model
from tests.support.application_registry import application_registries

PERIOD = 0.01


STEPS = 80


POINT = ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH)


REAL = ValueType(base=ValueBase.REAL)


BOOLEAN = ValueType(base=ValueBase.BOOLEAN)


PORTLESS = ResolvedModelInterface(PERIOD, (), (), (), ())


def reset_position(interface):
    return next(
        field.address for field in interface.reset.fields
        if field.address.element.path == ("state", "effector/position")
    )


def model_payload(*, curl=False, writable_gru=False, rename=False):
    payload = nested_model()
    payload["step_seconds"] = PERIOD
    inputs = payload["ports"]["inputs"]
    inputs[0]["type"]["unit"] = "m"
    payload["ports"]["outputs"] = [
        {"id": "command", "name": "command", "type": {"shape": [2]}},
    ]
    payload["interior"]["wires"]["effector-wire"] = {
        "source": {"owner": "component", "component": "wrapper", "port": "force"},
        "target": {"owner": "outputs", "port": "command"},
    }
    if curl:
        payload["interior"]["components"]["curl"] = {
            "kind": "leaf", "name": "Curl", "type": "feedbax.CurlField",
        }
        payload["interior"]["wires"]["plant-wire"]["target"] = {"owner": "component", "component": "curl", "port": "force"}
        payload["interior"]["wires"]["curl-drive"] = {
            "source": {"owner": "component", "component": "curl", "port": "force"},
            "target": {"owner": "component", "component": "plant", "port": "force"},
        }
        payload["interior"]["wires"]["curl-feedback"] = {
            "source": {"owner": "component", "component": "plant", "port": "effector"},
            "target": {"owner": "component", "component": "curl", "port": "effector"},
        }
    if writable_gru:
        wrapper = payload["interior"]["components"]["wrapper"]
        cell_owner = wrapper["interior"]["components"]["controller"]
        controller = cell_owner["interior"]
        del controller["wires"]["carry"]
        controller["components"]["cell"]["fields"]["stateful"] = True
        hidden_port = {"id": "hidden", "name": "hidden", "type": {}}
        payload["ports"]["outputs"].append(hidden_port)
        for owner, name, output in (
            (payload, "wrapper", "hidden"),
            (wrapper, "controller", "hidden"),
            (cell_owner, "cell", "output"),
        ):
            if owner is not payload:
                owner["ports"]["outputs"].append(hidden_port)
            owner["interior"]["wires"]["hidden-output"] = {
                "source": {"owner": "component", "component": name, "port": output},
                "target": {"owner": "outputs", "port": "hidden"},
            }
        controller["wires"]["decode"]["attachments"] = [{
            "kind": "delay", "id": "read-delay", "delay": {"value": 2, "unit": "st"},
            "initial_source": {"kind": "wire", "source": {"owner": "component", "component": "cell", "port": "output"}},
        }]
    if rename:
        payload["interior"]["components"]["plant"]["name"] = "Renamed plant"
        payload["interior"]["components"]["wrapper"]["name"] = "Renamed wrapper"
    return payload


def pair_model(**options):
    model = ModelDocument.model_validate(model_payload(**options))
    registry = application_registries().components
    lowered = lower_model_document(model, registry)
    source = lowered.graph.input_bindings["reach_target"]
    prototypes = {source: jax.ShapeDtypeStruct((2,), jnp.float32)}
    interface = lowered.interface(model, registry, input_prototypes=prototypes)
    graph = compile_graph(
        GraphDocument(graph=lowered.graph),
        registry,
        input_prototypes=prototypes,
        initialization_key=jr.key(4),
    ).graph
    return interface, graph


@pytest.fixture
def functions():
    registry = FunctionRegistry()
    register_builtins(registry)
    registry.seal()
    return registry


def name(identifier, value_type, level=Level.STEP):
    return ScopedValue(id=identifier, name=identifier, type=value_type, level=level)


def expression(text, scope=()):
    result = parse(text, Site(expected=REAL, finest=Level.STEP, names=tuple(scope)))
    assert isinstance(result, ParsedField), result
    return result.value


def example(kind, functions, *, zero=False, interface=PORTLESS, reference_validation=False):
    delayed = kind == "delayed"
    initial = kind == "stabilization"
    names = (
        name("start", POINT, Level.TRIAL),
        name("target", POINT, Level.TRIAL),
        name("catch", BOOLEAN, Level.TRIAL),
    )

    def variable(index, text):
        item = names[index]
        return Variable(id=item.id, name=item.name, type=item.type, value=expression(text, names))

    sampled = "[U(-0.4, 0.5), U(-0.3, 0.45)]"
    variables = [variable(0, sampled), variable(1, "start" if initial else sampled)]
    if delayed:
        variables.append(variable(2, "B(0.5)"))
        first = expression("0 st" if zero else "U(5 st, 14 st)")
        epochs = (
            Epoch(id="hold", name="hold", end=Length(length=first, max_steps=14)),
            Epoch(id="cue", name="cue", end=Length(length=expression("U(10 st, 19 st)"), max_steps=19)),
            Epoch(id="move", name="move", end=Rest()),
        )
    else:
        epochs = (Epoch(id="move", name="move", end=Length(length=expression(f"{STEPS} st"))),)

    def cell(start, end, text):
        return Cell(id=f"{start}-{end}", first_epoch=start, last_epoch=end, value=expression(text, names))

    def signal(identifier, value_type, *cells):
        return Signal(id=identifier, name=identifier, type=value_type, cells=cells)

    first = epochs[0].id
    target_cells = (
        (cell("hold", "cue", "start"), cell("move", "move", "where(catch, start, target)"))
        if delayed
        else (cell(first, "move", "target"),)
    )
    signals = [
        signal("target_pos", POINT, cell("cue" if delayed else first, "move", "target")),
        signal(
            "target_vel",
            ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH.combine(TIME, -1)),
            cell("cue" if delayed else first, "move", "[0, 0]"),
        ),
        signal("goal", POINT, *target_cells),
    ]
    if delayed:
        signals.extend(
            (
                signal(
                    "fixation",
                    REAL,
                    cell("hold", "cue", "1"),
                    cell("move", "move", "where(catch, 1, 0)"),
                ),
                signal("target_on", REAL, cell("cue", "move", "1")),
            )
        )
    doc = TaskDocument(
        id=kind,
        variables=tuple(variables),
        epochs=epochs,
        signals=tuple(signals),
        links=(Link(model_field=reset_position(interface).to_text(), variable="start"),) if interface.reset.fields else (),
        fixed_steps=STEPS,
        validation_trials=validation_rows(kind) if reference_validation else (ValidationTrial(),),
    )
    task = compile_task(
        doc,
        functions,
        model=interface,
        input_bindings={"task-input": "target_pos"} if interface.inputs else None,
    )
    assert isinstance(task, DocumentTask), task
    return doc, task


REFERENCE_DIR = Path(__file__).parents[1] / "fixtures" / "retirement"


def reference_metadata():
    return json.loads((REFERENCE_DIR / "reference.json").read_text())


def validation_rows(kind):
    return tuple(
        ValidationTrial(
            id=f"trial-{index}",
            variables={name: expression(json.dumps(value)) for name, value in row["variables"].items()},
            epoch_steps=row["epoch_steps"],
        )
        for index, row in enumerate(reference_metadata()["tasks"][kind]["validation_rows"], 1)
    )
