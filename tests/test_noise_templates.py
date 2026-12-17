"""Noise templates dropped on a wire, operands that grow and shrink with their wires, and the Library's Input."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.compiler.graph import GraphDocument, compile_graph
from feedbax.compiler.model_document import lower_model_document
from feedbax.contracts.project_resolution import compose_document
from feedbax.contracts.project_storage import apply_document_differences
from feedbax.contracts.set_document import SetDocument, check_fit
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from tests.support.model_document_edits import _Project

_ROOT = {"composites": [], "element": {"kind": "graph"}}
_SIGNAL = {"owner": "inputs", "port": "in"}
_RESULT = {"owner": "outputs", "port": "out"}


def _project(tmp_path, interior):
    return _Project(tmp_path, {"documents": {
        "model": {"schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "label": "Model", "payload": {
            "step_seconds": "0.01 s",
            "ports": {
                "inputs": {"in": {"label": "Signal", "type": {"base": "real", "shape": [3]}}},
                "outputs": {"out": {"label": "Result", "type": {}}},
            },
            "interior": interior,
        }},
        "quiet": {"schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "label": "Quiet", "base": {"document": "model"}},
    }, "steps": {}})


def _end(component, port):
    return {"owner": "component", "component": component, "port": port}


def _rollout(project, document, signal):
    (result,) = _outputs(compose_document(project.project().documents.get, document).payload, signal).values()
    return result


def _outputs(payload, signal):
    registry = load_application().bundle.components
    model = StoredModelDocument.model_validate(payload).lower(registry)
    lowered = lower_model_document(model, registry).graph
    prototypes = {bound: jax.ShapeDtypeStruct((3,), jnp.float32) for bound in lowered.input_bindings.values()}
    graph = compile_graph(GraphDocument(graph=lowered), registry, prototypes).graph
    key = jax.random.key(3)
    outputs = graph(dict.fromkeys(lowered.input_bindings, signal), graph.init_state(key=key), key=key)[0]
    return {name: np.asarray(value) for name, value in outputs.items()}


@pytest.mark.parametrize(("template", "zero_stays_zero"), [
    ("AdditiveNoise", False), ("MultiplicativeNoise", True), ("AdditiveMultiplicativeNoise", False),
])
def test_a_noise_template_dropped_on_a_wire_needs_no_field_and_its_levels_are_on_its_card(
    tmp_path, template, zero_stays_zero,
):
    project = _project(tmp_path, {"wires": {"straight": {"source": _SIGNAL, "target": _RESULT}}})
    with project.client:
        project.edit({
            "op": "insert_component", "address": {"composites": [], "element": {"kind": "wire", "id": "straight"}},
            "id": "noise", "component": {"kind": "definition", "definition": f"feedbax.{template}"},
            "input_port": "input", "output_port": "output", "position": {"x": 20, "y": 30},
        })
        members = project.composed("model")["interior"]["components"]["noise"]["interior"]["components"]
        samples = [key for key, member in members.items() if member["type"] == "feedbax.RandomSample"]
        assert samples and all(members[key].get("exposed") for key in samples)

        signal = jnp.asarray([1.0, -2.0, 0.5])
        noisy = _rollout(project, "model", signal)
        assert noisy.shape == (3,) and not np.allclose(noisy, signal)
        assert np.allclose(_rollout(project, "model", jnp.zeros(3)), 0.0) is zero_stays_zero

        owner = {"composites": [], "element": {"kind": "component", "id": "noise"}}
        response = project.client.post("/api/projects/reach/op/readModelFields", json={
            "revision": project.snapshot()["revision"], "document": "model", "owner": owner,
        })
        assert response.status_code == 200, response.text
        shown = response.json()
        levels = {tuple(field["address"]["composites"]) + tuple(field["address"]["element"]["path"])
                  for field in shown["fields"]}
        assert {("noise", "fields", "sd")} <= {(path[0], *path[-2:]) for path in levels}
        assert len(shown["densities"]) == len(samples)

        for key in samples:
            project.edit({"op": "set_field", "value": 0.0, "address": {"composites": ["noise"], "element": {
                "kind": "field", "parent": {"kind": "component", "id": key}, "path": ["fields", "sd"],
            }}}, document="quiet")
        quiet = project.project().documents["quiet"]
        assert len(quiet.differences) == len(samples)
        assert all(path.endswith("/fields") and change.value == {"sd": 0} or path.endswith("/fields/sd")
                   for path, change in quiet.differences.items())
        np.testing.assert_allclose(_rollout(project, "quiet", signal), signal)


def test_an_operand_port_is_released_with_its_wire_and_the_later_ones_close_up(tmp_path):
    project = _project(tmp_path, {"components": {
        "sum": {"kind": "leaf", "label": "Total", "type": "feedbax.Sum"},
        "first": {"kind": "leaf", "label": "First", "type": "feedbax.Gain"},
        "second": {"kind": "leaf", "label": "Second", "type": "feedbax.Gain"},
        "third": {"kind": "leaf", "label": "Third", "type": "feedbax.Gain"},
    }, "wires": {
        "feed-first": {"source": _SIGNAL, "target": _end("first", "input")},
        "feed-second": {"source": _SIGNAL, "target": _end("second", "input")},
        "feed-third": {"source": _SIGNAL, "target": _end("third", "input")},
        "out": {"source": _end("sum", "output"), "target": _RESULT},
    }})

    def operands():
        interior = project.composed("model")["interior"]
        sum_ = interior["components"]["sum"]
        wired = {wire["source"]["component"]: wire["target"]["port"]
                 for wire in interior["wires"].values() if wire["target"].get("component") == "sum"}
        return sum_.get("port_counts", {}).get("n_inputs", 2), wired

    with project.client:
        for index, source in enumerate(("first", "second", "third")):
            port = f"in_{index}"
            project.edit({"op": "connect", "graph": _ROOT, "source": _end(source, "output"),
                          "target": _end("sum", port), "grow_target": index >= 2})
        assert operands() == (3, {"first": "in_0", "second": "in_1", "third": "in_2"})
        middle = next(key for key, wire in project.composed("model")["interior"]["wires"].items()
                      if wire["source"].get("component") == "second")
        project.edit({"op": "delete", "selection": [
            {"composites": [], "element": {"kind": "wire", "id": middle}},
        ]})
        assert operands() == (2, {"first": "in_0", "third": "in_1"})
        project.edit({"op": "delete", "selection": [
            {"composites": [], "element": {"kind": "component", "id": "first"}},
        ]})
        assert operands() == (2, {"third": "in_1"})


def test_the_library_does_not_offer_input_and_an_author_cannot_place_one(tmp_path):
    project = _project(tmp_path, {})
    with project.client:
        response = project.client.post("/api/op/listComponents", json={})
        assert response.status_code == 200, response.text
        listed = {entry["name"]: entry for entry in response.json()["data"]["components"]}
        assert listed["feedbax.Input"]["library"] is False
        assert listed["feedbax.Sum"]["library"] is True
        refused = project.model_edit({
            "op": "add_component", "graph": _ROOT, "position": {"x": 0, "y": 0},
            "component": {"kind": "leaf", "label": "Target", "type": "feedbax.Input"},
        })
        assert refused.status_code == 422 and refused.json()["refusals"][0]["code"] == "model_edit_refused", refused.text


def test_placed_copies_share_the_templates_wire_ids_and_a_set_reaches_one_copy_by_them(tmp_path):
    project = _Project(tmp_path, {"documents": {"model": {
        "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "label": "Model", "payload": {
            "step_seconds": "0.01 s",
            "ports": {
                "inputs": {"in": {"label": "Signal", "type": {"base": "real", "shape": [3]}}},
                "outputs": {"left": {"label": "Left", "type": {}}, "right": {"label": "Right", "type": {}}},
            },
            "interior": {"wires": {
                side: {"source": _SIGNAL, "target": {"owner": "outputs", "port": side}} for side in ("left", "right")
            }},
        },
    }}, "steps": {}})
    with project.client:
        for side in ("left", "right"):
            project.edit({
                "op": "insert_component", "address": {"composites": [], "element": {"kind": "wire", "id": side}},
                "id": f"noise-{side}", "component": {"kind": "definition", "definition": "feedbax.AdditiveNoise"},
                "input_port": "input", "output_port": "output", "position": {"x": 20, "y": 30},
            })
        payload = project.composed("model")
    copies = [payload["interior"]["components"][f"noise-{side}"]["interior"]["wires"] for side in ("left", "right")]
    assert copies[0].keys() == copies[1].keys() and "sum-noise" in copies[0]

    quiet = SetDocument.model_validate({"entries": {"quiet": {"label": "Quiet", "differences": {
        "/interior/components/noise-left/interior/wires/sum-noise/attachments": {"value": {"silence": {
            "kind": "intervention", "operation": "Scale", "operands": {"factor": {"kind": "value", "value": 0.0}},
        }}},
    }}}})
    check_fit(quiet, payload)
    placed = apply_document_differences(STORED_MODEL_DOCUMENT_SCHEMA_ID, payload, quiet.entries["quiet"].differences)
    signal = jnp.asarray([1.0, -2.0, 0.5])
    outputs = {name.lower(): value for name, value in _outputs(placed, signal).items()}
    np.testing.assert_allclose(outputs["left"], signal)
    assert not np.allclose(outputs["right"], signal)
