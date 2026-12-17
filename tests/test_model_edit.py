"""Addressed operations and the model-document transaction invariants."""

from itertools import count
from shutil import copytree
from uuid import UUID

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
import pytest

from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_document import ModelComponent, ModelDocument, SignalType
from feedbax.contracts.model_edit import ModelEditCommand, ModelEditProblem, ModelEditState
from feedbax.contracts.project import BasedDocument, RootDocument, Project
from feedbax.contracts.stored_model import (
    STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredDelayAttachment, StoredModelDocument, stored_model_attachment,
    stored_model_component,
)
from feedbax.compiler import model_edit
from feedbax.compiler.model_edit import Port, apply_model_edit
from feedbax.examples import load_shipped_projects
from feedbax.studio.model_undo import apply_delta, inverse_delta
from feedbax.web.app import create_app
from tests.support.saved_project import save_project

SCALAR = Port(SignalType(base="scalar", shape=()), label="Signal")


def _address(scope=(), kind="graph", **fields):
    return {"composites": scope, "element": {"kind": kind, **fields}}


def _end(component, port):
    return {"owner": "component", "component": component, "port": port}


def _leaf(type_="leaf", **fields):
    return {"kind": "leaf", "name": "Same", "type": type_, "fields": fields}


def _ports(component, direction, port):
    if component["type"] == "mass":
        return Port("translational", label="Flange") if direction == "physical" and port == "flange" else None
    return SCALAR if (direction, port) in {("input", "in"), ("output", "out")} else None


def _component_problem(component, domain):
    if component["kind"] == "leaf" and (component["type"] == "mass") != (domain is not None):
        return "Component is unavailable in this interior"
    return None


def _settled(client, url, result):
    """The result with the project a fresh read gives, after checking the reply's revisions against it."""
    snapshot = client.post(url + "/op/readProject", json={}).json()
    members = result["members"]
    assert (members["revision"], members["presentation_revision"]) == (
        snapshot["revision"], snapshot["presentation_revision"],
    )
    return result | {"snapshot": snapshot}


def _execute(state, op, **fields):
    if op in {"add_component", "insert_component", "insert_physical_component"}:
        fields["component"] = stored_model_component(TypeAdapter(ModelComponent).validate_python(fields["component"]))
    command = ModelEditCommand.model_validate({"operation": {"op": op, **fields}})
    return apply_model_edit(state, command, ports=_ports, component_problem=_component_problem)


def _bytes(state):
    return canonical_json_v2_bytes(state.model_dump(mode="json"))


@pytest.mark.parametrize(("scope", "grow_source"), [((), True), ((), False), (("outer",), False)])
def test_boundary_growth_reviews_and_stores_a_port(scope, grow_source):
    state = _start()
    empty = {"owner": "inputs" if grow_source else "outputs", "port": "__new_port__"}
    source, target = (empty, _end("same", "in")) if grow_source else (_end("same", "out"), empty)
    graph = _address(scope)
    review = model_edit.edits.ModelConnectionReviewRequest.model_validate({
        "revision": "0" * 64, "document": "model", "graph": graph, "source": source, "grow_source": grow_source,
    })
    reviewed = model_edit.review_model_connections(
        state.document, review, layout=lambda _: {("input", "in"): SCALAR, ("output", "out"): SCALAR},
        next_input=lambda _: None,
    )
    verdict = next(item for item in reviewed.targets if item.target.model_dump(mode="json") == target)
    assert verdict.reason is None and verdict.problem is None
    assert verdict.growing is not grow_source
    result = _execute(state, "connect", graph=graph, source=source, target=target,
                      grow_source=grow_source, grow_target=not grow_source)
    assert len(result.changed) == 2 and not result.problems, result
    saved = result.state.document.model_dump(mode="json")
    for id_ in scope:
        saved = saved["interior"]["components"][id_]
    side = "source" if grow_source else "target"
    wires = saved["interior"]["wires"].values()
    wire = next(wire for wire in wires if wire[side]["owner"] == empty["owner"])
    port = next(port for port in saved["ports"][empty["owner"]] if port["id"] == wire[side]["port"])
    assert port["id"] != empty["port"]
    assert port["name"] == (SCALAR.label if grow_source else "Output")
    expected = SCALAR.type if grow_source else SignalType()
    assert port["type"] == expected.model_dump(mode="json")


def test_composite_without_input_to_output_path_needs_no_delay():
    def port(id_):
        return {"id": id_, "name": id_, "type": {"shape": []}}

    junction = {
        "kind": "composite", "name": "Junction",
        "ports": {"inputs": [port("left"), port("right")], "outputs": [port("out-left"), port("out-right")]},
        "interior": {"wires": {
            side: {"source": {"owner": "inputs", "port": side}, "target": {"owner": "outputs", "port": f"out-{side}"}}
            for side in ("left", "right")
        }},
    }
    state = ModelEditState.model_validate({"document": {
        "step_seconds": 0.01,
        "ports": {},
        "interior": {
            "components": {"gain": _leaf(), "junction": junction},
            "wires": {"forward": {"source": _end("gain", "out"), "target": _end("junction", "left")}},
        },
    }})
    result = _execute(
        state, "connect", graph=_address(), source=_end("junction", "out-right"), target=_end("gain", "in"),
    )
    returned = result.changed[0].element.id
    assert not result.state.document.interior.wires[returned].attachments
    result = _execute(
        result.state, "connect", graph=_address(), source=_end("junction", "out-left"), target=_end("gain", "in"),
    )
    (delay,) = result.state.document.interior.wires[returned].attachments
    assert delay.kind == "delay" and (delay.delay.value, delay.delay.unit) == (1, "st")


@pytest.mark.parametrize("initial_source", [
    {"kind": "value", "value": 2.5},
    {"kind": "task", "variable": "context"},
    {"kind": "wire"},
    {"kind": "wire", "source": _end("same", "out")},
])
def test_delay_initial_modes_are_authored_by_the_attachment_command(initial_source):
    parent = {"kind": "wire", "id": "in"}
    address = _address(("outer",), "attachment", parent=parent, id="lag")
    attachment = {
        "kind": "delay", "delay": "5 st", "initial_source": initial_source,
    }
    result = _execute(_start(), "set_attachment", difference={
        "op": "add", "address": address, "attachment": attachment, "after": None,
    })
    assert not isinstance(result, ModelEditProblem), result
    archived = ModelEditState.model_validate_json(result.state.model_dump_json())
    graph = archived.document.interior.components["outer"].interior
    (delay,) = graph.wires["in"].attachments
    assert delay.id == "lag" and (delay.delay.value, delay.delay.unit) == (5, "st")
    assert stored_model_attachment(delay).model_dump(mode="json") == attachment


def _start(deep_name="inner", *, decorated=False, fanout=False, default=False):
    delay = {"kind": "delay", "id": "delay", "delay": {"value": 1, "unit": "st"}}
    inner = {"components": {"same": _leaf("leaf", gain=1), "sink": _leaf()}}
    comp = {"kind": "composite", "name": deep_name, "ports": {
        "inputs": [{"id": "in", "name": "In", "type": {}, **({"default": {"value": 0}} if default else {})}],
        "outputs": [{"id": "out", "name": "Out", "type": {}}],
    }, "interior": inner}
    inner["wires"] = {
        "input": {"source": {"owner": "inputs", "port": "in"}, "target": _end("same", "in"),
                  "attachments": [{"kind": "probe", "id": "inner-probe", "name": "Read"}]},
        "output": {"source": _end("same", "out"), "target": {"owner": "outputs", "port": "out"},
                   "attachments": [{"kind": "probe", "id": "output-probe", "name": "Write"}]},
    }
    if fanout:
        inner["wires"]["fanout"] = {"source": {"owner": "inputs", "port": "in"}, "target": _end("sink", "in")}
    components = {"same": _leaf(), "sink": _leaf(), "child": comp}
    wires = {
        "out": {"source": _end("child", "out"), "target": _end("sink", "in"),
                "attachments": [{"kind": "intervention", "id": "outer-transform", "operation": "Scale"}]},
    }
    if not default:
        wires["in"] = {"source": _end("same", "out"), "target": _end("child", "in"),
                       "attachments": [delay] if decorated else []}
    outer = {"kind": "composite", "name": "Outer", "ports": {},
             "interior": {"components": components, "wires": wires}}
    physics = {"kind": "composite", "name": "Physics",
               "ports": {"physical": [{"id": "frame", "name": "Frame", "type": "translational"}]},
               "interior": {"physical_domain": "translational", "components": {"mass": _leaf("mass")}}}
    return ModelEditState.model_validate({
        "document": {"step_seconds": 0.01, "ports": {}, "interior": {
            "components": {"outer": outer, "same": _leaf(), "sink": _leaf(), "physics": physics},
        }},
        "positions": {
            ModelAddress.model_validate(_address(scope, "component", id="same")).to_text(): {"x": index, "y": 0}
            for index, scope in enumerate(((), ("outer",), ("outer", "child")))
        },
    })


@pytest.mark.parametrize("operation", ["duplicate", "paste"])
def test_copy_leaves_the_source_card_header_reachable(operation):
    source = ModelAddress.model_validate(_address((), "component", id="outer"))
    nested = ModelAddress.model_validate(_address(("outer",), "component", id="same"))
    state = _execute(_start(), "place_cards", placements=[
        {"address": source.model_dump(mode="json"), "position": {"x": 300, "y": 200}},
    ]).state
    selection = [source.model_dump(mode="json")]
    if operation == "duplicate":
        result = _execute(state, "duplicate", selection=selection)
    else:
        clipboard = _execute(state, "copy", selection=selection).clipboard
        result = _execute(state, "paste", graph=_address(), clipboard=clipboard)

    (copy,) = result.changed
    assert result.state.positions[source.to_text()].model_dump() == {"x": 300, "y": 200}
    assert result.state.positions[copy.to_text()].model_dump() == {"x": 336, "y": 236}
    copied_child = nested.model_copy(update={"composites": (copy.element.id,)})
    assert result.state.positions[copied_child.to_text()] == state.positions[nested.to_text()]


def test_group_places_its_card_at_one_of_the_selected_members():
    addresses = [ModelAddress.model_validate(_address((), "component", id=id_)) for id_ in ("same", "sink")]
    positions = [{"x": 300, "y": 150}, {"x": 550, "y": 240}]
    selection = [address.model_dump(mode="json") for address in addresses]
    state = _execute(_start(), "place_cards", placements=[
        {"address": address, "position": position} for address, position in zip(selection, positions, strict=True)
    ]).state
    result = _execute(state, "group", selection=selection, name="Controller")
    group = result.changed[-1]
    assert result.state.positions[group.to_text()].model_dump() == positions[0]
    for member in addresses:
        moved = member.model_copy(update={"composites": (group.element.id,)})
        assert result.state.positions[moved.to_text()] == state.positions[member.to_text()]


def test_boundary_cards_keep_positions_until_their_graph_goes():
    inner = ModelAddress.model_validate(_address(("outer", "child"), "inputs"))
    root = ModelAddress.model_validate(_address((), "outputs"))
    moved = _execute(_start(), "place_cards", placements=[
        {"address": inner.model_dump(mode="json"), "position": {"x": 5, "y": 6}},
    ])
    moved = _execute(moved.state, "place_cards", placements=[
        {"address": root.model_dump(mode="json"), "position": {"x": 7, "y": 8}},
    ])
    later = _execute(moved.state, "place_cards", placements=[{"address": _address((), "component", id="same"), "flipped": True}])
    assert later.state.positions[inner.to_text()].x == 5
    assert later.state.positions[root.to_text()].y == 8
    ungrouped = _execute(later.state, "ungroup", address=_address(("outer",), "component", id="child"))
    assert inner.to_text() not in ungrouped.state.positions
    assert root.to_text() in ungrouped.state.positions
    missing = _execute(_start(), "place_cards", placements=[
        {"address": _address(("absent",), "inputs"), "position": {"x": 0, "y": 0}},
    ])
    assert isinstance(missing, ModelEditProblem)


def test_an_arrangement_is_written_with_the_edit_made_on_it_and_unflips_and_clears_routes():
    outer = ("outer",)
    same, sink = _address(outer, "component", id="same"), _address(outer, "component", id="sink")
    routed = _execute(_start(), "route_wire", address=_address(outer, "wire", id="out"), waypoints=[{"x": 1, "y": 1}])
    flipped = _execute(routed.state, "place_cards", placements=[{"address": sink, "flipped": True}])
    command = ModelEditCommand.model_validate({
        "arrangement": {"op": "place_cards", "rerouted": [_address(outer, "wire", id="out")], "placements": [
            {"address": same, "position": {"x": 10, "y": 20}, "flipped": True},
            {"address": sink, "position": {"x": 30, "y": 40}, "flipped": False},
        ]},
        "operation": {"op": "delete", "selection": [_address(outer, "component", id="child")]},
    })
    result = apply_model_edit(flipped.state, command, ports=_ports, component_problem=_component_problem)
    key = lambda address: ModelAddress.model_validate(address).to_text()
    assert result.state.positions[key(same)].x == 10
    assert result.state.flipped == {key(same): True}
    assert result.state.waypoints == {}
    assert "child" not in result.state.document.interior.components["outer"].interior.components
    assert [ModelAddress.model_validate(address).element.kind for address in result.changed] == ["component"]
    assert key(result.changed[0]) == key(_address(outer, "component", id="child"))


def test_added_component_takes_the_id_it_is_given_and_refuses_one_in_use():
    """Studio draws a dropped card under the id it sends, so the stored component must carry that id."""
    placed = _execute(_start(), "add_component", graph=_address(("outer",)), component=_leaf(), position={"x": 1, "y": 2}, id="dropped")
    assert not isinstance(placed, ModelEditProblem), placed
    assert placed.changed == (ModelAddress.model_validate(_address(("outer",), "component", id="dropped")),)
    assert "dropped" in placed.state.document.interior.components["outer"].interior.components
    inserted = _execute(_start(), "insert_component", address=_address(("outer",), "wire", id="in"), component=_leaf(),
                        input_port="in", output_port="out", position={"x": 1, "y": 2}, id="between")
    assert not isinstance(inserted, ModelEditProblem), inserted
    assert inserted.changed[0] == ModelAddress.model_validate(_address(("outer",), "component", id="between"))
    start = _start()
    before = _bytes(start)
    clash = _execute(start, "add_component", graph=_address(("outer",)), component=_leaf(), position={"x": 1, "y": 2}, id="in")
    assert isinstance(clash, ModelEditProblem)
    assert clash.address == ModelAddress.model_validate(_address(("outer",), "wire", id="in"))
    assert _bytes(start) == before


def test_invalid_model_edit_stays_on_the_edited_field_without_echoing_its_value():
    address = _address((), "field", parent={"kind": "graph"}, path=["step_seconds"])
    start = _start()
    result = _execute(start, "set_field", address=address, value="the submitted value")

    assert isinstance(result, ModelEditProblem)
    assert result.address == ModelAddress.model_validate(address)
    assert "step_seconds" in result.detail
    assert "the submitted value" not in result.detail
    assert "https://" not in result.detail


def test_ungroup_preserves_attachment_order_and_refuses_shared_delay():
    address = _address(("outer",), "component", id="child")
    assert _ungroup_reason(_start(decorated=True), address) is None
    accepted = _execute(_start(decorated=True), "ungroup", address=address)
    assert not isinstance(accepted, ModelEditProblem), accepted
    wires = accepted.state.document.interior.components["outer"].interior.wires.values()
    assert {tuple(a.id for a in wire.attachments) for wire in wires} == {
        ("delay", "inner-probe"), ("outer-transform", "output-probe"),
    }

    start = _start(decorated=True, fanout=True)
    before = _bytes(start)
    refused = _execute(start, "ungroup", address=address)
    assert isinstance(refused, ModelEditProblem)
    assert refused.address == ModelAddress.model_validate(_address(("outer",), "wire", id="in"))
    assert _ungroup_reason(start, address) == refused.detail
    assert _bytes(start) == before


@pytest.mark.parametrize("outside", [False, True])
def test_ungroup_refuses_port_attachments(outside):
    raw = _start().model_dump(mode="json")
    child = raw["document"]["interior"]["components"]["outer"]["interior"]["components"]["child"]
    placement = child if outside else child["interior"]
    placement["attachments"] = {"sources": {"out" if outside else "in": [{"kind": "probe", "id": "probe", "name": "Read"}]}}
    state = ModelEditState.model_validate(raw)
    before = _bytes(state)
    address = _address(("outer",), "component", id="child")
    result = _execute(state, "ungroup", address=address)
    assert isinstance(result, ModelEditProblem)
    assert result.address.element.kind == "port"
    assert _ungroup_reason(state, address) == result.detail
    assert _bytes(state) == before


def test_ungroup_refuses_an_unconnected_input_default():
    state = _start(default=True)
    address = _address(("outer",), "component", id="child")
    result = _execute(state, "ungroup", address=address)
    assert isinstance(result, ModelEditProblem)
    assert result.address.element.kind == "port"
    assert _ungroup_reason(state, address) == result.detail


def _ungroup_reason(state, address):
    target = ModelAddress.model_validate(address)
    return next(
        item.reason for item in model_edit.ModelEditDraft(state, _ports).ungroup_eligibility()
        if item.address == target
    )


def test_addressed_route_settles_document_and_position_and_rejects_raw_patch(tmp_path):
    path = tmp_path / "project"
    project = Project(documents={
        "model": RootDocument(label="Model", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, payload={
            "step_seconds": "0.01 s", "ports": {},
            "interior": {"components": {"outer": {
                "kind": "composite", "label": "Outer", "ports": {}, "interior": {},
            }}},
        }),
    })
    save_project(path, project, name="project", store="store")
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        url = "/api/projects/project"
        before = client.post(url + "/op/readProject", json={}).json()
        patch = client.patch(url, json={
            "revision": before["revision"],
            "address": {"kind": "document", "id": "model"},
            "patches": [{"op": "replace", "path": "/payload/step_seconds", "value": "0.02 s"}],
        })
        assert patch.status_code == 422, patch.text
        body = {
            "revision": before["revision"], "presentation_revision": before["presentation_revision"],
            "document": "model",
            "command": {"operation": {
                "op": "add_component", "graph": _address(("outer",)),
                "component": {"kind": "leaf", "label": "Scale", "type": "feedbax.Scale"},
                "position": {"x": 2, "y": 3},
            }},
        }
        response = client.post(url + "/op/editModel", json=body)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["status"] == "applied", result
        address = ModelAddress.model_validate(result["changed"][0])
        reopened = client.post(url + "/op/readProjectOpened", json={}).json()["snapshot"]
        payload = reopened["project"]["documents"]["model"]["payload"]
        outer = payload["interior"]["components"]["outer"]
        assert list(outer["interior"]["components"]) == [address.element.id]
        assert reopened["presentation"]["documents"]["model"]["positions"][address.to_authored_text()] == {
            "x": 2, "y": 3,
        }
        assert client.post(url + "/op/editModel", json=body).status_code == 409
        later = client.post(url + "/op/writeProjectPresentation", json={
            "revision": reopened["presentation_revision"],
            "presentation": reopened["presentation"] | {"groups": [{"name": "A group", "hidden": True}]},
        }).json()

        def replay(snapshot, token, target=url):
            return client.post(target + "/op/undoModel", json={
                "revision": snapshot["revision"],
                "presentation_revision": snapshot["presentation_revision"],
                "token": token,
            })

        token = result["undo_token"]
        assert replay(later, ("A" if token[0] != "A" else "B") + token[1:]).status_code == 422
        assert replay(reopened, token).status_code == 409
        undone = replay(later, token)
        assert undone.status_code == 200, undone.text
        inverse = _settled(client, url, undone.json()["result"])
        saved = inverse["snapshot"]
        assert saved["project"] == before["project"]
        assert saved["presentation"]["groups"] == [{"name": "A group", "hidden": True}]
        assert not saved["presentation"].get("documents")
        assert replay(saved, token).status_code == 409
        canonical = f"/api/projects/{saved['project_id']}"
        redone = replay(saved, inverse["undo_token"], canonical)
        assert redone.status_code == 200, redone.text
        reapplied = _settled(client, canonical, redone.json()["result"])["snapshot"]
        assert reapplied["project"] == reopened["project"]
        assert reapplied["presentation"] == later["presentation"]
        retired = path.rename(tmp_path / "old-project")
        copytree(retired, path)
        replacement = client.post(url + "/op/readProject", json={}).json()
        assert replacement["revision"] == reapplied["revision"]
        assert replacement["project_id"] != reapplied["project_id"]
        rejected = replay(replacement, redone.json()["result"]["undo_token"])
        assert rejected.status_code == 422 and "another project" in rejected.text
        assert client.post(url + "/op/readProject", json={}).json() == replacement


def test_card_move_and_relabel_keep_compact_position_on_reopen(tmp_path):
    shipped = load_shipped_projects()["point-mass-reaching"].documents["point-mass"]
    project = Project(documents={"model": shipped})
    root = tmp_path / "project"
    save_project(root, project, name="project", store="store")
    plant = ModelAddress.from_authored_text("component.plant")
    address = plant.model_dump(mode="json")
    position = {"x": 18, "y": 25}
    url = "/api/projects/project"
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        def apply(snapshot, operation):
            response = client.post(url + "/op/editModel", json={
                "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
                "document": "model", "command": {"operation": operation},
            })
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "applied", result
            return _settled(client, url, result)["snapshot"]

        before = client.post(url + "/op/readProject", json={}).json()
        moved = apply(before, {"op": "place_cards", "placements": [{"address": address, "position": position}]})
        assert moved["presentation"]["documents"]["model"]["positions"] == {"component.plant": position}
        renamed = apply(moved, {"op": "rename", "address": address, "name": "Hand"})
        assert renamed["presentation_revision"] == moved["presentation_revision"]
        stored = root / "presentation.json"
        assert b'"component.plant":' in stored.read_bytes()
        assert plant.to_text().encode() not in stored.read_bytes()

    with TestClient(create_app(projects_dir=tmp_path)) as client:
        reopened = client.post(url + "/op/readProjectOpened", json={}).json()["snapshot"]
        assert reopened == renamed
        projection = client.post(url + "/op/readModelProjection", json={
            "revision": reopened["revision"], "document": "model",
        })
        assert projection.status_code == 200, projection.text
        assert projection.json()["address_texts"][plant.to_text()] == "component.plant"
        legacy = client.post(url + "/op/writeProjectPresentation", json={
            "revision": reopened["presentation_revision"],
            "presentation": {"documents": {"model": {"positions": {plant.to_text(): position}}}},
        })
        assert legacy.status_code == 422, legacy.text
        assert client.post(url + "/op/readProjectOpened", json={}).json()["snapshot"] == renamed


def test_batch_created_model_recovers_its_original_file_revision_after_undo(tmp_path):
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        response = client.post("/api/op/newProject", json={"name": "model-edits"})
        assert response.is_success, response.text
        empty = response.json()["snapshot"]
        url = f"/api/projects/{empty['project_id']}"
        response = client.post(url + "/op/createProjectFiles", json={
            "revision": empty["revision"],
            "files": [
                {"kind": "document", "id": "model", "document": {
                    "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID,
                    "payload": {"step_seconds": "0.01 s", "ports": {}, "interior": {}},
                    "label": "Model",
                }},
                {"kind": "step", "id": "fit", "step": {
                    "label": "Step",
                    "kind": "train", "base": {"inline": {"trial_documents": {"model": {"document": "model"}}}},
                }},
            ],
        })
        assert response.status_code == 200, response.text
        original = client.post(url + "/op/readProject", json={}).json()
        assert response.json()["revision"] == original["revision"]
        response = client.post(url + "/op/editModel", json={
            "revision": original["revision"], "presentation_revision": original["presentation_revision"],
            "document": "model",
            "command": {"operation": {
                "op": "add_component", "graph": _address(()),
                "component": {"kind": "leaf", "label": "Scale", "type": "feedbax.Scale"},
                "position": {"x": 2, "y": 3},
            }},
        })
        assert response.is_success, response.text
        result = response.json()["result"]
        assert result["status"] == "applied", result
        edited = _settled(client, url, result)["snapshot"]
        assert edited["revision"] != original["revision"]
        response = client.post(url + "/op/undoModel", json={
            "revision": edited["revision"], "presentation_revision": edited["presentation_revision"],
            "token": result["undo_token"],
        })
        assert response.is_success, response.text
        restored = _settled(client, url, response.json()["result"])["snapshot"]
        assert restored["file_revisions"] == original["file_revisions"]
        assert restored["revision"] == original["revision"]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_connection_review_edit_and_undo_keep_the_addressed_model(tmp_path, ambiguous):
    """Catch lost wire annotations, arbitrary selection among ambiguous wires, and refusal of invalid authored edits."""
    destination = {"owner": "outputs", "port": "out"}
    original = {"owner": "inputs", "port": "old"}
    replacement = {"owner": "inputs", "port": "new"}
    dangling = {"owner": "inputs", "port": "missing"}
    attachments = [{"kind": "intervention", "id": "transform", "operation": "scale", "operands": {"factor": {"kind": "value", "value": 2}}}]
    wires = {
        "hold": {"source": original, "target": destination, "attachments": attachments},
        "dangling": {"source": dangling, "target": {"owner": "outputs", "port": "spare"}},
    }
    if ambiguous:
        wires["alternate"] = {"source": dangling, "target": destination}
    payload = {
        "step_seconds": 0.01,
        "ports": {
            "inputs": [
                {"id": "old", "name": "Old", "type": {"shape": [2]}},
                {"id": "new", "name": "New", "type": {"shape": []}},
            ],
            "outputs": [
                {"id": "out", "name": "Out", "type": {"shape": [2]}},
                {"id": "spare", "name": "Spare", "type": {}},
            ],
        },
        "interior": {"wires": wires},
    }
    typed = StoredModelDocument.from_lowered(ModelDocument.model_validate(payload))
    project = Project(documents={"model": RootDocument(
        label="Model", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, payload=typed.model_dump(mode="json", exclude_defaults=True),
    )})
    path = tmp_path / "project"
    save_project(path, project, name="project", store="store")
    hold = ModelAddress.model_validate(_address(kind="wire", id="hold"))
    stale_layout = ModelAddress.model_validate(_address(kind="wire", id="old-layout"))
    layout = {hold.to_authored_text(): [{"x": 2, "y": 3}], stale_layout.to_authored_text(): [{"x": 9, "y": 4}]}
    url = "/api/projects/project"
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        before = client.post(url + "/op/readProject", json={}).json()
        response = client.post(url + "/op/writeProjectPresentation", json={
            "revision": before["presentation_revision"],
            "presentation": {"documents": {"model": {"waypoints": layout}}},
        })
        assert response.status_code == 200, response.text
        before = client.post(url + "/op/readProject", json={}).json()
        context = {
            "revision": before["revision"], "presentation_revision": before["presentation_revision"],
            "document": "model",
        }

        def review(source):
            response = client.post(url + "/op/reviewModelConnections", json={
                "revision": before["revision"], "document": "model", "graph": _address(), "source": source,
            })
            assert response.status_code == 200, response.text
            return next(item for item in response.json()["targets"] if item["target"] == destination)

        if not ambiguous:
            assert review(original)["reason"] == "This input already has that source"
        verdict = review(replacement)
        assert verdict["reason"] is None and verdict["problem"]
        old_wires = {"hold", "alternate"} if ambiguous else {"hold"}
        assert {item["address"]["element"]["id"] for item in verdict["replaced"]} == old_wires
        old_hold = next(item for item in verdict["replaced"] if item["address"]["element"]["id"] == "hold")
        assert [item["element"]["id"] for item in old_hold["attachments"]] == ["transform"]

        response = client.post(url + "/op/editModel", json=context | {"command": {"operation": {
            "op": "connect", "graph": _address(), "source": replacement, "target": destination,
        }}})
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["status"] == "applied", result
        saved = client.post(url + "/op/readProject", json={}).json()
        assert saved["revision"] != before["revision"]
        saved_wires = saved["project"]["documents"]["model"]["payload"]["interior"]["wires"]
        (key, wire), = [(key, wire) for key, wire in saved_wires.items() if wire["target"] == destination]
        assert wire["source"] == replacement
        assert {p["address"]["element"]["id"] for p in result["problems"]} == {key, "dangling"}
        assert saved_wires["dangling"] == wires["dangling"]
        saved_layout = saved["presentation"]["documents"]["model"]["waypoints"]
        if ambiguous:
            assert key not in old_wires and not wire.get("attachments")
            assert saved_layout == {stale_layout.to_authored_text(): layout[stale_layout.to_authored_text()]}
        else:
            original_wire = before["project"]["documents"]["model"]["payload"]["interior"]["wires"]["hold"]
            assert key == "hold" and wire["attachments"] == original_wire["attachments"]
            assert saved_layout == layout

        response = client.post(url + "/op/undoModel", json={
            "revision": saved["revision"], "presentation_revision": saved["presentation_revision"],
            "token": result["undo_token"],
        })
        assert response.status_code == 200, response.text
        undone = _settled(client, url, response.json()["result"])["snapshot"]
        assert undone["project"] == before["project"]
        assert undone["presentation"] == before["presentation"]

        response = client.post(url + "/op/editModel", json=context | {
            "revision": undone["revision"], "presentation_revision": undone["presentation_revision"],
            "command": {"operation": {
                "op": "rename", "address": _address(kind="port", end=replacement), "name": "Old",
            }},
        })
        assert response.status_code == 200, response.text
        renamed = response.json()["result"]
        assert renamed["status"] == "applied", renamed
        snapshot = client.post(url + "/op/readProject", json={}).json()
        stored = snapshot["project"]["documents"]["model"]["payload"]
        assert [(key, port["label"]) for key, port in stored["ports"]["inputs"].items()] == [("old", "Old"), ("new", "Old")]
        response = client.post(url + "/op/readModelProjection", json={"revision": snapshot["revision"], "document": "model"})
        assert response.status_code == 200, response.text
        projection = response.json()
        assert StoredModelDocument.model_validate(projection["resolved_model"]).interior.wires == (
            StoredModelDocument.model_validate(stored).interior.wires
        )
        ports = {p["address"]["element"]["end"]["port"] for p in renamed["problems"]
                 if p["address"]["element"]["kind"] == "port"}
        assert ports == {"old", "new"}


def test_served_connect_adds_and_undoes_one_delay_and_can_move_it(tmp_path):
    shipped = load_shipped_projects()["point-mass-reaching"].documents["point-mass"]
    payload = shipped.model_dump(mode="json")["payload"]
    interior = payload["interior"]
    drive = interior["wires"].pop("drive")
    interior["components"]["carry"] = {
        "kind": "leaf", "type": "feedbax.Gain", "label": "Carry", "fields": {"gain": 1},
    }
    interior["wires"]["carry-input"] = {"source": _end("cell", "hidden"), "target": _end("carry", "input")}
    project = Project(documents={"model": RootDocument(label="Model", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, payload=payload)})
    save_project(tmp_path / "project", project, store="store")

    url = "/api/projects/project"
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        before = client.post(url + "/op/readProject", json={}).json()

        def edit(snapshot, operation):
            response = client.post(url + "/op/editModel", json={
                "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
                "document": "model", "command": {"operation": operation},
            })
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "applied", result
            return _settled(client, url, result)

        def wires(snapshot):
            return snapshot["project"]["documents"]["model"]["payload"]["interior"]["wires"]

        drive = edit(before, {"op": "connect", "graph": _address(), **drive})["snapshot"]
        (plant_input,) = [wire for wire in wires(drive).values() if wire["target"] == _end("plant", "force")]
        assert not plant_input.get("attachments")
        close_loop = {"op": "connect", "graph": _address(), "source": _end("carry", "output"), "target": _end("cell", "hidden")}
        result = edit(drive, close_loop)
        closed = result["snapshot"]
        (closing, wire), = [(key, wire) for key, wire in wires(closed).items() if wire["target"] == _end("cell", "hidden")]
        (delay,) = wire["attachments"].values()
        assert delay == {"kind": "delay"}
        duration = StoredDelayAttachment.model_validate(delay).delay
        assert (duration.value, duration.unit) == (1, "st")

        undo = client.post(url + "/op/undoModel", json={
            "revision": closed["revision"], "presentation_revision": closed["presentation_revision"],
            "token": result["undo_token"],
        })
        assert undo.status_code == 200, undo.text
        undone = _settled(client, url, undo.json()["result"])["snapshot"]
        assert wires(undone) == wires(drive)

        result = edit(undone, close_loop)
        closed = result["snapshot"]
        (closing, wire), = [(key, wire) for key, wire in wires(closed).items() if wire["target"] == _end("cell", "hidden")]
        (delay_id, delay), = wire["attachments"].items()
        src = _address(kind="attachment", parent={"kind": "wire", "id": closing}, id=delay_id)
        dst = _address(kind="wire", id="carry-input")
        moved = edit(closed, {"op": "move_wire_attachment", "address": src, "destination": dst})
        assert not moved["problems"], moved["problems"]
        after = moved["snapshot"]
        assert not wires(after)[closing].get("attachments")
        assert wires(after)["carry-input"]["attachments"] == {delay_id: delay}

        dst_delay = _address(kind="attachment", parent=dst["element"], id=delay_id)
        deleted = edit(after, {"op": "delete", "selection": [dst_delay]})
        loop = {issue["address"]["element"]["id"] for issue in deleted["problems"] if "same-step loop" in issue["reason"]}
        assert loop == {closing, "carry-input"}


def test_incompatible_local_physical_ports_keep_an_addressed_connection():
    """Catch a refusal after connecting two existing ports in a physical interior."""
    data = _start().model_dump(mode="json")
    physics = data["document"]["interior"]["components"]["physics"]
    physics["ports"]["physical"][0]["type"] = "rotational"
    state = ModelEditState.model_validate(data)
    result = _execute(
        state, "connect_physical", graph=_address(("physics",)),
        connection={"a": _end("mass", "flange"), "b": {"owner": "boundary", "port": "frame"}},
    )
    graph = result.state.document.interior.components["physics"].interior
    connection, = graph.connections.values()
    assert connection.a.port == "flange" and connection.b.port == "frame"
    problem, = result.problems
    assert problem.address == result.changed[0]


def test_ungroup_rekeys_attachments_when_distinct_chains_share_a_key():
    raw = _start().model_dump(mode="json")
    outer = raw["document"]["interior"]["components"]["outer"]["interior"]
    outer["wires"]["out"]["attachments"][0]["id"] = "output-probe"
    state = ModelEditState.model_validate(raw)
    result = _execute(state, "ungroup", address=_address(("outer",), "component", id="child"))
    assert not isinstance(result, ModelEditProblem), result
    stored = StoredModelDocument.from_lowered(result.state.document)
    chain = stored.interior.components["outer"].interior.wires["out"].attachments
    first, second = chain
    assert first == "output-probe" and second != first
    old = ModelAddress.model_validate(_address(("outer", "child"), "attachment",
                                               parent={"kind": "wire", "id": "output"}, id=first))
    assert result.relocations[old.to_text()] == ModelAddress.at_stored_path(
        ("interior", "components", "outer", "interior", "wires", "out", "attachments", second),
    )


def _graphs(owner, scope=()):
    graph = owner.interior
    yield scope, owner, graph
    for id_, component in graph.components.items():
        if component.kind == "composite":
            yield from _graphs(component, (*scope, id_))


class ModelEdits(RuleBasedStateMachine):
    """Element ids the service mints are counted, not random, so Hypothesis can replay a case exactly."""

    def __init__(self):
        super().__init__()
        ids = count(1)
        self._uuid4 = model_edit.uuid4
        model_edit.uuid4 = lambda: UUID(int=next(ids))

    @initialize(inner=st.text(alphabet="abc", min_size=1, max_size=5), decorated=st.booleans())
    def initialize_project(self, inner, decorated):
        self.current = self.initial = _start(inner, decorated=decorated)
        self.undo = []
        self.redo = []
        self.clipboard = None

    def edit(self, operation, **fields):
        before = _bytes(self.current)
        result = _execute(self.current, operation, **fields)
        assert _bytes(self.current) == before
        if isinstance(result, ModelEditProblem):
            return result
        if result.clipboard is not None:
            self.clipboard = result.clipboard
        if _bytes(result.state) != before:
            self.undo.append(tuple(inverse_delta(
                self.current.model_dump(mode="json"), result.state.model_dump(mode="json"),
            )))
            self.redo.clear()
            self.current = result.state
        return result

    def choose(self, data):
        return data.draw(st.sampled_from(list(_graphs(self.current.document))))

    @rule(data=st.data())
    def add(self, data):
        scope, _, graph = self.choose(data)
        self.edit("add_component", graph=_address(scope), component=_leaf(
            "mass" if graph.physical_domain else "leaf", gain=1,
        ), position={"x": 0, "y": 2})

    @rule(data=st.data())
    def selection(self, data):
        scope, _, graph = self.choose(data)
        if not graph.components:
            return
        selection = [_address(scope, "component", id=id_) for id_ in data.draw(
            st.lists(st.sampled_from(tuple(graph.components)), min_size=1, max_size=3, unique=True)
        )]
        action = data.draw(st.sampled_from(["copy", "cut", "delete", "duplicate", "group"]))
        before = self.current
        result = self.edit(action, selection=selection, **({"name": "Group"} if action == "group" else {}))
        if action == "group" and not isinstance(result, ModelEditProblem):
            address = result.changed[-1]
            restored = self.edit("ungroup", address=address)
            assert not isinstance(restored, ModelEditProblem), restored
            assert _bytes(self.current) == _bytes(before)

    @rule(data=st.data())
    def paste(self, data):
        scope, _, _ = self.choose(data)
        if self.clipboard is not None:
            self.edit("paste", graph=_address(scope), clipboard=self.clipboard)

    @rule(data=st.data())
    def wire(self, data):
        scope, _, graph = self.choose(data)
        leaves = [id_ for id_, component in graph.components.items() if component.kind == "leaf"]
        if not leaves:
            return
        a, b = data.draw(st.tuples(st.sampled_from(leaves), st.sampled_from(leaves)))
        if graph.physical_domain:
            self.edit("connect_physical", graph=_address(scope), connection={
                "a": _end(a, "flange"), "b": {"owner": "boundary", "port": "frame"},
            })
        else:
            self.edit("connect", graph=_address(scope), source=_end(a, "out"), target=_end(b, "in"))

    @rule(data=st.data())
    def bring_in(self, data):
        scope, _, graph = self.choose(data)
        composites = [id_ for id_, item in graph.components.items() if item.kind == "composite"]
        leaves = [id_ for id_, item in graph.components.items() if item.kind == "leaf"]
        if composites and leaves and graph.physical_domain is None:
            a = data.draw(st.sampled_from(leaves))
            b = data.draw(st.sampled_from(composites))
            self.edit("bring_signal_in", source_graph=_address(scope), source=_end(a, "out"),
                      destination=_address((*scope, b)))

    @rule(data=st.data())
    def port(self, data):
        scope, owner, _ = self.choose(data)
        direction = data.draw(st.sampled_from(["inputs", "outputs"]))
        ports = getattr(owner.ports, direction)
        if not ports or data.draw(st.booleans()):
            self.edit("add_port", graph=_address(scope), direction=direction[:-1], port={
                "id": data.draw(st.sampled_from(["edit-a", "edit-b", "edit-c"])),
                "name": data.draw(st.sampled_from(["A", "B", "C"])), "type": {},
            })
        else:
            port = data.draw(st.sampled_from(ports))
            address = _address(scope, "port", end={"owner": direction, "port": port.id})
            action = data.draw(st.sampled_from(["remove_port", "rename", "move_port"]))
            kwargs = {"name": "Renamed"} if action == "rename" else {"index": 0} if action == "move_port" else {}
            self.edit(action, address=address, **kwargs)

    @rule(data=st.data(), value=st.integers(-3, 5))
    def fields(self, data, value):
        scope, _, graph = self.choose(data)
        if graph.components:
            id_ = data.draw(st.sampled_from(tuple(graph.components)))
            self.edit("set_field", address=_address(scope, "field", parent={"kind": "component", "id": id_},
                                                      path=["fields", "gain"]), value=value)
            self.edit("rename", address=_address(scope, "component", id=id_), name=f"Name {value}")

    @rule()
    def undo_edit(self):
        if self.undo:
            self.replay(self.undo, self.redo)

    @rule()
    def redo_edit(self):
        if self.redo:
            self.replay(self.redo, self.undo)

    def replay(self, source, target):
        before = self.current.model_dump(mode="json")
        after = self.current.model_dump(mode="json")
        apply_delta(after, source.pop())
        target.append(tuple(inverse_delta(before, after)))
        self.current = ModelEditState.model_validate(after)

    @invariant()
    def local_ids_and_wire_directions(self):
        for _, owner, graph in _graphs(self.current.document):
            ports = (*owner.ports.inputs, *owner.ports.outputs, *owner.ports.physical)
            assert len(ports) == len({port.id for port in ports})
            connections = getattr(graph, "connections", {})
            assert len(graph.components) + len(graph.wires) + len(connections) == len(
                graph.components.keys() | graph.wires.keys() | connections.keys()
            )
            targets = []
            for wire in graph.wires.values():
                for end, boundary, direction in ((wire.source, "inputs", "output"), (wire.target, "outputs", "input")):
                    if end.owner == "component":
                        component = graph.components[end.component]
                        if component.kind == "composite":
                            assert end.port in {p.id for p in getattr(component.ports, direction + "s")}
                        else:
                            assert _ports(component.model_dump(), direction, end.port) is not None
                    else:
                        assert end.owner == boundary
                        assert end.port in {p.id for p in getattr(owner.ports, boundary)}
                targets.append(wire.target.model_dump_json())
            assert len(targets) == len(set(targets))
            for connection in connections.values():
                for end in (connection.a, connection.b):
                    if end.owner == "component":
                        assert end.component in graph.components
                    else:
                        assert end.port in {p.id for p in owner.ports.physical}

    def teardown(self):
        try:
            final = _bytes(self.current)
            steps = len(self.undo)
            for _ in range(steps):
                self.undo_edit()
            assert _bytes(self.current) == _bytes(self.initial)
            for _ in range(steps):
                self.redo_edit()
            assert _bytes(self.current) == final
        finally:
            model_edit.uuid4 = self._uuid4


TestModelEdits = ModelEdits.TestCase
TestModelEdits.settings = settings(max_examples=30, stateful_step_count=22, deadline=None)


def test_exposing_a_member_stores_one_key_and_leaves_with_its_composite(tmp_path):
    member = {"kind": "leaf", "label": "Gain", "type": "feedbax.Gain", "fields": {"gain": 1}}
    payload = {"step_seconds": "0.01 s", "ports": {}, "interior": {"components": {
        "outer": {"kind": "composite", "label": "Outer", "ports": {}, "interior": {"components": {"gain": member}}},
        "root": {**member, "label": "Root"},
    }}}
    project = Project(documents={
        "base": RootDocument(label="Base", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, payload=payload),
        "derived": BasedDocument(label="Derived", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, base={"document": "base"}),
    })
    save_project(tmp_path / "project", project, store="store")
    exposed = _address(("outer",), "field", parent={"kind": "component", "id": "gain"}, path=["exposed"])
    url = "/api/projects/project"
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        def edit(snapshot, document, operation):
            response = client.post(url + "/op/editModel", json={
                "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
                "document": document, "command": {"operation": operation},
            })
            if response.status_code != 200:
                return response.json()
            return _settled(client, url, response.json()["result"])

        snapshot = client.post(url + "/op/readProject", json={}).json()
        shown = edit(snapshot, "derived", {"op": "set_field", "address": exposed, "value": True})
        assert shown["status"] == "applied", shown
        differences = shown["snapshot"]["project"]["documents"]["derived"]["differences"]
        assert differences == {"/interior/components/outer/interior/components/gain/exposed": {"value": True}}
        hidden = edit(shown["snapshot"], "derived", {"op": "set_field", "address": exposed, "value": False})
        assert hidden["status"] == "applied", hidden
        assert not hidden["snapshot"]["project"]["documents"]["derived"].get("differences")

        root = _address((), "field", parent={"kind": "component", "id": "root"}, path=["exposed"])
        assert edit(snapshot, "base", {"op": "set_field", "address": root, "value": True})["refusals"][0]["code"] == "model_edit_refused"
        shown = edit(snapshot, "base", {"op": "set_field", "address": exposed, "value": True})
        hidden = edit(shown["snapshot"], "base", {"op": "set_field", "address": exposed, "value": False})
        stored = hidden["snapshot"]["project"]["documents"]["base"]["payload"]["interior"]["components"]
        assert "exposed" not in stored["outer"]["interior"]["components"]["gain"]
        shown = edit(hidden["snapshot"], "base", {"op": "set_field", "address": exposed, "value": True})
        ungrouped = edit(shown["snapshot"], "base", {"op": "ungroup", "address": _address((), "component", id="outer")})
        assert ungrouped["status"] == "applied", ungrouped
        components = ungrouped["snapshot"]["project"]["documents"]["base"]["payload"]["interior"]["components"]
        assert {key: "exposed" in item for key, item in components.items()} == {"gain": False, "root": False}


def test_a_composite_shows_and_edits_the_parameters_its_members_expose(tmp_path):
    def gain(label, **more):
        return {"kind": "leaf", "label": label, "type": "feedbax.Gain", "fields": {"gain": 2}, **more}

    inner = {"kind": "composite", "label": "Inner", "exposed": True, "ports": {},
             "interior": {"components": {"deep": gain("Deep", exposed=True), "hidden": gain("Hidden")}}}
    payload = {"step_seconds": "0.01 s", "ports": {}, "interior": {"components": {"outer": {
        "kind": "composite", "label": "Outer", "ports": {},
        "interior": {"components": {"shown": gain("Shown", exposed=True), "inner": inner, "quiet": gain("Quiet")}},
    }}}}
    project = Project(documents={"model": RootDocument(label="Model", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, payload=payload)})
    save_project(tmp_path / "project", project, store="store")
    url = "/api/projects/project"
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        snapshot = client.post(url + "/op/readProject", json={}).json()
        body = {"revision": snapshot["revision"], "document": "model", "owner": _address((), "component", id="outer")}
        response = client.post(url + "/op/readModelFields", json=body)
        assert response.status_code == 200, response.text
        fields = {
            (*field["address"]["composites"], field["address"]["element"]["parent"]["id"]): field
            for field in response.json()["fields"]
        }
        assert set(fields) == {("outer", "shown"), ("outer", "inner", "deep")}
        edit = {"address": fields["outer", "inner", "deep"]["address"], "edit": {"kind": "text", "text": "3"}}
        prepared = client.post(url + "/op/readModelFields", json=body | edit).json()
        applied = client.post(url + "/op/editModel", json={
            "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
            "document": "model", "command": prepared["command"],
        })
        assert applied.status_code == 200, applied.text
        stored = _settled(client, url, applied.json()["result"])["snapshot"]["project"]["documents"]["model"]["payload"]
        outer = stored["interior"]["components"]["outer"]["interior"]["components"]
        assert outer["inner"]["interior"]["components"]["deep"]["fields"]["gain"] == 3
        assert outer["shown"]["fields"]["gain"] == 2
