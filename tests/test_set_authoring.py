"""Duplicate Run, edits of a selected value, Save Set and Inline Set through the API, as Studio stores them."""

from copy import deepcopy
import json

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.contracts.project_sweep import Sweep
from feedbax.jobs import _plan_run_data
from feedbax.planner.project_plan import compile_project
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanRead
from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.application_registry import application_registries

PROJECT = "sets"
BASE = f"/api/projects/{PROJECT}"
GAIN = {
    "kind": "leaf", "label": "Gain", "type": "feedbax.Scale", "revision": None, "fields": {"scale": 0.5},
    "port_counts": {}, "attachments": {"sources": {}, "sinks": {}},
}
INSERT = {"op": "insert_component", "address": {"composites": [], "element": {"kind": "wire", "id": "effector-wire"}},
          "component": GAIN, "input_port": "input", "output_port": "output", "position": {"x": 0, "y": 0}}


def _raw():
    raw = document_project(authored_documents(), evaluation=True)
    raw["steps"]["other"] = deepcopy(raw["steps"]["train"])
    five = deepcopy(raw["steps"]["train"])
    five["sweep"] = {"axes": {"rate": {"values": {
        f"r{index}": {"patches": {"settings.optimizer.learning_rate.value": {"op": "replace", "value": index / 1000}}}
        for index in range(1, 6)
    }}}}
    raw["steps"]["five"] = five
    over = deepcopy(raw["steps"]["baseline"])
    over["inputs"]["subject"]["step"] = "five"
    over["sweep"] = {"axes": {"model": {"input": "subject"}}}
    raw["steps"]["over"] = over
    pair = deepcopy(over)
    pair["inputs"]["subject"]["where"] = {"clauses": [{"rate": [{"id": value, "label": value} for value in ("r1", "r3")]}]}
    raw["steps"]["pair"] = pair
    one = deepcopy(over)
    one["inputs"]["subject"]["where"] = {"clauses": [{"rate": [{"id": "r2", "label": "r2"}]}]}
    raw["steps"]["one"] = one
    return raw


@pytest.fixture
def studio(tmp_path):
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(_raw()))
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        yield folders, client


def _runs(folders, step):
    plan = folders.read_plan(PROJECT, revision=None).plan
    return {run.key.row: run.request_id for run in plan.runs if run.key.step == step}


def _rows(folders, step):
    plan = folders.read_plan(PROJECT, revision=None).plan
    return {row.key.row: row for row in plan.rows if row.key.step == step}


def _set_edit(folders, client, command, *, store=None):
    """Prepare a set edit and store it as Studio does: its documents, then its files."""
    revision = folders.read(PROJECT).revision
    body = {"revision": revision, "command": command}
    reply = client.post(f"{BASE}/authoring/sets", json=body)
    assert reply.status_code == 200, reply.text
    edit = reply.json()
    if store is not None:
        assert edit["files"] == [] and folders.read(PROJECT).revision == revision
        choice = next(option for option in edit["store_choices"] if option["kind"] == store)
        reply = client.post(f"{BASE}/authoring/sets", json=body | {"store_choice": choice["id"]})
        assert reply.status_code == 200, reply.text
        edit = reply.json()
    else:
        assert not edit.get("store_choices"), edit
    if edit.get("created") or edit["files"]:
        written = client.patch(BASE, json={
            "revision": revision, "created": edit.get("created", []), "files": edit["files"],
        })
        assert written.status_code == 200, written.text
    return edit


def _duplicate(folders, client, step, rows=(), axes=None, *, store=None):
    row = next(iter(rows), None) or next(iter(_rows(folders, step)))
    command = {"kind": "duplicate_run", "run": {"variant": "default", "step": step, "row": row}, "rows": list(rows)}
    return _set_edit(folders, client, command | ({"axes": axes} if axes else {}), store=store)["selected"]


def _model_edit(folders, client, step, document, operation, rows, axes=None, chosen=(), *, store=None):
    snapshot = folders.read(PROJECT)
    body = {
        "revision": snapshot.revision, "presentation_revision": snapshot.presentation_revision,
        "document": document, "command": {"operation": operation}, "step": step, "rows": list(rows),
        "chosen_steps": list(chosen),
    } | ({"axes": axes} if axes else {})
    reply = client.post(f"{BASE}/model/edit", json=body)
    assert reply.status_code == 200, reply.text
    result = reply.json()["result"]
    if store is not None:
        assert result["status"] == "asked" and folders.read(PROJECT).revision == snapshot.revision
        choice = next(option for option in result["store_choices"] if option["kind"] == store)
        reply = client.post(f"{BASE}/model/edit", json=body | {"store_choice": choice["id"]})
        assert reply.status_code == 200, reply.text
        result = reply.json()["result"]
    assert result["status"] == "applied", result
    return result


def test_duplicate_run_copies_each_selected_run_of_an_evaluate_over_five_models(studio):
    folders, client = studio
    before = _runs(folders, "over")
    assert len(before) == 5
    copy = _duplicate(folders, client, "over", sorted(before)[:2])
    after = _runs(folders, "over")
    assert len(after) == 7
    assert set(after.values()) == set(before.values())
    assert copy == {"axis": "run", "value": "run-2"}


def test_duplicate_run_selected_by_a_carried_coordinate_is_conditioned_on_it(studio):
    folders, client = studio
    rows = _rows(folders, "over")
    (row,) = (key for key, row in rows.items() if row.coordinates["rate"].value_id == "r3")
    _duplicate(folders, client, "over", [row], {"rate": ["r3"]})
    after = _rows(folders, "over")
    assert len(after) == 6
    copies = [key for key, row in after.items() if "run" in row.coordinates]
    assert [after[key].coordinates["rate"].value_id for key in copies] == ["r3"]
    assert row in after and "run" not in after[row].coordinates


def test_duplicate_run_also_widens_readers_of_its_axis_values(studio):
    folders, client = studio
    readers = ("pair", "one", "over")
    before = {step: _runs(folders, step) for step in ("five", *readers)}
    authored = {step: folders.read(PROJECT).project.steps[step] for step in readers}
    assert len(before["pair"]) == 2
    _duplicate(folders, client, "five")
    after = {step: _runs(folders, step) for step in ("five", *readers)}
    assert len(after["five"]) == 10 and before["five"].items() <= after["five"].items()
    assert set(after["five"].values()) == set(before["five"].values())
    for step in readers:
        assert before[step].items() <= after[step].items()
        assert len(after[step]) == 2 * len(before[step])
    assert {step: folders.read(PROJECT).project.steps[step] for step in readers} == authored


def test_a_reader_of_every_run_keeps_its_own_exceptions_after_a_duplicate(studio):
    folders, client = studio
    row = sorted(_runs(folders, "over"))[0]
    revision = folders.read(PROJECT).revision
    written = client.patch(BASE, json={"revision": revision, "files": [{
        "address": {"kind": "step", "id": "over"},
        "patches": [{"op": "add", "path": "/sweep/exceptions", "value": {"drop": {"where": {"rows": [row]}, "exclude": True}}}],
    }]})
    assert written.status_code == 200, written.text
    assert len(_runs(folders, "over")) == 4
    _duplicate(folders, client, "five")
    plan = folders.read_plan(PROJECT, revision=None).plan
    assert not [problem for problem in plan.diagnostics if problem.step == "over"]
    assert row not in _runs(folders, "over") and len(_runs(folders, "over")) == 9


def test_a_set_made_by_duplicate_run_is_edited_saved_applied_narrowed_and_inlined(studio, tmp_path):
    folders, client = studio
    train_before = _runs(folders, "train")
    (original,) = _runs(folders, "baseline").values()
    authored_model = folders.read(PROJECT).project.documents["reach-model"]

    assert _duplicate(folders, client, "baseline") == {"axis": "run", "value": "run-2"}
    assert _duplicate(folders, client, "baseline", ["run=run-2"], {"run": ["run-2"]}) == {"axis": "run", "value": "run-3"}
    copies = _runs(folders, "baseline")
    assert sorted(copies) == ["default", "run=run-2", "run=run-3"]
    assert set(copies.values()) == {original}

    _model_edit(folders, client, "baseline", "reach-model", INSERT, ["run=run-2"], {"run": ["run-2"]})
    edited = _runs(folders, "baseline")
    assert {row for row in edited if edited[row] != copies[row]} == {"run=run-2"}
    assert _runs(folders, "train") == train_before
    assert folders.read(PROJECT).project.documents["reach-model"] == authored_model

    created = _set_edit(folders, client, {"kind": "save_set", "step": "baseline", "axis": "run"})["created"]
    assert [item["id"] for item in created] == ["set"]
    assert _runs(folders, "baseline") == edited
    assert folders.read(PROJECT).project.steps["baseline"].sweep.axes["run"].optional

    revision = folders.read(PROJECT).revision
    offered = client.post(f"{BASE}/authoring/sets-offered", json={"revision": revision, "step": "other"})
    assert offered.json() == {"sets": ["set"]}
    _set_edit(folders, client, {"kind": "apply_set", "step": "other", "set": "set"})
    other = _runs(folders, "other")
    assert sorted(other) == ["set=run-2", "set=run-3"]

    field = {"op": "set_field", "address": {"composites": [], "element": {
        "kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"],
    }}, "value": 2.5}
    result = _model_edit(
        folders, client, "other", "reach-model", field, ["set=run-2"], {"set": ["run-2"]}, store="selected_readers",
    )
    project = folders.read(PROJECT).project
    assert project.documents["set-2"].base.document == "set"
    assert project.documents["set-2"].label == "Set 2"
    assert result["snapshot"]["project"]["documents"]["set-2"]["label"] == "Set 2"
    assert project.steps["other"].sweep.axes["set"].set == "set-2"
    assert project.steps["baseline"].sweep.axes["run"].set == "set"
    assert _runs(folders, "baseline") == edited
    narrowed = _runs(folders, "other")
    assert {row for row in narrowed if narrowed[row] != other[row]} == {"set=run-2"}
    assert result["snapshot"]["revision"] == folders.read(PROJECT).revision

    _set_edit(folders, client, {"kind": "inline_set", "step": "baseline", "axis": "run"})
    inlined = folders.read(PROJECT).project.steps["baseline"].sweep.axes["run"]
    assert "set" not in inlined.model_fields_set and inlined.optional
    assert _runs(folders, "baseline") == edited
    assert not any("model_attachments" in path.read_text() for path in (tmp_path / PROJECT).rglob("*.json"))


def test_a_copied_set_entry_keeps_its_originals_request_id_on_every_step_reading_the_set(studio):
    folders, client = studio
    _duplicate(folders, client, "baseline")
    _model_edit(folders, client, "baseline", "reach-model", INSERT, ["run=run-2"], {"run": ["run-2"]})
    assert _duplicate(folders, client, "baseline", ["default"]) == {"axis": "run", "value": "run-3"}
    _set_edit(folders, client, {"kind": "save_set", "step": "baseline", "axis": "run"})
    _set_edit(folders, client, {"kind": "apply_set", "step": "other", "set": "set"})
    unexcepted = _runs(folders, "other")["set=run-2"]
    revision = folders.read(PROJECT).revision
    written = client.patch(BASE, json={"revision": revision, "files": [{
        "address": {"kind": "step", "id": "other"},
        "patches": [{"op": "add", "path": "/sweep/exceptions", "value": {"slow": {
            "where": {"rows": ["set=run-2"]},
            "patches": {"settings.optimizer.learning_rate.value": {"op": "replace", "value": 0.0005}},
        }}}],
    }]})
    assert written.status_code == 200, written.text
    assert _runs(folders, "other")["set=run-2"] != unexcepted

    copy = _duplicate(folders, client, "other", ["set=run-2"], {"set": ["run-2"]}, store="set_entry")
    assert copy == {"axis": "set", "value": "run-4"}
    other, baseline = _runs(folders, "other"), _runs(folders, "baseline")
    assert other["set=run-4"] == other["set=run-2"] != other["set=run-3"]
    assert baseline["run=run-4"] == baseline["run=run-2"] != baseline["run=run-3"]
    assert sorted(baseline) == ["default", "run=run-2", "run=run-3", "run=run-4"]


def test_removing_the_last_copy_removes_the_axis(studio):
    folders, client = studio
    before = _runs(folders, "baseline")
    _duplicate(folders, client, "baseline")
    _set_edit(folders, client, {"kind": "remove_value", "step": "baseline", "axis": "run", "value": "run-2"})
    assert folders.read(PROJECT).project.steps["baseline"].sweep is None
    assert _runs(folders, "baseline") == before


def test_duplicate_run_names_match_window_and_activity_and_the_kept_run_is_selectable(studio):
    folders, client = studio

    def read():
        settled = folders.read_plan(PROJECT, revision=None)
        response = ProjectPlanRead.without_history(settled).response(include_window_map=True).model_dump(mode="json")
        return settled.plan, response

    _, before = read()
    assert next(row for row in before["rows"] if row["key"]["step"] == "train")["label"] is None
    only = next(row for row in before["window_map"]["rows"] if row["key"]["step"] == "train")
    assert only["label"] is None and only["name"] == "Train"
    assert _duplicate(folders, client, "train") == {"axis": "run", "value": "run-2"}
    axis = folders.read(PROJECT).project.steps["train"].sweep.axes["run"]
    assert axis.label is None
    plan, result = read()
    train = next(step for step in result["window_map"]["steps"] if step["step_id"] == "train")
    assert train["label"] == "Train"
    assert train["axes"][0]["name"] == "Run"
    assert [(value["id"], value["name"], value["value_label"]) for value in train["axes"][0]["values"]] == [
        ("", "Run 1", "Run 1"), ("run-2", "Run 2", "Run 2"),
    ]
    rows = [row for row in result["window_map"]["rows"] if row["key"]["step"] == "train"]
    assert [row["name"] for row in rows] == ["Run 1", "Run 2"]
    assert [(row["key"]["row"], row["label"], row["coordinates"]["run"]["axis_value"]) for row in rows] == [
        ("default", "Run 1", ""), ("run=run-2", "Run 2", "run-2"),
    ]
    activities = [_plan_run_data("a", plan, row) for row in plan.rows if row.key.step == "train"]
    assert [(item["label"], item["coordinates"]) for item in activities] == [
        ("Train · Run 1", {}), ("Train · Run 2", {}),
    ]

    raw = folders.read(PROJECT).project.model_dump(mode="json", by_alias=True, exclude_unset=True)
    evaluate = raw["steps"]["baseline"]
    evaluate["label"] = "Check reach"
    evaluate["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    _, result = read()
    assert next(step for step in result["window_map"]["steps"] if step["step_id"] == "baseline")["label"] == "Check reach"
    assert [
        row["label"] for row in result["window_map"]["rows"] if row["key"]["step"] == "baseline"
    ] == ["Run 1", "Run 2"]

    evaluate["inputs"]["subject"]["where"] = {"clauses": [{"run": [{"id": "", "label": "Run 1"}]}]}
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    assert [row.label for row in _rows(folders, "baseline").values()] == ["Run 1"]

    raw["steps"]["train"]["sweep"]["axes"]["mode"] = {"values": {"unset": {"value": None}}}
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    plan, _ = read()
    kept = next(row for row in plan.rows if row.key.step == "train" and "run" in row.kept_axes)
    assert _plan_run_data("a", plan, kept)["coordinates"] == {"mode": None}


def test_set_entry_task_edits_reach_only_selected_sweep_and_trial_rows(studio):
    folders, client = studio
    entry = _duplicate(folders, client, "other", ["default"])["value"]
    _set_edit(folders, client, {"kind": "save_set", "step": "other", "axis": "run"})
    variable = {
        "label": "Onset", "type": {"base": "real", "dimensions": {"time": 1}},
        "value": "0.03 s",
    }
    _set_edit(folders, client, {
        "kind": "set_entry_task", "step": "other", "axis": "run", "entry": entry, "task_variables": {"onset": variable},
    })

    def selected(row, change=None):
        revision = folders.read(PROJECT).revision
        response = client.post(f"{BASE}/authoring/trials", json={
            "revision": revision, "run": {"variant": "default", "step": "other", "row": row},
        } | ({"change": change} if change is not None else {}))
        assert response.status_code == 200, response.text
        return response.json()

    def set_expression(row, id, text):
        revision = folders.read(PROJECT).revision
        edited = selected(row, {
            "kind": "expression", "path": f"/task/variables/{id}/value", "edit": {"kind": "text", "text": text},
        })
        assert not edited.get("store_choices") and edited["files"], edited
        response = client.patch(BASE, json={"revision": revision, "files": edited["files"]})
        assert response.status_code == 200, response.text

    field = folders.read(PROJECT).project.steps["other"].sweep.axes["run"]
    saved_entry = folders.read(PROJECT).project.documents[field.set].payload["entries"][entry]
    origin = {
        "step": "other", "axis": "run", "set": field.set, "entry": entry, "variable": "onset",
        "label": saved_entry["label"], "member_count": None,
    }
    for row in _rows(folders, "other"):
        read = selected(row)
        on_entry = row == f"run={entry}"
        assert any(item["id"] == "onset" for item in read["variables"]) == on_entry
        assert ("onset" in read["task"]["variables"]) == on_entry
        assert [item["set_entry"] for item in read["variables"] if "set_entry" in item] == (
            [origin] if row == f"run={entry}" else []
        )
    set_expression(f"run={entry}", "onset", "0.04 s")
    assert selected(f"run={entry}")["task"]["variables"]["onset"]["value"] == "0.04 s"
    _set_edit(folders, client, {"kind": "set_to_field", "step": "other", "axis": "run"})
    read = selected("default")
    (projected,) = [item for item in read["variables"] if item["name"] == "Onset"]
    assert projected["set_entry"] == origin
    scoped = projected["id"]
    assert read["task"]["variables"][scoped]["label"] == "Onset"
    set_expression("default", scoped, "0.07 s")
    field = folders.read(PROJECT).project.steps["other"].set_fields["run"]
    project = folders.read(PROJECT).project
    source = project.documents[field.axis.set].payload["entries"][entry]
    assert set(source["task_variables"]) == {"onset"}
    assert source["task_variables"]["onset"]["value"] == "0.07 s"


def test_same_named_trial_set_variables_keep_their_entry_origins(tmp_path):
    from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID

    raw = document_project(authored_documents())
    fields = raw["steps"]["train"]["set_fields"] = {}
    for axis, value in (("reach", 1.0), ("hold", 2.0)):
        bank = f"{axis}-bank"
        fields[axis] = {"axis": {"set": bank}, "sampling": {"kind": "cooccurring"}}
        raw["documents"][bank] = {
            "label": "Document",
            "schema": SET_DOCUMENT_SCHEMA_ID,
            "payload": {"entries": {"shift": {"label": "Shift", "task_variables": {"amount": {
                "label": "Amount", "type": {"base": "real"},
                "value": value,
            }}}}},
        }
    raw["documents"]["reach-bank"]["payload"]["entries"]["shift"]["task_variables"]["other"] = {
        "label": "Other", "type": {"base": "real"}, "value": "amount + 3",
    }

    with TestClient(create_app(projects_dir=tmp_path)) as client:
        folders = client.app.state.project_folders
        save_project(folders.root / PROJECT, Project.model_validate(raw))
        reviewed = folders.read_plan(PROJECT, revision=None)
        (row,) = reviewed.plan.rows
        assert not row.problems, row.problems
        body = {"revision": reviewed.revision, "run": {"variant": "default", "step": "train", "row": "default"}}
        response = client.post(f"{BASE}/authoring/trials", json=body)
        assert response.status_code == 200, response.text
        variables = {
            (origin["axis"], origin["variable"]): item
            for item in response.json()["variables"] if (origin := item.get("set_entry")) is not None
        }
        assert set(variables) == {("reach", "amount"), ("hold", "amount"), ("reach", "other")}
        reach, hold = (variables[axis, "amount"] for axis in ("reach", "hold"))
        assert reach["id"] != hold["id"]
        for axis, item in (("reach", reach), ("hold", hold)):
            assert item["name"] == "Amount"
            assert item["set_entry"] == {
                "step": "train", "axis": axis, "set": f"{axis}-bank", "entry": "shift", "variable": "amount",
                "label": "Shift", "member_count": None,
            }
        response = client.post(f"{BASE}/authoring/trials", json=body | {"change": {
            "kind": "expression", "path": f"/task/variables/{hold['id']}/value", "edit": {"kind": "text", "text": "4"},
        }})
        assert response.status_code == 200, response.text
        prepared = response.json()
        assert not prepared.get("store_choices") and prepared["files"], prepared
        written = client.patch(BASE, json={"revision": reviewed.revision, "files": prepared["files"]})
        assert written.status_code == 200, written.text
        stored = folders.read(PROJECT).project.documents
        for bank, value in (("reach-bank", 1.0), ("hold-bank", 4)):
            amount = stored[bank].payload["entries"]["shift"]["task_variables"]["amount"]
            assert amount["label"] == "Amount" and amount["value"] == value
        revision = written.json()["revision"]
        weight = client.post(f"{BASE}/authoring/trials", json=body | {"revision": revision, "change": {
            "kind": "expression", "path": "/objective/terms/effort/weight",
            "edit": {"kind": "text", "text": "set.hold.shift.amount"},
        }})
        assert weight.status_code == 200, weight.text
        shown = weight.json()
        assert not shown["problems"] and shown["files"], shown
        field = next(field for field in shown["fields"] if field["path"] == "/objective/terms/effort/weight")
        hints = shown["sites"][field["site"]]["names"]
        hint = next(name for name in hints if name["id"] == hold["id"])
        assert hint["set_entry"] == {key: hold["set_entry"][key] for key in (
            "step", "axis", "set", "entry", "variable",
        )}
        assert hint["name"] == "set.hold.shift.amount"
        saved = client.patch(BASE, json={"revision": revision, "files": shown["files"]})
        assert saved.status_code == 200, saved.text
        objective = folders.read(PROJECT).project.documents["objective"].payload
        assert objective["terms"]["effort"]["weight"] == "set.hold.shift.amount"
        other = variables["reach", "other"]
        assert other["name"] == "Other"
        revision = saved.json()["revision"]
        own = client.post(f"{BASE}/authoring/trials", json=body | {"revision": revision, "change": {
            "kind": "expression", "path": f"/task/variables/{other['id']}/value",
            "edit": {"kind": "text", "text": "Amount + 4"},
        }})
        assert own.status_code == 200, own.text
        shown = own.json()
        assert not shown["problems"] and shown["files"], shown
        saved = client.patch(BASE, json={"revision": revision, "files": shown["files"]})
        assert saved.status_code == 200, saved.text
        entry = folders.read(PROJECT).project.documents["reach-bank"].payload["entries"]["shift"]
        assert entry["task_variables"]["other"]["value"] == "amount + 4"


def test_a_set_sweep_adds_variables_to_an_evaluates_inherited_task(tmp_path):
    from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID

    raw = document_project(authored_documents(), evaluation=True)
    variable = {
        "label": "Onset", "type": {"base": "real", "dimensions": {"time": 1}},
        "value": "0.03 s",
    }
    raw["documents"]["entry-set"] = {
        "label": "Entry set",
        "schema": SET_DOCUMENT_SCHEMA_ID,
        "payload": {"entries": {
            "ordinary": {"label": "Ordinary"}, "pulse": {"label": "Pulse", "task_variables": {"onset": variable}},
        }},
    }
    raw["steps"]["baseline"]["sweep"] = {"axes": {"window": {"set": "entry-set"}}}
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        folders = client.app.state.project_folders
        save_project(folders.root / PROJECT, Project.model_validate(raw))
        before = _runs(folders, "baseline")
        assert set(before) == {"window=ordinary", "window=pulse"}
        revision = folders.read(PROJECT).revision

        def author(row, change=None):
            body = {"revision": revision, "run": {"variant": "default", "step": "baseline", "row": row}}
            if change is not None:
                body["change"] = change
            response = client.post(f"{BASE}/authoring/trials", json=body)
            assert response.status_code == 200, response.text
            return response.json()

        for row in before:
            read = author(row)
            on_entry = row == "window=pulse"
            assert any(item["id"] == "onset" for item in read["variables"]) == on_entry
            assert ("onset" in read["task"]["variables"]) == on_entry
        edit = author("window=pulse", {
            "kind": "expression", "path": "/task/variables/onset/value", "edit": {"kind": "text", "text": "0.04 s"},
        })
        assert edit["files"] and not edit.get("store_choices"), edit
        saved = client.patch(BASE, json={"revision": revision, "files": edit["files"]})
        assert saved.status_code == 200, saved.text
        after = _runs(folders, "baseline")
        assert after["window=ordinary"] == before["window=ordinary"]
        assert after["window=pulse"] != before["window=pulse"]


@pytest.mark.parametrize("policy", [{}, {"inherit_rows": False}], ids=["last-axis", "keep-row-policy"])
def test_to_field_moves_the_set_into_one_train_and_to_sweep_restores_it(studio, policy):
    folders, client = studio
    train_before = _runs(folders, "train")
    for _ in range(3):
        _duplicate(folders, client, "other", ["default"])
    _set_edit(folders, client, {"kind": "save_set", "step": "other", "axis": "run"})
    if policy:
        reply = client.patch(BASE, json={
            "revision": folders.read(PROJECT).revision,
            "files": [{
                "address": {"kind": "step", "id": "other"},
                "patches": [{"op": "add", "path": f"/sweep/{key}", "value": value}
                            for key, value in policy.items()],
            }],
        })
        assert reply.status_code == 200, reply.text
    before = folders.read(PROJECT).project.steps["other"].sweep.axes["run"]
    sweep = _runs(folders, "other")
    assert len(sweep) == 4

    _set_edit(folders, client, {"kind": "set_to_field", "step": "other", "axis": "run"})
    after = _runs(folders, "other")
    assert list(after) == ["default"], folders.read_plan(PROJECT, revision=None).plan.diagnostics
    stored = json.loads((folders.root / PROJECT / "steps" / "other.json").read_bytes())
    if policy:
        assert stored["sweep"] == policy
    else:
        assert "sweep" not in stored
        project = folders.read(PROJECT).project
        steps = project.steps | {"other": project.steps["other"].model_copy(update={"sweep": Sweep()})}
        explicit_empty = compile_project(project.model_copy(update={"steps": steps}), application_registries())
        assert after == {run.key.row: run.request_id for run in explicit_empty.runs if run.key.step == "other"}
    revision = folders.read(PROJECT).revision
    reply = client.post(f"{BASE}/authoring/trials", json={
        "revision": revision, "run": {"variant": "default", "step": "other", "row": "default"},
    })
    assert reply.status_code == 200, reply.text
    (field,) = reply.json()["set_fields"]
    assert field["axis"] == "run" and field["set"] == before.set
    assert field["condition"] is None
    assert next(item for item in reply.json()["fields"] if item["path"] == "/set_fields/run/condition")["text"] == ""
    assert field["entries"][0]["entry"] is None
    assert all(item["weight"] == 1 for item in field["entries"])
    assert _runs(folders, "train") == train_before

    _set_edit(folders, client, {"kind": "set_to_sweep", "step": "other", "axis": "run"})
    assert _runs(folders, "other") == sweep
    assert not folders.read(PROJECT).project.steps["other"].set_fields


@pytest.mark.parametrize(("subject", "sampling"), [
    ("checkpoint", "weighted"), ("checkpoint", "listed"), ("initial", "weighted"),
])
def test_evaluate_set_fields_use_the_subject_task_and_plan_one_run(tmp_path, subject, sampling):
    raw = document_project(authored_documents(), evaluation=True)
    if subject == "initial":
        train = raw["steps"]["train"]["base"]["inline"]["trial_documents"]
        step = raw["steps"]["baseline"]
        step["inputs"] = {
            "subject": {"kind": "initial_model", "source": train["model"]},
            "task": {"kind": "task", "source": train["task"]},
        }
        step["base"]["inline"]["params"]["input_bindings"] = train["input_bindings"]
    raw["documents"]["loads"] = {
        "label": "Loads",
        "schema": "feedbax.set_document.v2",
        "payload": {"entries": {"pulse": {"label": "Pulse", "differences": {
            "/interior/wires/effector-wire/attachments": {"value": {"pulse": {
                "kind": "intervention", "operation": "Add",
                "operands": {"value": {"kind": "value", "value": "[2, 0]"}},
                "window": {"spans": [{
                    "kind": "interval",
                    "start": {"anchor": {"kind": "epoch", "edge": "start", "epoch": "move"}},
                    "end": {"offset": "2 st"},
                }]},
            }}},
        }}}},
    }
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        folders = client.app.state.project_folders
        if sampling == "listed":
            raw["steps"]["baseline"]["set_fields"] = {
                "loads": {"axis": {"set": "loads"}, "sampling": {"kind": "listed"}},
            }
        save_project(folders.root / PROJECT, Project.model_validate(raw))
        if sampling == "weighted":
            applied = _set_edit(folders, client, {"kind": "apply_set", "step": "baseline", "set": "loads"})
            assert not applied.get("problems"), applied
            assert list(_runs(folders, "baseline")) == ["loads=pulse"]
            _set_edit(folders, client, {"kind": "set_to_field", "step": "baseline", "axis": "loads"})
            _set_edit(folders, client, {
                "kind": "set_field_weight", "step": "baseline", "axis": "loads", "entry": None, "weight": 0,
            })
        revision = folders.read(PROJECT).revision
        key = {"variant": "default", "step": "baseline", "row": "default"}
        plan = folders.read_plan(PROJECT, revision=revision).plan
        assert not plan.diagnostics, plan.diagnostics
        (row,) = [item for item in plan.runs if item.key.step == "baseline"]
        assert not row.problems and "loads" in row.document_uses, row.problems
        reply = client.post(f"{BASE}/authoring/trials", json={"revision": revision, "run": key})
        assert reply.status_code == 200, reply.text
        projected = reply.json()
        (field,) = projected["set_fields"]
        assert field["sampling"]["kind"] == sampling and not projected["problems"], projected["problems"]
        effective = {item["entry"]: item["weight"] for item in field["entries"]}
        assert effective == ({None: 0, "pulse": 1} if sampling == "weighted" else {"pulse": None})
        if sampling == "weighted":
            assert field["entries"][0]["entry"] is None
            change = {"kind": "expression", "path": "/set_fields/loads/condition",
                      "edit": {"kind": "text", "text": "catch"}}
            edit = client.post(f"{BASE}/authoring/trials", json={"revision": revision, "run": key, "change": change})
            assert edit.status_code == 200, edit.text
            body = edit.json()
            assert body["files"] and not body["problems"], body["problems"]
            applied = client.patch(BASE, json={"revision": revision, "files": body["files"]})
            assert applied.status_code == 200, applied.text
            assert folders.read(PROJECT).project.steps["baseline"].set_fields["loads"].condition.reference == "catch"


def test_trial_expression_edits_and_removes_a_saved_set_condition(tmp_path):
    raw = document_project(authored_documents())
    raw["documents"]["task"]["payload"]["variables"]["is_catch"] = {
        "label": "is_catch", "type": {"base": "boolean"},
        "value": False,
    }
    raw["documents"]["loads"] = {
        "label": "Loads", "schema": "feedbax.set_document.v2", "payload": {"entries": {"heavy": {"label": "Heavy"}}},
    }
    raw["steps"]["train"]["set_fields"] = {
        "load": {"axis": {"set": "loads"}, "sampling": {"kind": "weighted"}},
        "listed": {
            "axis": {"set": "loads"}, "sampling": {"kind": "listed"},
            "condition": True,
        },
    }
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    run = {"variant": "default", "step": "train", "row": "default"}
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        def author(axis, edit=None, *, save=False):
            path = f"/set_fields/{axis}/condition"
            revision = folders.read(PROJECT).revision
            request = {"run": run, "revision": revision}
            if edit is not None:
                request["change"] = {"kind": "expression", "path": path, "edit": edit}
            response = client.post(f"{BASE}/authoring/trials", json=request)
            assert response.status_code == 200, response.text
            payload = response.json()
            if save:
                (file,) = payload["files"]
                assert file["address"] == {"kind": "step", "id": "train"}
                assert [patch["path"] for patch in file["patches"]] == [path]
                written = client.patch(BASE, json={"revision": revision, "files": payload["files"]})
                assert written.status_code == 200, written.text
            return payload, next(item for item in payload["fields"] if item["path"] == path)

        view, blank = author("load")
        site = view["sites"][blank["site"]]
        assert blank["text"] == "" and site["expected"]["base"] == "boolean"
        assert "is_catch" in {name["id"] for name in site["names"]}
        _, listed = author("listed")
        assert "Weighted or Co-occurring" in listed["problems"][0]["reason"]
        assert listed["problems"][0]["span"] == {"start": 0, "end": 4}
        author("listed", {"kind": "text", "text": ""}, save=True)
        assert _runs(folders, "train")

        for rejected in ({"kind": "to_list"}, {"kind": "name_value", "value_id": "one", "label": "One"}):
            payload, _ = author("load", rejected)
            assert not payload["files"]
            assert any(problem["path"] == ["set_fields", "load", "condition"] for problem in payload["problems"])
        _, unknown = author("load", {"kind": "text", "text": "not missing"}, save=True)
        assert unknown["problems"][0]["span"] == {"start": 4, "end": 11}
        _, wrong_type = author("load", {"kind": "text", "text": "7"}, save=True)
        assert "Expected boolean" in wrong_type["problems"][0]["reason"]
        assert wrong_type["problems"][0]["span"] == {"start": 0, "end": 1}
        _, valid = author("load", {"kind": "text", "text": "not is_catch"}, save=True)
        assert not valid["problems"] and valid["text"] == "not is_catch"
        view, field = author("load")
        assert not view["sites"][field["site"]]["parts"]
        menu = client.post(f"{BASE}/authoring/trials/expression-menu", json={
            "revision": view["revision"], "run": run, "view": view["view"],
            "field": field["path"], "part": ["args", 0],
        })
        assert menu.status_code == 200, menu.text
        assert menu.json()["names"] == ["catch", "is_catch"]
        saved = folders.read(PROJECT).project.steps["train"].set_fields["load"]
        assert saved.condition.args[0].reference == "is_catch"
        assert saved.model_dump(mode="json")["condition"] == "not is_catch"
        assert _runs(folders, "train")

        _, cleared = author("load", {"kind": "text", "text": " "}, save=True)
        assert cleared["text"] == ""
        assert folders.read(PROJECT).project.steps["train"].set_fields["load"].condition is None


@pytest.mark.parametrize(("sampling", "edits", "weights", "variants"), [
    (
        {"kind": "weighted", "weights": {"nominal": 3}},
        [{"entry": "heavy", "weight": 2}, {"entry": None, "weight": 0}],
        {None: 0, "heavy": 2, "nominal": 3},
        True,
    ),
    (
        {"kind": "cooccurring", "weights": {"heavy": {"off": 3}, "nominal": {"on": 4}}},
        [{"entry": "heavy", "part": "on", "weight": 2}],
        {"heavy": {"on": 2, "off": 3}, "nominal": {"on": 4, "off": 1}},
        False,
    ),
])
def test_set_field_weight_changes_only_the_named_part_of_the_selected_train(tmp_path, sampling, edits, weights, variants):
    raw = document_project(authored_documents())
    raw["documents"]["loads"] = {
        "label": "Loads",
        "schema": "feedbax.set_document.v2", "payload": {"entries": {"heavy": {"label": "Heavy"}, "nominal": {"label": "Nominal"}}},
    }
    raw["steps"]["train"]["set_fields"] = {"load": {"axis": {"set": "loads"}, "sampling": sampling}}
    raw["steps"]["other"] = deepcopy(raw["steps"]["train"])
    if variants:
        raw["sweep"] = {"rows": {"base": {}, "compare": {"from": "base"}}}
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    before = folders.read(PROJECT)
    train, other = (_runs(folders, step) for step in ("train", "other"))
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        run = {"variant": "base" if variants else "default", "step": "train", "row": "default"}
        original = client.post(f"{BASE}/authoring/trials", json={"revision": before.revision, "run": run})
        assert original.status_code == 200, original.text
        (field,) = original.json()["set_fields"]
        effective = {item["entry"]: item["weight"] for item in field["entries"]}
        if sampling["kind"] == "weighted":
            assert effective == {None: 1, "heavy": 1, "nominal": 3}
        else:
            assert effective == {"heavy": {"on": 1, "off": 3}, "nominal": {"on": 4, "off": 1}}
        stored = json.loads((tmp_path / PROJECT / "steps" / "train.json").read_bytes())
        assert stored["set_fields"]["load"]["sampling"] == sampling

        for edit in edits:
            result = _set_edit(folders, client, {
                "kind": "set_field_weight", "step": "train", "axis": "load", **edit,
            }, store="whole_step" if variants else None)
            assert [file["address"] for file in result["files"]] == [{"kind": "step", "id": "train"}]
        saved = folders.read(PROJECT)
        reply = client.post(f"{BASE}/authoring/trials", json={
            "revision": saved.revision, "run": run,
        })
        assert reply.status_code == 200, reply.text
        (field,) = reply.json()["set_fields"]
        assert {item["entry"]: item["weight"] for item in field["entries"]} == weights

    assert saved.project.documents["loads"] == before.project.documents["loads"]
    assert saved.project.steps["other"] == before.project.steps["other"]
    assert _runs(folders, "train") != train
    assert _runs(folders, "other") == other


def test_a_sampling_change_keeps_each_entrys_chance_and_remove_leaves_a_plain_step(tmp_path):
    """Catches a sampling change that discards the chances it could carry, leaves weights of the old kind behind or
    makes the step unplannable, and a Remove that leaves the Set's weights or condition on the step."""
    raw = document_project(authored_documents())
    raw["documents"]["loads"] = {
        "label": "Loads",
        "schema": "feedbax.set_document.v2", "payload": {"entries": {"heavy": {"label": "Heavy"}, "nominal": {"label": "Nominal"}}},
    }
    raw["steps"]["train"]["set_fields"] = {"load": {
        "axis": {"set": "loads"}, "sampling": {"kind": "weighted", "weights": {"heavy": 3}}, "condition": "1 > 0",
    }}
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    run = {"variant": "default", "step": "train", "row": "default"}

    with TestClient(create_app(projects_dir=tmp_path)) as client:
        def chances():
            reply = client.post(f"{BASE}/authoring/trials", json={"revision": folders.read(PROJECT).revision, "run": run})
            assert reply.status_code == 200, reply.text
            assert not reply.json()["problems"], reply.json()["problems"]
            fields = reply.json().get("set_fields", [])
            return {item["entry"]: item.get("chance") for field in fields for item in field["entries"]} if fields else None

        def sample(kind):
            _set_edit(folders, client, {"kind": "set_field_sampling", "step": "train", "axis": "load", "sampling": kind})
            assert not _rows(folders, "train")["default"].problems

        assert chances() == pytest.approx({None: 0.2, "heavy": 0.6, "nominal": 0.2})
        sample("cooccurring")
        assert chances() == pytest.approx({"heavy": 0.6, "nominal": 0.2})
        sample("weighted")
        assert chances() == pytest.approx({None: 0.2, "heavy": 0.6, "nominal": 0.2})
        refused = client.post(f"{BASE}/authoring/sets", json={"revision": folders.read(PROJECT).revision, "command": {
            "kind": "set_field_sampling", "step": "train", "axis": "load", "sampling": "listed"}})
        assert refused.status_code != 200
        cleared = client.patch(BASE, json={"revision": folders.read(PROJECT).revision, "files": [{
            "address": {"kind": "step", "id": "train"}, "patches": [{"op": "remove", "path": "/set_fields/load/condition"}],
        }]})
        assert cleared.status_code == 200, cleared.text
        sample("listed")
        assert chances() == {"heavy": None, "nominal": None}
        assert folders.read(PROJECT).project.steps["train"].set_fields["load"].sampling.model_dump() == {"kind": "listed"}

        _set_edit(folders, client, {"kind": "remove_set_field", "step": "train", "axis": "load"})
        assert chances() is None
    stored = json.loads((tmp_path / PROJECT / "steps" / "train.json").read_bytes())
    assert "load" not in stored.get("set_fields", {})
    assert not _rows(folders, "train")["default"].problems


def test_set_field_edits_on_a_derived_step_store_its_changes_to_the_base_steps_fields(tmp_path):
    """Catches an edit of an inherited Set use that is refused, lands on the base step, or restates the base's
    fields on the derived step."""
    raw = document_project(authored_documents())
    raw["documents"]["loads"] = {
        "label": "Loads",
        "schema": "feedbax.set_document.v2", "payload": {"entries": {"heavy": {"label": "Heavy"}, "nominal": {"label": "Nominal"}}},
    }
    field = {"axis": {"set": "loads"}, "sampling": {"kind": "weighted", "weights": {"heavy": 3}}}
    raw["steps"]["train"]["set_fields"] = {"load": field}
    raw["steps"]["derived"] = {"kind": "train", "label": "Derived", "base": {"step": "train"}}
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    train = _runs(folders, "train")
    assert _runs(folders, "derived") == train

    def stored(step):
        return json.loads((tmp_path / PROJECT / "steps" / f"{step}.json").read_bytes()).get("set_fields")

    with TestClient(create_app(projects_dir=tmp_path)) as client:
        _set_edit(folders, client, {"kind": "set_field_weight", "step": "derived", "axis": "load", "entry": "nominal", "weight": 2})
        assert stored("derived") == {"load": {
            "axis": {"set": "loads"}, "sampling": {"kind": "weighted", "weights": {"heavy": 3, "nominal": 2}},
        }}
        assert _runs(folders, "derived") != train
        _set_edit(folders, client, {"kind": "remove_set_field", "step": "derived", "axis": "load"})
        assert stored("derived") == {"load": None}
    assert stored("train") == {"load": field}
    assert _runs(folders, "train") == train
    (row,) = _rows(folders, "derived").values()
    assert not row.problems and row.request_id not in train.values()


def test_required_set_can_be_emptied_and_repaired(tmp_path):
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["draft"] = {
        "label": "Draft", "schema": "feedbax.set_document.v2", "payload": {
            "entries": {"one": {"label": "One"}, "two": {"label": "Two"}},
        },
    }
    raw["steps"]["train"]["sweep"] = {"axes": {"draft": {"set": "draft"}}}
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        before = _runs(folders, "train")
        remove = {"kind": "remove_value", "step": "train", "axis": "draft"}
        removed = _set_edit(folders, client, remove | {"value": "one"})
        assert [file["address"] for file in removed["files"]] == [{"kind": "document", "id": "draft"}]
        assert _runs(folders, "train") == {"draft=two": before["draft=two"]}
        emptied = _set_edit(folders, client, remove | {"value": "two"})
        assert emptied["files"] and emptied["problems"][0]["address"] == "documents/draft.json"
        assert emptied["problems"][0]["authored_path"] == "/payload/entries"
        snapshot = folders.read(PROJECT)
        assert snapshot.project.documents["draft"].payload["entries"] == {}
        assert snapshot.project.steps["train"].sweep.axes["draft"].set == "draft"
        assert any(problem.authored_path == "/payload/entries"
                   for problem in folders.read_plan(PROJECT, revision=None).plan.diagnostics)
        repaired = _set_edit(folders, client, {"kind": "add_set_entry", "step": "train", "axis": "draft"})
        assert repaired["files"] and not repaired["problems"] and _runs(folders, "train")
        entry, = folders.read(PROJECT).project.documents["draft"].payload["entries"].values()
        assert entry["label"] == "Run 2"


def test_removing_a_shared_set_entry_can_keep_the_other_reader(tmp_path):
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["draft"] = {
        "label": "Draft", "schema": "feedbax.set_document.v2", "payload": {
            "entries": {"one": {"label": "One"}, "two": {"label": "Two"}},
        },
    }
    raw["steps"]["train"]["sweep"] = {"axes": {"draft": {"set": "draft", "label": "Draft"}}}
    raw["steps"]["other"] = deepcopy(raw["steps"]["train"])
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        before = {step: _runs(folders, step) for step in ("train", "other")}
        command = {"kind": "remove_value", "step": "train", "axis": "draft", "value": "one"}
        response = client.post(f"{BASE}/authoring/sets", json={
            "revision": folders.read(PROJECT).revision, "command": command,
        })
        assert response.status_code == 200, response.text
        choices = {item["kind"]: item["runs"] for item in response.json()["store_choices"]}
        assert {item["step"] for item in choices["set_entry"]} == {"train", "other"}
        assert choices["selected_readers"] == [{"variant": "default", "step": "train", "row": "draft=one"}]
        _set_edit(folders, client, command, store="selected_readers")
        assert _runs(folders, "train") == {"draft=two": before["train"]["draft=two"]}
        assert _runs(folders, "other") == before["other"]


def test_applying_an_inapplicable_set_stores_the_reference_and_marks_the_difference(tmp_path):
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    pointer = "/interior/components/removed/fields/mass"
    raw["documents"]["draft"] = {"label": "Draft", "schema": "feedbax.set_document.v2", "payload": {
        "entries": {"heavy": {"label": "Heavy", "differences": {pointer: {"value": 2.0}}}},
    }}
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        applied = _set_edit(folders, client, {"kind": "apply_set", "step": "train", "set": "draft"})
        assert applied["files"] and applied["problems"][0]["address"] == "documents/draft.json"
        assert applied["problems"][0]["authored_path"].startswith("/payload/entries/heavy/differences/")
        assert folders.read(PROJECT).project.steps["train"].sweep.axes["draft"].set == "draft"
        plan = folders.read_plan(PROJECT, revision=None).plan
        assert any(problem.document == "draft" and pointer in problem.detail for problem in plan.diagnostics)

        inlined = _set_edit(folders, client, {"kind": "inline_set", "step": "train", "axis": "draft"})
        assert inlined["files"] and inlined["problems"][0]["address"] == "steps/train.json"
        path = inlined["problems"][0]["authored_path"]
        assert path.startswith("/sweep/axes/draft/values/heavy/patches/")
        assert any(problem.authored_path.startswith(path) for problem in folders.read_plan(PROJECT, revision=None).plan.diagnostics
                   if problem.authored_path is not None)


def test_copies_that_differ_in_training_settings_save_as_a_set_that_trains_the_same_runs(studio):
    """Catches Save Set refusing copies that differ in a Train's settings, a Set whose entries train other requests
    than the copies did, or a Set of training changes used in trials without a Problem on that use."""
    folders, client = studio
    copies = _runs(folders, "five")
    _set_edit(folders, client, {"kind": "save_set", "step": "five", "axis": "rate"})
    project = folders.read(PROJECT).project
    assert project.steps["five"].sweep.axes["rate"].set == "set"
    entries = project.documents["set"].payload["entries"]
    assert {key: entry["training"] for key, entry in entries.items()} == {
        f"r{index}": {"/settings/optimizer/learning_rate/value": {"value": index / 1000}} for index in range(1, 6)
    }
    assert _runs(folders, "five") == copies

    _set_edit(folders, client, {"kind": "apply_set", "step": "train", "set": "set"})
    assert sorted(_runs(folders, "train").values()) == sorted(copies.values())

    revision = folders.read(PROJECT).revision
    refused = client.post(f"{BASE}/authoring/sets", json={"revision": revision, "command": {
        "kind": "apply_set", "step": "other", "set": "set", "use": "in_trials",
    }})
    assert refused.status_code == 422
    written = client.patch(BASE, json={"revision": revision, "files": [{
        "address": {"kind": "step", "id": "other"},
        "patches": [{"op": "add", "path": "/set_fields", "value": {
            "rates": {"axis": {"set": "set"}, "sampling": {"kind": "weighted"}},
        }}],
    }]})
    assert written.status_code == 200, written.text
    plan = folders.read_plan(PROJECT, revision=None).plan
    problems = [problem for problem in plan.diagnostics if problem.step == "other"] + [
        problem for row in plan.rows if row.key.step == "other" for problem in row.problems
    ]
    assert len(problems) == 1, problems


def test_the_set_view_names_a_changed_training_setting_by_its_label(studio):
    """Catches a change of training shown by its stored key, a tagged class by its tag, or not shown at all."""
    folders, client = studio
    _set_edit(folders, client, {"kind": "save_set", "step": "five", "axis": "rate"})
    revision = folders.read(PROJECT).revision
    written = client.patch(BASE, json={"revision": revision, "files": [{
        "address": {"kind": "document", "id": "set"},
        "patches": [{"op": "replace", "path": "/payload/entries/r1/training", "value": {
            "/settings/optimizer": {"value": {"type": "adamw"}},
        }}],
    }]})
    assert written.status_code == 200, written.text
    view = client.post(f"{BASE}/authoring/set-view", json={
        "revision": folders.read(PROJECT).revision, "step": "five", "set": "set",
    })
    assert view.status_code == 200, view.text
    changes = {entry["key"]: entry["changes"] for entry in view.json()["entries"]}
    rate, = changes["r2"]
    assert rate["value"] == "0.002" and rate["between_runs"] and "address" not in rate
    optimizer, = changes["r1"]
    assert optimizer["value"] not in (None, "adamw")
    for change in (rate, optimizer):
        assert not {"optimizer", "learning_rate", "value"} & set(change["name"].split(" › "))


_MASS = "/interior/components/plant/fields/mass"


def _set_document(pointer: str) -> dict:
    return {"label": "Masses", "schema": "feedbax.set_document.v2", "payload": {
        "entries": {"light": {"label": "Light", "differences": {pointer: {"value": 0.5}}}},
    }}


def _loaded(model: str) -> dict:
    """A Loaded Model of ``model``; nothing here reads its weights."""
    from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID

    digest = {"sha256": "a" * 64, "size_bytes": 1}
    return {"label": f"Loaded {model}", "schema": LOADED_MODEL_SCHEMA_ID, "payload": {
        "model": {"document": model}, "model_revision": digest, "weights": digest, "encoding_sha256": "c" * 64,
    }}


def _loaded_project(*subjects: str) -> dict:
    """Loaded Models of ``point-mass`` (``a``, ``b``) and of ``heavy`` (``h``), Sets that fit and do not fit the point
    mass, an Evaluate ``single`` of ``a``, and an Evaluate ``listed`` of ``subjects`` with an axis over them."""
    from tests.support.document_subjects import _evaluate, _project

    def loaded(name):
        return {"kind": "loaded_model", "source": {"document": name}}

    raw = _project(
        single=_evaluate(loaded("a")),
        listed=_evaluate([loaded(name) for name in subjects], {"axes": {"model": {"input": "subject"}}}),
    )
    raw["documents"] |= {
        "a": _loaded("point-mass"), "b": _loaded("point-mass"), "h": _loaded("heavy"),
        "masses": _set_document(_MASS), "misfit": _set_document("/interior/components/absent/fields/mass"),
    }
    return raw


def _sets_reading(folders, client, step):
    """The Sets offered to ``step``, the Set view of ``masses`` on it, and Use Set of ``masses`` across its runs."""
    revision = folders.read(PROJECT).revision
    offered = client.post(f"{BASE}/authoring/sets-offered", json={"revision": revision, "step": step})
    assert offered.status_code == 200, offered.text
    view = client.post(f"{BASE}/authoring/set-view", json={"revision": revision, "step": step, "set": "masses"})
    assert view.status_code == 200, view.text
    reply = client.post(f"{BASE}/authoring/sets", json={
        "revision": revision, "command": {"kind": "apply_set", "step": step, "set": "masses"},
    })
    assert reply.status_code == 200, reply.text
    return offered.json()["sets"], [entry["label"] for entry in view.json()["entries"]], reply.json()["problems"]


def test_a_set_applies_to_listed_loaded_models_that_read_one_model(tmp_path):
    """Catches a list of Loaded Models of one Model that the Set view, Use Set or the offered Sets treat as reading
    no Model, or as reading another than its single-subject step."""
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(_loaded_project("a", "b")))
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        single = _sets_reading(folders, client, "single")
        listed = _sets_reading(folders, client, "listed")
    assert single == listed == (["masses"], ["Light"], [])


def test_a_set_on_listed_train_steps_of_one_model_applies_as_on_one(studio):
    """Catches a list of Train steps of one Model whose Set uses refuse, or offer other Sets than one Train step."""
    folders, client = studio
    raw = _raw()
    raw["documents"]["masses"] = _set_document(_MASS)
    raw["documents"]["misfit"] = _set_document("/interior/components/absent/fields/mass")
    both = deepcopy(raw["steps"]["baseline"])
    both["inputs"]["subject"] = [{"step": "train", "checkpoint": "last"}, {"step": "other", "checkpoint": "last"}]
    both["sweep"] = {"axes": {"model": {"input": "subject"}}}
    raw["steps"]["both"] = both
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    assert _sets_reading(folders, client, "baseline") == _sets_reading(folders, client, "both") == (
        ["masses"], ["Light"], [],
    )


def test_listed_models_that_differ_refuse_the_use_of_a_set_once(tmp_path):
    """Catches a Set used by an Evaluate whose members read different Models planned without a Problem, refused in
    more than one place, or still refused once the step names its own Model."""
    from feedbax.contracts.project_resolution import ResolutionCode

    raw = _loaded_project("a", "h")
    raw["steps"]["listed"]["set_fields"] = {"masses": {"axis": {"set": "masses"}, "sampling": {"kind": "listed"}}}
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))

    def problems():
        plan = folders.read_plan(PROJECT, revision=None).plan
        return [(problem.code, problem.path) for problem in plan.diagnostics if problem.step == "listed"]

    assert problems() == [(ResolutionCode.MODELS_DIFFER, "set_fields.masses")]
    raw["steps"]["listed"]["base"]["inline"]["trial_documents"] = {"model": {"document": "point-mass"}}
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    assert all(code != ResolutionCode.MODELS_DIFFER for code, _ in problems())


def test_set_in_trials_edits_of_one_axis_values_runs_are_patches_on_that_value(tmp_path):
    """Catches a Use in Trials, weight or Remove made with some runs selected that reaches the step's other runs, or a
    Remove that leaves a patch behind on the value."""
    from tests.support.trial_set_fields import bank_axis, bank_evaluate

    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(bank_evaluate(fields={}, axes=bank_axis({}))))

    def uses():
        plan = folders.read_plan(PROJECT, revision=None).plan
        assert not plan.diagnostics, plan.diagnostics
        return {
            row.key.row: {name: field.sampling.model_dump(exclude_defaults=True) for name, field in plan.run_set_fields(row.key).items()}
            for row in plan.rows if row.key.step == "baseline"
        }

    rows = {row: dict(fields) for row, fields in uses().items()}
    on = [row for row in rows if "on" in row]
    assert on and len(on) < len(rows)
    selection = {"run": {"variant": "default", "step": "baseline", "row": on[0]}, "rows": on, "axes": {"banked": ["on"]}}

    with TestClient(create_app(projects_dir=tmp_path)) as client:
        def _scoped(command):
            revision = folders.read(PROJECT).revision
            reply = client.post(f"{BASE}/authoring/sets", json={"revision": revision, "command": command, "selection": selection})
            assert reply.status_code == 200, reply.text
            written = client.patch(BASE, json={"revision": revision, "files": reply.json()["files"]})
            assert written.status_code == 200, written.text

        _scoped({"kind": "apply_set", "step": "baseline", "set": "bank", "use": "in_trials"})
        used = uses()
        assert {row for row, fields in used.items() if fields} == set(on)
        (axis,) = used[on[0]]
        _scoped({"kind": "set_field_weight", "step": "baseline", "axis": axis, "entry": None, "weight": 3})
        assert {row: fields for row, fields in uses().items() if fields} == {
            row: {axis: {"kind": "weighted", "none": 3}} for row in on
        }
        revision = folders.read(PROJECT).revision
        reply = client.post(f"{BASE}/authoring/trials", json={
            "revision": revision, "run": selection["run"], "scope": {"kind": "axis_value", "axis": "banked", "value": "on"},
            "change": {"kind": "expression", "path": f"/set_fields/{axis}/condition", "edit": {"kind": "text", "text": "1 > 0"}},
        })
        assert reply.status_code == 200, reply.text
        written = client.patch(BASE, json={"revision": revision, "files": reply.json()["files"]})
        assert written.status_code == 200, written.text
        plan = folders.read_plan(PROJECT, revision=None).plan
        assert {
            row.key.row for row in plan.rows if row.key.step == "baseline"
            and (use := plan.run_set_fields(row.key).get(axis)) is not None and use.condition is not None
        } == set(on)
        _scoped({"kind": "remove_set_field", "step": "baseline", "axis": axis})
    assert uses() == {row: {} for row in rows}
    stored = json.loads((tmp_path / PROJECT / "steps" / "baseline.json").read_bytes())
    assert not stored["sweep"]["axes"]["banked"]["values"]["on"].get("patches")
