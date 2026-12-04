"""The Set view's Service: one Set drawn on a step's Model, and the edits of its entries, through the HTTP API."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from feedbax import project_folder
from feedbax.web.services import authored_scope, set_authoring, set_view
from tests.test_canonical_evaluate_admission import _save_project
from web.e2e.studio.fixtures.canonical_train import hold_campaign_files

PROJECT = "bank"
BASE = f"/api/projects/{PROJECT}"
SIGNS = {"minus": {"value": -1, "label": "−"}, "plus": {"value": 1, "label": "+"}}
AXES = {"x": "[1, 0]", "y": "[0, 1]"}


def _window(offset: str) -> dict:
    return {"spans": [{
        "kind": "interval", "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": offset},
        "end": {"offset": "5 st"},
    }]}


def _push(variable: str) -> dict:
    return {
        "kind": "intervention", "operation": "add", "operands": {"value": {"kind": "task", "variable": variable}},
        "window": _window("10 st"),
    }


def _family(label: str, variable: str, rule: str, wire: str) -> dict:
    return {
        "label": label, "over": {"axis": AXES, "sign": SIGNS},
        "task_variables": {variable: {"label": variable.title(), "type": {"base": "real", "shape": [2]}, "value": rule}},
        "differences": {f"{wire}/attachments/{variable}-pulse": {"value": _push(variable)}},
    }


def _raw() -> dict:
    files = hold_campaign_files()
    documents = {file["id"]: file["document"] for file in files if file["kind"] == "document"}
    steps = {file["id"]: file["step"] for file in files if file["kind"] == "step"}
    model = documents["heavy-point-mass"]["differences"]
    model["/interior/components/motor"] = {"value": {
        "kind": "composite", "label": "Motor",
        "ports": {
            "inputs": {"in": {"label": "In", "type": {"shape": [2]}}},
            "outputs": {"out": {"label": "Out", "type": {"shape": [2]}}},
        },
        "interior": {"wires": {"pass": {
            "source": {"owner": "inputs", "port": "in"}, "target": {"owner": "outputs", "port": "out"},
        }}},
    }}
    model["/interior/wires/drive/target"] = {"value": {"owner": "component", "component": "motor", "port": "in"}}
    model["/interior/wires/moved"] = {"value": {
        "source": {"owner": "component", "component": "motor", "port": "out"},
        "target": {"owner": "component", "component": "plant", "port": "force"},
    }}
    documents["bank"] = {"schema": "feedbax.set_document.v2", "label": "Bank", "payload": {"entries": {
        "nominal": {"label": "Nominal"},
        "pulse": _family("Command pulse", "kick", "0.5 * sign * axis", "/interior/wires/drive"),
        "inner": _family("Inner pulse", "amplitude", "0.1 * sign * axis", "/interior/components/motor/interior/wires/pass"),
    }}}
    documents["variants"] = {"schema": "feedbax.set_document.v2", "label": "Variants", "payload": {"entries": {
        "heavy": {"label": "Heavy", "differences": {"/interior/components/plant/fields/mass": {"value": 3}}},
        "kicked": {
            "label": "Kicked",
            "task_variables": {"push": {"label": "Push", "type": {"base": "real", "shape": [2]}, "value": "[0.1, 0]"}},
            "differences": {"/interior/wires/drive/attachments/push-pulse": {"value": _push("push")}},
        },
    }}}
    train = steps["train"]
    train["set_fields"] = {"kicks": {"axis": {"set": "bank"}, "sampling": {"kind": "weighted"}}}
    check = steps["kick-check"]
    check["sweep"] = {"axes": {"kick": {"set": "bank"}}}
    steps["train-2"] = deepcopy(train) | {"label": "Second training"}
    steps["check-2"] = deepcopy(check) | {"label": "Second check"}
    plain = {key: value for key, value in deepcopy(train).items() if key != "set_fields"}
    steps["plain"] = plain | {"label": "Plain training"}
    steps["varied"] = deepcopy(train) | {"label": "Varied training", "set_fields": {
        "v": {"axis": {"set": "variants"}, "sampling": {"kind": "weighted"}},
    }}
    return {"documents": documents, "steps": steps}


@pytest.fixture
def studio(tmp_path):
    app = create_app(projects_dir=tmp_path)
    folders = app.state.project_folders
    _save_project(folders, PROJECT, Project.model_validate(_raw()))
    with TestClient(app) as client:
        yield folders, client


def _view(folders, client, step, name):
    reply = client.post(f"{BASE}/authoring/set-view", json={
        "revision": folders.read(PROJECT).revision, "step": step, "set": name,
    })
    assert reply.status_code == 200, reply.text
    return reply.json()


def _edit(folders, client, command, *, store=None):
    """Prepare a Set edit and write it as Studio does, answering the storage question with ``store``."""
    revision = folders.read(PROJECT).revision
    body = {"revision": revision, "command": command}
    reply = client.post(f"{BASE}/authoring/sets", json=body)
    assert reply.status_code == 200, reply.text
    edit = reply.json()
    if store is not None:
        choice = next(option for option in edit["store_choices"] if option["kind"] == store)
        reply = client.post(f"{BASE}/authoring/sets", json=body | {"store_choice": choice["id"]})
        assert reply.status_code == 200, reply.text
        edit = reply.json()
    assert not edit.get("store_choices"), edit
    written = client.patch(BASE, json={"revision": revision, "created": edit.get("created", []), "files": edit["files"]})
    assert written.status_code == 200, written.text
    return edit


def _entries(folders, name):
    return folders.read(PROJECT).project.documents[name].payload["entries"]


def _rows(view):
    return {entry["key"]: entry for entry in view["entries"]}


def test_a_bank_shows_each_entry_once_with_its_members_bound_and_composite_changes_by_path(studio):
    folders, client = studio
    view = _view(folders, client, "kick-check", "bank")
    rows = _rows(view)
    assert [entry["key"] for entry in view["entries"]] == ["nominal", "pulse", "inner"]
    assert sum(entry["member_count"] or 1 for entry in view["entries"]) == 9
    assert view["variable_labels"] == ["Kick", "Amplitude"]
    members = {member["label"]: member for member in rows["pulse"]["members"]}
    assert len(members) == 4
    values = {member["indices"]["sign"] + member["indices"]["axis"]: member["variables"][0]["value"]
              for member in members.values()}
    assert values == {
        "−x": "0.5 * -1 * [1, 0]", "+x": "0.5 * 1 * [1, 0]", "−y": "0.5 * -1 * [0, 1]", "+y": "0.5 * 1 * [0, 1]",
    }
    (inner,) = rows["inner"]["changes"]
    assert inner["address"]["composites"] == ["motor"]
    assert inner["name"].startswith("Motor › ")
    assert (inner["mark"], inner["attachment"], inner["between_runs"]) == ("added", "add", False)
    assert not any(entry["problems"] for entry in view["entries"])


def test_a_changed_field_applies_between_runs_and_is_a_problem_where_the_set_is_in_trials(studio):
    folders, client = studio
    for step, in_trials in (("plain", False), ("varied", True)):
        rows = _rows(_view(folders, client, step, "variants"))
        (heavy,) = rows["heavy"]["changes"]
        (kicked,) = rows["kicked"]["changes"]
        assert heavy["between_runs"] and not kicked["between_runs"]
        assert heavy["field"] == ["mass"] and heavy["mark"] == "changed"
        assert (heavy.get("problem") is not None) == in_trials and bool(rows["heavy"]["problems"]) == in_trials
        assert kicked.get("problem") is None and not rows["kicked"]["problems"]


def test_use_in_trials_is_refused_for_a_set_that_changes_the_model_between_runs(studio):
    folders, client = studio
    revision = folders.read(PROJECT).revision
    reply = client.post(f"{BASE}/authoring/sets", json={"revision": revision, "command": {
        "kind": "apply_set", "step": "plain", "set": "variants", "use": "in_trials",
    }})
    assert reply.status_code == 422 and "Heavy" in reply.text and "Kicked" not in reply.text
    _edit(folders, client, {"kind": "apply_set", "step": "plain", "set": "bank", "use": "in_trials"})
    assert [field.axis.set for field in folders.read(PROJECT).project.steps["plain"].set_fields.values()] == ["bank"]


def test_a_variable_edit_under_a_set_four_steps_use_can_be_kept_to_the_selected_step(studio):
    folders, client = studio
    bank = deepcopy(_entries(folders, "bank"))
    command = {"kind": "set_entry_variable", "step": "train", "set": "bank", "entry": "pulse",
               "label": "Kick", "value": "0.6 * sign * axis"}
    revision = folders.read(PROJECT).revision
    reply = client.post(f"{BASE}/authoring/sets", json={"revision": revision, "command": command})
    choices = {choice["kind"]: choice for choice in reply.json()["store_choices"]}
    assert choices.keys() == {"set_entry", "selected_readers"}
    assert set(choices["set_entry"]["steps"]) == {"train", "train-2", "kick-check", "check-2"}
    assert set(choices["selected_readers"]["steps"]) <= {"train", "kick-check", "check-2"}
    _edit(folders, client, command, store="selected_readers")
    project = folders.read(PROJECT).project
    assert _entries(folders, "bank") == bank
    (used,) = (field.axis.set for field in project.steps["train"].set_fields.values())
    assert used != "bank" and project.documents[used].base.document == "bank"
    assert [field.axis.set for field in project.steps["train-2"].set_fields.values()] == ["bank"]
    assert project.steps["check-2"].sweep.axes["kick"].set == "bank"


def test_renaming_a_variable_label_moves_it_in_the_entries_that_have_it_and_keeps_keys(studio):
    folders, client = studio
    before = _entries(folders, "bank")
    _edit(folders, client, {"kind": "rename_set_variable", "step": "train", "set": "bank",
                            "label": "Kick", "name": "Push"}, store="set_entry")
    after = _entries(folders, "bank")
    assert after["pulse"]["task_variables"] == {"kick": before["pulse"]["task_variables"]["kick"] | {"label": "Push"}}
    assert (after["inner"], after["nominal"]) == (before["inner"], before["nominal"])


def test_an_entry_never_holds_two_variables_with_one_label(studio):
    folders, client = studio
    _edit(folders, client, {"kind": "set_entry_variable", "step": "varied", "set": "variants", "entry": "kicked",
                            "label": "Kick", "value": "1"})
    reply = client.post(f"{BASE}/authoring/sets", json={"revision": folders.read(PROJECT).revision, "command": {
        "kind": "rename_set_variable", "step": "varied", "set": "variants", "label": "Push", "name": "Kick",
    }})
    assert reply.status_code == 422
    labels = [variable["label"] for variable in _entries(folders, "variants")["kicked"]["task_variables"].values()]
    assert sorted(labels) == ["Kick", "Push"]


def test_removing_a_variable_a_change_reads_is_refused(studio):
    folders, client = studio
    reply = client.post(f"{BASE}/authoring/sets", json={"revision": folders.read(PROJECT).revision, "command": {
        "kind": "remove_set_entry_variable", "step": "varied", "set": "variants", "entry": "kicked", "label": "Push",
    }})
    assert reply.status_code == 422
    assert "push" in _entries(folders, "variants")["kicked"]["task_variables"]


def test_an_entry_variable_retyped_and_linked_from_the_set_view_shows_its_type_and_model_field(studio):
    folders, client = studio
    field = 'component.plant.state."effector/force"'
    force = {"base": "real", "shape": [2], "dimensions": {"length": 1, "mass": 1, "time": -2}}
    _edit(folders, client, {
        "kind": "set_entry_variable", "step": "varied", "set": "variants", "entry": "kicked", "label": "Push",
        "value": "[0.1, 0]", "type": force,
    })
    _edit(folders, client, {
        "kind": "set_entry_task", "step": "varied", "set": "variants", "entry": "kicked", "task_links": {field: "push"},
    })
    (push,) = _rows(_view(folders, client, "varied", "variants"))["kicked"]["variables"]
    assert push["initializes"] == [field] and push["variable"]["type"]["dimensions"] == force["dimensions"]


def test_one_sets_view_reads_no_other_set_and_compiles_no_step(studio, monkeypatch):
    folders, client = studio
    read = []
    compiled = []
    original = set_view.read_set

    def counted_read(documents, name):
        read.append(name)
        return original(documents, name)

    def counted_compile(*args, **kwargs):
        compiled.append(args)
        raise AssertionError("compiled")

    monkeypatch.setattr(set_view, "read_set", counted_read)
    monkeypatch.setattr(set_authoring, "read_set", counted_read)
    monkeypatch.setattr(project_folder, "compile_project", counted_compile)
    monkeypatch.setattr(authored_scope, "compile_project", counted_compile)
    _view(folders, client, "train", "variants")
    _view(folders, client, "varied", "variants")
    assert set(read) == {"variants"} and not compiled


def test_a_model_edit_under_an_entry_is_stored_on_the_entry_for_a_step_that_does_not_use_the_set(studio):
    folders, client = studio
    model = folders.read(PROJECT).project.documents["heavy-point-mass"]
    gain = {"kind": "leaf", "label": "Gain", "type": "feedbax.Scale", "revision": None, "fields": {"scale": 0.5},
            "port_counts": {}, "attachments": {"sources": {}, "sinks": {}}}
    operation = {"op": "insert_component", "address": {"composites": [], "element": {"kind": "wire", "id": "decode"}},
                 "component": gain, "input_port": "input", "output_port": "output", "position": {"x": 0, "y": 0},
                 "id": "gain"}
    snapshot = folders.read(PROJECT)
    body = {"revision": snapshot.revision, "presentation_revision": snapshot.presentation_revision,
            "document": "heavy-point-mass", "command": {"operation": operation}, "step": "plain",
            "entry": {"set": "bank", "entry": "nominal"}}
    reply = client.post(f"{BASE}/model/edit", json=body)
    assert reply.status_code == 200, reply.text
    result = reply.json()["result"]
    assert result["status"] == "asked"
    assert {choice["kind"] for choice in result["store_choices"]} == {"set_entry"}
    reply = client.post(f"{BASE}/model/edit", json=body | {"store_choice": result["store_choices"][0]["id"]})
    assert reply.json()["result"]["status"] == "applied", reply.text
    project = folders.read(PROJECT).project
    assert project.documents["heavy-point-mass"] == model
    assert "/interior/components/gain" in _entries(folders, "bank")["nominal"]["differences"]
    assert not project.steps["plain"].set_fields

    projection = client.post(f"{BASE}/model/projection", json={
        "revision": folders.read(PROJECT).revision, "document": "heavy-point-mass",
        "run": {"variant": "default", "step": "plain", "row": "default"},
        "entry": {"set": "bank", "entry": "nominal"},
    })
    assert projection.status_code == 200, projection.text
    added = [item for item in projection.json()["value_differences"] if item["change"] == "added"]
    assert {"kind": "component", "id": "gain"} in [item["address"]["element"] for item in added]
    assert "gain" in projection.json()["resolved_model"]["interior"]["components"]


def test_an_entry_edit_counts_the_steps_that_use_the_set_in_trials_and_can_be_kept_to_one(studio):
    folders, client = studio
    before = folders.read(PROJECT).project
    operation = {"op": "set_attachment", "difference": {"op": "add", "after": None, "attachment": _push("kick"), "address": {
        "composites": [], "element": {"kind": "attachment", "parent": {"kind": "wire", "id": "decode"}, "id": "nudge"},
    }}}
    snapshot = folders.read(PROJECT)
    body = {"revision": snapshot.revision, "presentation_revision": snapshot.presentation_revision,
            "document": "heavy-point-mass", "command": {"operation": operation}, "step": "train",
            "entry": {"set": "bank", "entry": "pulse"}}
    reply = client.post(f"{BASE}/model/edit", json=body)
    assert reply.status_code == 200, reply.text
    choices = {choice["kind"]: choice for choice in reply.json()["result"]["store_choices"]}
    assert set(choices["set_entry"]["steps"]) == {"train", "train-2", "kick-check", "check-2"}
    assert set(choices["selected_readers"]["steps"]) == {"train"}
    reply = client.post(f"{BASE}/model/edit", json=body | {"store_choice": choices["selected_readers"]["id"]})
    assert reply.json()["result"]["status"] == "applied", reply.text
    after = folders.read(PROJECT).project
    assert _entries(folders, "bank") == before.documents["bank"].payload["entries"]
    assert after.steps["train"].set_fields["kicks"].axis.set != "bank"
    assert all(after.steps[step] == before.steps[step] for step in ("train-2", "kick-check", "check-2"))


def test_removing_an_entry_removes_the_weights_steps_give_it(studio):
    folders, client = studio
    for step in ("train", "train-2"):
        _edit(folders, client, {"kind": "set_field_weight", "step": step, "axis": "kicks", "entry": "pulse", "weight": 3})
    _edit(folders, client, {"kind": "remove_set_entry", "step": "train", "set": "bank", "entry": "pulse"}, store="set_entry")
    project = folders.read(PROJECT).project
    assert "pulse" not in _entries(folders, "bank")
    assert all("pulse" not in project.steps[step].set_fields["kicks"].sampling.weights for step in ("train", "train-2"))


def test_chances_of_a_weighted_set_sum_to_one_over_its_members_and_none(studio):
    folders, client = studio
    _edit(folders, client, {"kind": "set_field_weight", "step": "varied", "axis": "v", "entry": None, "weight": 70})
    for entry in ("heavy", "kicked"):
        _edit(folders, client, {"kind": "set_field_weight", "step": "varied", "axis": "v", "entry": entry, "weight": 15})
    (placement,) = _view(folders, client, "varied", "variants")["placements"]
    assert [round(row["chance"], 6) for row in placement["entries"]] == [0.7, 0.15, 0.15]
    (placement,) = _view(folders, client, "train", "bank")["placements"]
    assert sum(row["chance"] * (row.get("member_count") or 1) for row in placement["entries"]) == pytest.approx(1)


def test_a_family_built_by_hand_has_a_member_per_combination_named_by_its_index_values(studio):
    folders, client = studio
    created = _edit(folders, client, {"kind": "new_set", "step": "plain"})["created"]
    (name,) = (item["id"] for item in created)
    entry = _edit(folders, client, {"kind": "add_set_entry", "step": "plain", "set": name, "label": "Process force"})
    key = entry["entry"]["entry"]
    edit = {"step": "plain", "set": name, "entry": key}
    for index, label, value in (("axis", "x", "[0, 0, 0, 0, 1, 0]"), ("axis", "y", "[0, 0, 0, 0, 0, 1]"),
                                ("sign", "−", "-1"), ("sign", "+", "1")):
        _edit(folders, client, edit | {"kind": "add_index_value", "index": index, "label": label, "value": value})
    _edit(folders, client, edit | {"kind": "set_entry_variable", "label": "Amplitude",
                                   "value": "0.01 / 0.0509985154708 * sign * axis"})
    (row,) = _view(folders, client, "plain", name)["entries"]
    assert (row["label"], row["member_count"], [index["name"] for index in row["over"]]) == ("Process force", 4, ["axis", "sign"])
    labels = [member["label"] for member in row["members"]]
    assert len(set(labels)) == 4 and all(label.startswith("Process force") for label in labels)
    assert {(member["indices"]["axis"], member["indices"]["sign"]) for member in row["members"]} == {
        ("x", "−"), ("x", "+"), ("y", "−"), ("y", "+"),
    }
    for member in row["members"]:
        (amplitude,) = member["variables"]
        assert "sign" not in amplitude["value"] and "axis" not in amplitude["value"]
    assert _entries(folders, name)[key]["label"] == "Process force"
    _edit(folders, client, edit | {"kind": "rename_set_entry", "label": "Push"})
    assert key in _entries(folders, name)


def test_a_new_validation_trial_takes_its_key_from_its_name_and_the_cells_of_the_row_above():
    from feedbax.contracts.task_document import StoredTaskDocument
    from feedbax.contracts.task_structure import AddValidationColumn, AddValidationTrial
    from feedbax.tasks.structure import restructured_stored

    payload = next(file["document"]["payload"] for file in hold_campaign_files() if file["id"] == "campaign-task")
    payload = deepcopy(payload)
    del payload["validation_trials"]["reach"]["epoch_steps"]["cue"]
    stored = StoredTaskDocument.model_validate(payload)
    task = stored.lower()
    after = restructured_stored(
        [AddValidationColumn(op="add_validation_column", member="epoch", id="cue"),
         AddValidationTrial(op="add_validation_trial", name="Slow reach", index=None)],
        task, stored, {},
    )
    assert not isinstance(after, tuple), after
    first, added = after.validation_trials
    assert first == "reach"
    reach, slow = after.validation_trials[first], after.validation_trials[added]
    assert slow.label == "Slow reach"
    assert "cue" in reach.epoch_steps
    from feedbax.contracts.member_family import expand_family
    first = next(expand_family(first, reach, first=True)).value if reach.over else reach
    assert (slow.variables, slow.epoch_steps) == (first.variables, first.epoch_steps)
