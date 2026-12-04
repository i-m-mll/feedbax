"""Model edits under a Set entry's scope, through the HTTP API, as the Model view makes them beside the Set view."""

from tests.test_set_view import BASE, PROJECT, _push, _view, studio  # noqa: F401

RUN = {"variant": "default", "step": "train", "row": "default"}
SCOPE = {"set": "bank", "entry": "pulse"}
DECODE = {"composites": [], "element": {"kind": "wire", "id": "decode"}}


def _add_intervention(folders, client, store):
    """Add an intervention on a wire reading the entry's variable, under the entry, answering the question with ``store``."""
    snapshot = folders.read(PROJECT)
    address = {"composites": [], "element": {"kind": "attachment", "parent": DECODE["element"], "id": "nudge"}}
    operation = {"op": "set_attachment", "difference": {
        "op": "add", "address": address, "after": None, "attachment": _push("kick"),
    }}
    body = {"revision": snapshot.revision, "presentation_revision": snapshot.presentation_revision,
            "document": "heavy-point-mass", "command": {"operation": operation}, "step": "train", "entry": SCOPE}
    asked = client.post(f"{BASE}/model/edit", json=body).json()["result"]
    assert asked["status"] == "asked", asked
    choice = next(option for option in asked["store_choices"] if option["kind"] == store)
    applied = client.post(f"{BASE}/model/edit", json=body | {"store_choice": choice["id"]}).json()["result"]
    assert applied["status"] == "applied", applied


def test_an_intervention_added_under_an_entry_is_one_of_its_changes_and_leaves_the_model_document(studio):
    folders, client = studio
    model = folders.read(PROJECT).project.documents["heavy-point-mass"]
    _add_intervention(folders, client, "set_entry")
    project = folders.read(PROJECT).project
    assert project.documents["heavy-point-mass"] == model
    (pulse,) = (entry for entry in _view(folders, client, "train-2", "bank")["entries"] if entry["key"] == "pulse")
    elements = [change["address"]["element"] for change in pulse["changes"]]
    assert any(DECODE["element"] in (element, element.get("parent")) for element in elements), elements


def test_a_family_index_typed_into_a_model_field_under_its_entry_is_refused_on_that_field(studio):
    folders, client = studio
    before = folders.read(PROJECT)
    mass = {"composites": [], "element": {
        "kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"],
    }}
    reply = client.post(f"{BASE}/model/fields", json={
        "revision": before.revision, "document": "heavy-point-mass", "owner": {"composites": [], "element": {
            "kind": "component", "id": "plant",
        }}, "address": mass, "run": RUN, "entry": SCOPE, "edit": {"kind": "text", "text": "sign"},
    })
    assert reply.status_code == 200, reply.text
    answer = reply.json()
    assert [problem["model_address"] for problem in answer["problems"]] == [mass]
    assert not answer.get("command") and not answer["files"]
    assert folders.read(PROJECT).revision == before.revision
