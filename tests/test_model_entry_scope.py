"""Model edits under a Set entry's scope, through the HTTP API, as the Model view makes them beside the Set view."""

from tests.support.set_view import BASE, PROJECT

pytest_plugins = ["tests.support.set_view"]

RUN = {"variant": "default", "step": "train", "row": "default"}
SCOPE = {"set": "bank", "entry": "pulse"}


def test_a_family_index_typed_into_a_model_field_under_its_entry_is_refused_on_that_field(studio):
    folders, client = studio
    before = folders.read(PROJECT)
    mass = {"composites": [], "element": {
        "kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"],
    }}
    reply = client.post(f"{BASE}/op/readModelFields", json={
        "revision": before.revision, "document": "heavy-point-mass", "owner": {"composites": [], "element": {
            "kind": "component", "id": "plant",
        }}, "address": mass, "run": RUN, "entry": SCOPE, "edit": {"kind": "text", "text": "sign"},
    })
    assert reply.status_code == 200, reply.text
    answer = reply.json()
    assert [problem["model_address"] for problem in answer["problems"]] == [mass]
    assert not answer.get("command") and not answer.get("files")
    assert folders.read(PROJECT).revision == before.revision
