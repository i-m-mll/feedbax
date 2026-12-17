"""Write an edit a Studio route prepared, as Studio's window does."""

from __future__ import annotations

from collections.abc import Sequence
import json

from fastapi.testclient import TestClient
from httpx import Response


def prepared(client: TestClient, response: Response, *, store: str | None = None) -> dict:
    """The edit in a route's ``response``, with its storage question answered by the choice of kind ``store``.

    With ``store`` unset an edit that asks the question has exactly one choice, which is taken.
    """
    assert response.status_code == 200, response.text
    edit = response.json()
    if choices := edit.get("store_choices"):
        assert not edit["files"] and not edit.get("created"), edit
        if store is None:
            (choice,) = choices
        else:
            choice = next(option for option in choices if option["kind"] == store)
        response = client.post(response.request.url, json=json.loads(response.request.content) | {"store_choice": choice["id"]})
        assert response.status_code == 200, response.text
        edit = response.json()
    assert not edit.get("store_choices") and not edit.get("refusal"), edit
    return edit


def store_edit(client: TestClient, url: str, revision: str, files: Sequence[dict], created: Sequence[dict] = ()) -> dict:
    """Store ``created`` documents and ``files`` patches at ``revision`` as one change; return the new snapshot.

    As the window does, an edit that only creates documents creates them; any other is one write.
    """
    if created and not files:
        response = client.post(f"{url}/op/createProjectFiles", json={"revision": revision, "files": list(created)})
        assert response.status_code == 200, response.text
        return response.json()["snapshot"]
    body = {"revision": revision, "files": list(files)} | ({"created": list(created)} if created else {})
    response = client.patch(url, json=body)
    assert response.status_code == 200, response.text
    snapshot = client.post(url + "/op/readProject", json={}).json()
    assert snapshot["revision"] == response.json()["revision"]
    return snapshot
