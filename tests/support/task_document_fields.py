"""Builders shared by the tests of task document fields."""

from tests.support.model_document_edits import URL


def save(project, view):
    for created in view.created:
        response = project.client.post(f"{URL}/files", json={
            "revision": project.snapshot()["revision"], "files": [created.model_dump(mode="json", by_alias=True)],
        })
        assert response.status_code == 201, response.text
    response = project.client.patch(URL, json={
        "revision": project.snapshot()["revision"], "files": [file.model_dump(mode="json") for file in view.files],
    })
    assert response.status_code == 200, response.text
