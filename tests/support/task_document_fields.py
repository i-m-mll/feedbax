"""Builders shared by the tests of task document fields."""

from tests.support.model_document_edits import URL
from tests.support.studio_edits import store_edit


def save(project, view):
    store_edit(
        project.client, URL, project.snapshot()["revision"],
        [file.model_dump(mode="json") for file in view.files],
        [created.model_dump(mode="json", by_alias=True) for created in view.created],
    )
