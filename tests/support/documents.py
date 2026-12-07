"""Changes to a project's documents, made as the compiler requires: a document never changes, so a change is a new one."""

from collections.abc import Iterator
from contextlib import contextmanager

from feedbax._frozen_json import thaw_json
from feedbax.contracts.project import Project, RootDocument


@contextmanager
def editing(project: Project, name: str) -> Iterator[dict]:
    """Document ``name``'s payload as plain JSON to change; afterwards the project holds a new document with it."""
    document = project.documents[name]
    assert isinstance(document, RootDocument)
    payload = thaw_json(document.payload)
    yield payload
    project.documents[name] = RootDocument.model_validate(
        {"schema": document.schema_id, "label": document.label, "payload": payload},
    )


def relabel(project: Project, name: str, label: str) -> None:
    project.documents[name] = project.documents[name].model_copy(update={"label": label})
