"""Author a Model change for one step as the document form holds it: a document based on the one it reads."""

from collections.abc import Callable
from copy import deepcopy
from typing import Any

from pydantic import TypeAdapter

from feedbax.compiler.model_attachment import lower_model_difference_values, resolve_effective_model
from feedbax.compiler.model_edit import ModelEditDraft
from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.contracts.model_attachment import ModelAttachmentDifference, SetField
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.model_edit import ModelEditState
from feedbax.contracts.project import Project, diff
from feedbax.contracts.project_resolution import compose_document
from tests.support.application_registry import application_registries
from feedbax.contracts.stored_model import (
    STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument, model_keyed_collection,
)


type Change = list[dict[str, Any]] | Callable[[dict[str, Any]], None]

_ATTACHMENT_EDIT = TypeAdapter(ModelAttachmentDifference)


def changed_model(payload: dict[str, Any], change: Change, components=None) -> dict[str, Any]:
    """``payload`` changed in place by a function, or by the field and attachment edits Studio sends, in its
    normalized spelling."""
    components = components or application_registries().components
    payload = deepcopy(payload)
    if callable(change):
        change(payload)
    model = StoredModelDocument.model_validate(payload).lower(components)
    for record in () if callable(change) else change:
        if record["op"] == "set_field":
            fields = (SetField.model_validate(record),)
            model = resolve_effective_model(model, components, lower_model_difference_values(model, components, fields))
        else:
            edit = ModelEditDraft(ModelEditState(document=model), ModelRegistryPorts(components).port)
            edit.set_attachment(_ATTACHMENT_EDIT.validate_python(record))
            model = ModelDocument.model_validate(edit.document)
    return StoredModelDocument.from_lowered(model).model_dump(mode="json", exclude_defaults=True)


def read_changed_model(
    raw: dict[str, Any], step: str, change: Change, *, base: str | None = None,
    name: str | None = None, components=None,
) -> str:
    """Point ``step`` at a new document based on the Model it reads, with ``change`` made; return its name.

    ``base`` is the document the step reads, its own ``trial_documents.model`` when not given.
    """
    inline = raw["steps"][step]["base"]["inline"]
    slots = inline.setdefault("trial_documents", {})
    base = base or slots["model"]["document"]
    payload = compose_document(Project.model_validate({"documents": raw["documents"]}).documents.get, base).payload
    name = name or f"{base}-{step}"
    raw["documents"][name] = {
        "label": "Document",
        "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "base": {"document": base},
        "differences": {
            path: record.model_dump(mode="json")
            for path, record in diff(
                payload, changed_model(payload, change, components), keyed_collection=model_keyed_collection,
            ).items()
        },
    }
    slots["model"] = {"document": name}
    return name
