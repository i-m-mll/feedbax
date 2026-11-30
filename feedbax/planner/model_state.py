"""Name the independent floating Step state for an Analyze operation."""

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.retained_state import RetainedStateLayout, state_field_components, state_field_descriptor
from feedbax.contracts.semantic_values import model_state_address
from feedbax.contracts.studio_place import task_start


def planned_state_field(
    layout: RetainedStateLayout, model: ModelDocument, dimension: str,
) -> tuple[FieldDescriptor, dict[str, str]]:
    if layout.opaque_owners:
        interior = model.interior
        owners = []
        for key in layout.opaque_owners[0]:
            component = interior.components[key]
            owners.append(component.name)
            if component.kind == "composite":
                interior = component.interior
        raise ValueError(f"{' · '.join(owners)} has no declared state layout.")

    components = state_field_components(layout.fields)
    names = {}
    delays = 0
    for key in dict.fromkeys(components):
        if key.startswith("/v1/model/state/"):
            names[key] = task_start(model, model_state_address(key)).name
        else:
            delays += 1
            names[key] = f"Delay {delays}"
    return state_field_descriptor(dimension, components=components), names
