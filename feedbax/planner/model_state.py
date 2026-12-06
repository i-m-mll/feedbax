"""Name the independent floating Step state for an Analyze operation."""

from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.compiler.model_signals import delay_carry_label
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.model_document import CompositeComponent, ModelDocument
from feedbax.contracts.retained_state import RetainedStateLayout, state_field_components, state_field_descriptor
from feedbax.contracts.semantic_values import model_state_address, model_state_key_parts
from feedbax.contracts.studio_place import task_start


def state_name(model: ModelDocument, key: str, authority: ModelRegistryPorts) -> str | None:
    """Name one retained Model state from its authored owner, or a carry from the Delay that holds it."""
    match model_state_key_parts(key):
        case ("state", *_):
            return task_start(model, model_state_address(key)).name
        case ("carry", *parts):
            names = []
            owner: ModelDocument | CompositeComponent = model
            for index, part in enumerate(parts[:-1]):
                if part in owner.interior.wires:
                    label = delay_carry_label(owner, part, parts[index + 1], authority)
                    return None if label is None else " · ".join((*names, label, *parts[index + 2:]))
                component = owner.interior.components.get(part)
                if not isinstance(component, CompositeComponent):
                    return None
                names.append(component.name)
                owner = component
    return None


def planned_state_field(
    layout: RetainedStateLayout, model: ModelDocument, dimension: str, authority: ModelRegistryPorts,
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
        name = state_name(model, key, authority)
        if name is None:
            delays += 1
            name = f"Delay {delays}"
        names[key] = name
    return state_field_descriptor(dimension, components=components), names
