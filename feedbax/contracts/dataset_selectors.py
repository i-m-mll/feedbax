"""Read declared dataset selectors by their validated settings paths."""

from collections.abc import Iterator, Mapping
from typing import Any

from feedbax.contracts.operation import CoordinateValues, DatasetInputPort, DependentDatasetSelector
from feedbax.contracts.rollout_dataset import trial_variable_key

TASK_VARIABLE_SELECTORS = frozenset({"task_variable", "task_variables"})
"""The selectors whose setting names Task variables by id rather than fields by key."""


type SettingPath = tuple[str | tuple[str, str], ...]


def setting_path(schema: dict[str, Any], name: str) -> SettingPath:
    """Resolve a published setting name, including case names in a discriminated union."""
    node = schema
    definitions = schema.get("$defs", {})
    path = []
    for part in name.split("."):
        if ref := node.get("$ref"):
            node = definitions[ref.removeprefix("#/$defs/")]
        if discriminator := node.get("discriminator"):
            ref = discriminator.get("mapping", {}).get(part)
            if ref is not None:
                path.append((discriminator["propertyName"], part))
                node = definitions[ref.removeprefix("#/$defs/")]
                continue
        node = node.get("properties", {}).get(part)
        if node is None:
            raise TypeError(f"dataset selector {name!r} is missing from params")
        path.append(part)
    return tuple(path)


def setting_value(data: dict[str, Any], path: SettingPath) -> Any:
    value = data
    for part in path:
        if not isinstance(value, dict):
            return None
        if isinstance(part, tuple):
            discriminator, expected = part
            if value.get(discriminator) != expected:
                return None
        else:
            value = value.get(part)
    return value


def setting_members(value: Any) -> tuple[Any, ...]:
    if isinstance(value, dict):
        value = value.get("coordinate")
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def selector_field_reads(
    port: DatasetInputPort, data: dict[str, Any], paths: Mapping[str, SettingPath],
) -> Iterator[tuple[str, str]]:
    """Names chosen through this port's active settings, together with each setting's path."""
    selections = port.selectors | dict.fromkeys(port.selected_variables, "variable")
    for setting, selector in selections.items():
        if (value := setting_value(data, paths[setting])) is None:
            continue
        kind = selector.selector if isinstance(selector, DependentDatasetSelector) else selector
        if isinstance(kind, CoordinateValues):
            yield setting, kind.coordinate
        elif kind in TASK_VARIABLE_SELECTORS:
            yield from ((setting, trial_variable_key(id)) for id in setting_members(value) if isinstance(id, str))
        else:
            yield from ((setting, field) for field in setting_members(value) if isinstance(field, str))
