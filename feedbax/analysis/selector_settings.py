"""Shared registration and validation for dependent dataset selectors."""

from collections.abc import Callable, Mapping
from typing import Any

from feedbax.contracts.base import ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import CoordinateValues, DatasetInputPort, DatasetPort, DependentDatasetSelector


type ChoicePredicate = Callable[[str, FieldDescriptor], bool]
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


def named_fields(port: DatasetPort, kind: str) -> dict[str, FieldDescriptor]:
    if kind in {"dimension", "dimensions"}:
        dimensions = dict.fromkeys(
            dim for fields in (port.variables, port.coordinates) for field in fields.values() for dim in field.dims
        )
        return {dim: port.coordinates[dim] for dim in dimensions if dim in port.coordinates}
    if kind == "variable":
        return port.variables
    return port.coordinates


def register_choices(
    ports: Mapping[str, DatasetInputPort], schema: dict[str, Any], predicates: Mapping[str, ChoicePredicate],
) -> tuple[dict[str, tuple[str, str]], dict[str, SettingPath]]:
    settings = {
        name: (role, selector)
        for role, port in ports.items()
        for name, selector in (port.selectors | dict.fromkeys(port.selected_variables, "variable")).items()
    }
    paths = {name: setting_path(schema, name) for name in settings}
    named = {}
    dependents = {}
    for name, (role, selector) in settings.items():
        kind = selector.selector if isinstance(selector, DependentDatasetSelector) else selector
        if kind in ("variable", "dimension", "coordinate"):
            named[name] = (role, kind)
        if isinstance(selector, DependentDatasetSelector):
            dependents[name] = selector.setting
    if predicates.keys() != dependents.keys():
        raise TypeError("dependent dataset selectors require one choice predicate each")
    for name in dependents:
        chain = {name}
        setting = dependents[name]
        while True:
            if setting in chain:
                raise TypeError(f"dataset selector {name!r} has a cyclic dependency")
            if setting not in named:
                raise TypeError(f"dataset selector {name!r} must depend on a selector of names")
            if setting not in dependents:
                break
            chain.add(setting)
            setting = dependents[setting]
    return named, paths


def _value(data: dict[str, Any], path: SettingPath) -> Any:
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


def _members(value: Any) -> tuple[Any, ...]:
    if isinstance(value, dict):
        value = value.get("coordinate")
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def selected_coordinates(port: DatasetInputPort, data: dict[str, Any], paths: Mapping[str, SettingPath]) -> set[str]:
    """The coordinates a setting reads from the concrete dataset."""
    selected = set()
    for name, selector in port.selectors.items():
        kind = selector.selector if isinstance(selector, DependentDatasetSelector) else selector
        if isinstance(kind, CoordinateValues):
            selected.add(kind.coordinate)
        elif kind in ("dimension", "dimensions", "coordinate", "coordinates", "coordinate_value"):
            selected.update(value for value in _members(_value(data, paths[name])) if isinstance(value, str))
    return selected


def dependent_choice_failures(
    ports: Mapping[str, DatasetInputPort], inputs: Mapping[str, DatasetPort], data: dict[str, Any],
    named: Mapping[str, tuple[str, str]], paths: Mapping[str, SettingPath],
    predicates: Mapping[str, ChoicePredicate],
) -> tuple[ValidationFailure, ...]:
    failures = {}
    for role, expected in ports.items():
        if role not in inputs:
            continue
        for name, selector in expected.selectors.items():
            if not isinstance(selector, DependentDatasetSelector):
                continue
            chosen = _value(data, paths[name])
            if chosen is None:
                continue
            dependency_role, dependency_kind = named[selector.setting]
            if dependency_role not in inputs:
                continue
            dependency = _value(data, paths[selector.setting])
            options = named_fields(inputs[dependency_role], dependency_kind)
            if not isinstance(dependency, str) or dependency not in options:
                failures[selector.setting] = "Choose a field or dimension of the bound dataset."
                continue
            candidates = named_fields(inputs[role], selector.selector)
            if any(
                not isinstance(value, str) or value not in candidates or not predicates[name](dependency, candidates[value])
                for value in _members(chosen)
            ):
                failures[name] = "Choose from the fields or dimensions available for this setting."
    return tuple(ValidationFailure(tuple(path.split(".")), reason, "value_error") for path, reason in failures.items())
