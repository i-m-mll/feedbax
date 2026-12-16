"""Shared registration and validation for dependent dataset selectors."""

from collections.abc import Callable, Mapping
from typing import Any

from feedbax.contracts.base import ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.dataset_selectors import (
    TASK_VARIABLE_SELECTORS, SettingPath, selector_field_reads, setting_members, setting_path, setting_value,
)
from feedbax.contracts.figure_document import STEP_VALUE_STATED
from feedbax.contracts.operation import CoordinateValues, DatasetInputPort, DatasetPort, DependentDatasetSelector
from feedbax.contracts.rollout_dataset import trial_variable_id


type ChoicePredicate = Callable[[str, FieldDescriptor], bool]


def named_fields(port: DatasetPort, kind: str) -> dict[str, FieldDescriptor]:
    """The fields a setting of selector ``kind`` may name in ``port``, by the name the setting gives each."""
    if kind in {"dimension", "dimensions"}:
        dimensions = dict.fromkeys(
            dim for fields in (port.variables, port.coordinates) for field in fields.values() for dim in field.dims
        )
        return {dim: port.coordinates[dim] for dim in dimensions if dim in port.coordinates}
    if kind == "variable":
        return port.variables
    if kind == "field":
        return {**port.variables, **port.coordinates}
    if kind in TASK_VARIABLE_SELECTORS:
        return {
            id: field for key, field in (*port.coordinates.items(), *port.variables.items())
            if (id := trial_variable_id(key)) is not None
        }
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


def selected_coordinates(port: DatasetInputPort, data: dict[str, Any], paths: Mapping[str, SettingPath]) -> set[str]:
    """The coordinates a setting reads from the concrete dataset."""
    return {field for setting, field in selector_field_reads(port, data, paths) if setting not in port.selected_variables}


def stated_step_failures(
    expected: DatasetInputPort, actual: DatasetPort, data: dict[str, Any], paths: Mapping[str, SettingPath],
) -> tuple[ValidationFailure, ...]:
    """Each setting that picks values of a step field, whose numbers a document cannot state."""
    def picks_values(setting: str) -> bool:
        selector = expected.selectors.get(setting)
        kind = selector.selector if isinstance(selector, DependentDatasetSelector) else selector
        return kind == "coordinate_value" or isinstance(kind, CoordinateValues)

    return tuple(
        ValidationFailure(tuple(setting.split(".")), STEP_VALUE_STATED, "value_error")
        for setting, name in selector_field_reads(expected, data, paths)
        if picks_values(setting) and (field := actual.coordinates.get(name)) is not None and field.step is not None
    )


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
            chosen = setting_value(data, paths[name])
            if chosen is None:
                continue
            dependency_role, dependency_kind = named[selector.setting]
            if dependency_role not in inputs:
                continue
            dependency = setting_value(data, paths[selector.setting])
            options = named_fields(inputs[dependency_role], dependency_kind)
            if not isinstance(dependency, str) or dependency not in options:
                failures[selector.setting] = "Choose a field or dimension of the bound dataset."
                continue
            candidates = named_fields(inputs[role], selector.selector)
            if any(
                not isinstance(value, str) or value not in candidates or not predicates[name](dependency, candidates[value])
                for value in setting_members(chosen)
            ):
                failures[name] = "Choose from the fields or dimensions available for this setting."
    return tuple(ValidationFailure(tuple(path.split(".")), reason, "value_error") for path, reason in failures.items())
