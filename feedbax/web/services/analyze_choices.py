"""The choices an Analyze operation's settings offer, from the element's planned input ports."""

from collections.abc import Callable, Iterable, Mapping
from functools import partial

from feedbax.analysis.operations import OperationRegistry, RegisteredOperation
from feedbax.analysis.selector_settings import named_fields
from feedbax.contracts.analysis_document import AnalysisDocument, StepInput
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.operation import (
    CoordinateValues, DatasetInputPort, DatasetPort, DependentDatasetSelector, DirectDatasetSelector, ModelPort,
    WholeDimensions,
    chosen_field, require_dataset_fields,
)
from feedbax.contracts.studio_analyze import (
    StudioChoice, StudioCoordinateChoice, StudioDependentChoices, StudioDirectSettingChoices, StudioListedValues,
    StudioMemberChoices, StudioNameChoices, StudioRunValues, StudioSettingChoices, StudioValueChoices,
)
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.planner.model_state import state_name
from feedbax.planner.project_plan import PlannedAnalyzeRun
from feedbax.plugins.declarations import UnknownDeclaration
from feedbax.web.services.value_lists import UNNAMED, ValueLists, named_members


def setting_choices(
    analysis: AnalysisDocument, registry: OperationRegistry, row: PlannedAnalyzeRun,
    models: list[ModelDocument], authority: ModelRegistryPorts, lists: ValueLists,
) -> dict[str, dict[str, StudioSettingChoices]]:
    """Each operation element's choices for the settings its inputs declare: a dataset selector's from the port its
    input is bound to, a Model selector's from the members Plan lists for the element. A setting whose input is
    unbound or unplanned has none."""
    result: dict[str, dict[str, StudioSettingChoices]] = {}
    for name, operation in analysis.operations.items():
        try:
            registered = registry.resolve(operation.operation).value
        except UnknownDeclaration:
            continue
        choices: dict[str, StudioSettingChoices] = {}
        bound = {}
        for role, expected in registered.definition.inputs.items():
            if isinstance(expected, ModelPort):
                planned = row.model_selector_choices.get(name, {})
                choices.update({setting: StudioNameChoices(kind=kind, choices=[
                    StudioChoice(value=value, label=label) for value, label in planned.get(setting, ())
                ]) for setting, kind in expected.selectors.items()})
            source = operation.inputs.get(role)
            if not isinstance(expected, DatasetInputPort) or source is None:
                continue
            port = (
                row.dataset_inputs.get(source.input) if isinstance(source, StepInput)
                else row.dataset_outputs.get(source.element, {}).get(source.product)
            )
            if port is None:
                continue
            bound[role] = (expected, port)
            choices.update(_port_choices(registered, expected, port, models, authority, lists))
        for expected, port in bound.values():
            for setting, selector in expected.selectors.items():
                if not isinstance(selector, DependentDatasetSelector):
                    continue
                role, kind = registered.named_settings[selector.setting]
                direct = choices.get(selector.setting)
                if isinstance(direct, StudioNameChoices):
                    names = tuple(choice.value for choice in direct.choices if isinstance(choice.value, str))
                else:
                    names = tuple(named_fields(bound[role][1], kind)) if role in bound else ()
                predicate = registered.choice_predicates[setting]
                choices[setting] = StudioDependentChoices(kind="by_setting", setting=selector.setting, by_value={
                    value: _selector_choices(selector.selector, port, lists, partial(predicate, value))
                    for value in names
                })
        if choices:
            result[name] = choices
    return result


def _port_choices(
    registered: RegisteredOperation, expected: DatasetInputPort, port: DatasetPort, models: list[ModelDocument],
    authority: ModelRegistryPorts, lists: ValueLists,
) -> dict[str, StudioSettingChoices]:
    choices: dict[str, StudioSettingChoices] = {}
    for setting, required in expected.for_dimensions(port.dimensions).selected_variables.items():
        choices[setting] = StudioNameChoices(kind="variable", choices=[
            StudioChoice(value=name, label=label) for name, field in port.variables.items()
            if _fits(registered, setting, expected, name, field, required)
            and (label := _variable_label(name, field, models, authority)) is not None
        ])
    if isinstance(expected.takes, WholeDimensions):
        choices[expected.takes.parameter] = StudioNameChoices(kind="dimensions", choices=_dimensions(port))
    for setting, selector in expected.selectors.items():
        if not isinstance(selector, DependentDatasetSelector):
            choices[setting] = _selector_choices(selector, port, lists)
    return choices


def _selector_choices(
    selector: DirectDatasetSelector | CoordinateValues, port: DatasetPort, lists: ValueLists,
    predicate: Callable[[FieldDescriptor], bool] | None = None,
) -> StudioDirectSettingChoices:
    if isinstance(selector, CoordinateValues):
        field = port.coordinates.get(selector.coordinate)
        return StudioMemberChoices(kind="coordinate_values", values=(
            _values(field, port.value_labels.get(selector.coordinate, UNNAMED), lists) if field is not None
            else StudioListedValues(kind="listed", values=lists.choices([]))
        ))
    fields = [(name, field) for name, field in named_fields(port, selector).items()
              if field.label and (predicate is None or predicate(field))
              and (selector != "coordinate_value" or field.step is None)]
    if selector == "coordinate_value":
        return StudioValueChoices(kind=selector, coordinates=[
            StudioCoordinateChoice(value=name, label=field.label, values=_values(field, port.value_labels.get(name, UNNAMED), lists))
            for name, field in fields
        ])
    return StudioNameChoices(kind=selector, choices=[StudioChoice(value=name, label=field.label) for name, field in fields])


def _fits(
    registered: RegisteredOperation, setting: str, expected: DatasetInputPort, name: str,
    actual: FieldDescriptor, required: FieldDescriptor,
) -> bool:
    if setting in registered.variable_refusals:
        return registered.variable_problem(setting, name, actual) is None
    if expected.schema_ids == "any":
        return actual.dtype is None or required.dtype is None or actual.dtype == required.dtype
    try:
        require_dataset_fields({name: actual}, {name: chosen_field(name, required)})
    except ValueError:
        return False
    return True


def _variable_label(
    name: str, field: FieldDescriptor, models: list[ModelDocument], authority: ModelRegistryPorts,
) -> str | None:
    labels = {label for model in models if (label := state_name(model, name, authority)) is not None}
    if len(labels) == 1:
        return labels.pop()
    return field.label or field.quantity


def _dimensions(port: DatasetPort) -> list[StudioChoice]:
    """The port's dimensions that a labelled coordinate of the same name describes, in the order fields use them."""
    return [
        StudioChoice(value=dim, label=coordinate.label) for dim, coordinate in named_fields(port, "dimension").items()
        if coordinate.label
    ]


def _values(
    field: FieldDescriptor, names: Mapping[str, str], lists: ValueLists,
) -> StudioListedValues | StudioRunValues:
    """A coordinate's planned values; where a port declares the coordinate without its values but Plan labels its
    members, the labelled members."""
    if field.inline_values is None and not names and field.dtype != "bool":
        dtype = "integer" if field.dtype == "int" else "real" if field.dtype == "float" else "id"
        return StudioRunValues(kind="at_run", dtype=dtype, units=field.units)
    at = lists.once(_listed_values, field, names)
    return StudioListedValues(kind="listed", values=lists.choices([]) if at is None else at)


def _listed_values(field: FieldDescriptor, names: Mapping[str, str]) -> list[StudioChoice]:
    if field.inline_values is not None:
        return list(_named_values(field, names))
    if names:
        return named_members(field, names)
    return [StudioChoice(value=value, label=canonical_json_v2_bytes(value).decode()) for value in (False, True)]


def _named_values(field: FieldDescriptor, names: Mapping[str, str]) -> Iterable[StudioChoice]:
    """Each distinct value under its planned member label, or a number as written with its units. A text value
    with no label is an id, and is not offered."""
    unit = field.units if field.units and field.units != "1" else None
    seen: set[str] = set()
    for value in field.inline_values or ():
        if (key := str(value)) in seen:
            continue
        seen.add(key)
        if (label := names.get(key)) is not None:
            yield StudioChoice(value=value, label=label)
        elif not isinstance(value, str):
            text = canonical_json_v2_bytes(value).decode()
            yield StudioChoice(value=value, label=" ".join(part for part in (text, unit) if part))
