"""The choices an Analyze operation's settings offer, from the element's planned input ports."""

from collections.abc import Callable, Sequence
from functools import partial

from feedbax.analysis.operations import OperationRegistry, RegisteredOperation
from feedbax.analysis.selector_settings import named_fields
from feedbax.contracts.analysis_document import AnalysisDocument, DatasetSource, OperationElement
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
from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.planner.model_state import state_name
from feedbax.planner.project_plan import PlannedAnalyzeRun
from feedbax.plugins.declarations import UnknownDeclaration
from feedbax.web.services.value_lists import ValueLists, bound_port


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
            port = bound_port(row, source)
            if port is None:
                continue
            bound[role] = (expected, port)
            choices.update(_port_choices(registered, expected, port, source, operation, models, authority, lists))
        for role, (expected, port) in bound.items():
            for setting, selector in expected.selectors.items():
                if not isinstance(selector, DependentDatasetSelector):
                    continue
                named, kind = registered.named_settings[selector.setting]
                direct = choices.get(selector.setting)
                if isinstance(direct, StudioNameChoices):
                    names = tuple(choice.value for choice in direct.choices if isinstance(choice.value, str))
                else:
                    names = tuple(named_fields(bound[named][1], kind)) if named in bound else ()
                predicate = registered.choice_predicates[setting]
                stored = _stored_values(operation, setting)
                choices[setting] = StudioDependentChoices(kind="by_setting", setting=selector.setting, by_value={
                    value: _selector_choices(
                        selector.selector, port, operation.inputs[role], stored, lists, partial(predicate, value),
                    )
                    for value in names
                })
        if choices:
            result[name] = choices
    return result


def _port_choices(
    registered: RegisteredOperation, expected: DatasetInputPort, port: DatasetPort, source: DatasetSource,
    operation: OperationElement, models: list[ModelDocument], authority: ModelRegistryPorts, lists: ValueLists,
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
            choices[setting] = _selector_choices(
                selector, port, source, _stored_values(operation, setting), lists,
            )
    return choices


def _selector_choices(
    selector: DirectDatasetSelector | CoordinateValues, port: DatasetPort, source: DatasetSource,
    stored: Sequence[object], lists: ValueLists,
    predicate: Callable[[FieldDescriptor], bool] | None = None,
) -> StudioDirectSettingChoices:
    if isinstance(selector, CoordinateValues):
        return StudioMemberChoices(
            kind="coordinate_values", values=_values(port, source, selector.coordinate, lists, stored),
        )
    fields = [(name, field) for name, field in named_fields(port, selector).items()
              if field.label and (predicate is None or predicate(field))
              and (selector != "coordinate_value" or field.step is None)]
    if selector == "coordinate_value":
        return StudioValueChoices(kind=selector, coordinates=[
            StudioCoordinateChoice(value=name, label=field.label, values=_values(port, source, name, lists, stored))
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
    port: DatasetPort, source: DatasetSource, name: str, lists: ValueLists, stored: Sequence[object],
) -> StudioListedValues | StudioRunValues:
    """A coordinate's planned values; where a port declares the coordinate without its values but Plan labels its
    members, the labelled members."""
    field = port.coordinates.get(name)
    if field is not None and field.inline_values is None and not port.value_labels.get(name) and field.dtype != "bool":
        dtype = "integer" if field.dtype == "int" else "real" if field.dtype == "float" else "id"
        return StudioRunValues(kind="at_run", dtype=dtype, units=field.units)
    return lists.listed(port, source, name, stored)


def _stored_values(operation: OperationElement, setting: str) -> list[object]:
    """The scalars ``operation`` holds in the setting that has ``setting``, whatever class or list holds them."""
    def scalars(value: object) -> list[object]:
        if isinstance(value, dict):
            return [scalar for part in value.values() for scalar in scalars(part)]
        return [scalar for part in value for scalar in scalars(part)] if isinstance(value, (list, tuple)) else [value]

    return scalars(operation.params.get(setting.split(".")[0]))
