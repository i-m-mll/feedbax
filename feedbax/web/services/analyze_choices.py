"""The choices an Analyze operation's settings offer, from the element's planned input ports."""

from collections.abc import Callable, Iterable, Mapping

from feedbax.contracts.analysis_document import AnalysisDocument, DatasetSource, StepInput
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.operation import (
    DatasetInputPort, DatasetPort, DatasetSelector, OperationDefinition, WholeDimensions, require_dataset_fields,
)
from feedbax.contracts.semantic_values import model_state_address
from feedbax.contracts.studio_analyze import (
    StudioChoice, StudioCoordinateChoice, StudioListedValues, StudioNameChoices, StudioRunValues, StudioSettingChoices,
    StudioValueChoices,
)
from feedbax.contracts.studio_figure import FigureTaskNames
from feedbax.contracts.studio_place import task_start
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.planner.figure_names import shared_task_names, source_task_names
from feedbax.planner.project_plan import PlannedAnalyzeRun, PlannedRow, RunKey


type ValueNames = Mapping[str, Mapping[str, str]]


def setting_choices(
    analysis: AnalysisDocument, definitions: Mapping[str, OperationDefinition], row: PlannedAnalyzeRun,
    plan_row: Callable[[RunKey], PlannedRow | None], models: list[ModelDocument],
) -> dict[str, dict[str, StudioSettingChoices]]:
    """Each operation element's choices for the settings its dataset inputs declare, read from the port its input
    is bound to; a setting whose input is unbound or unplanned has none."""
    names = source_task_names(plan_row)

    def source_names(source: DatasetSource) -> FigureTaskNames:
        if isinstance(source, StepInput):
            return shared_task_names(
                names(binding.element or binding.producer) for binding in row.inputs.get(source.input, ())
            )
        return shared_task_names(names(element.key) for element in row.requests(source.element))

    result: dict[str, dict[str, StudioSettingChoices]] = {}
    for name, operation in analysis.operations.items():
        definition = definitions.get(operation.operation)
        if definition is None:
            continue
        choices: dict[str, StudioSettingChoices] = {}
        for role, expected in definition.inputs.items():
            source = operation.inputs.get(role)
            if not isinstance(expected, DatasetInputPort) or source is None:
                continue
            port = (
                row.dataset_inputs.get(source.input) if isinstance(source, StepInput)
                else row.dataset_outputs.get(source.element, {}).get(source.product)
            )
            if port is None:
                continue
            choices.update(_port_choices(expected, port, source_names(source).coordinates, models))
        if choices:
            result[name] = choices
    return result


def _port_choices(
    expected: DatasetInputPort, port: DatasetPort, values: ValueNames, models: list[ModelDocument],
) -> dict[str, StudioSettingChoices]:
    choices: dict[str, StudioSettingChoices] = {}
    for setting, required in expected.for_dimensions(port.dimensions).selected_variables.items():
        choices[setting] = StudioNameChoices(kind="variable", choices=[
            StudioChoice(value=name, label=label) for name, field in port.variables.items()
            if _fits(expected, field, required) and (label := _variable_label(name, field, models)) is not None
        ])
    if isinstance(expected.takes, WholeDimensions):
        choices[expected.takes.parameter] = StudioNameChoices(kind="dimensions", choices=_dimensions(port))
    for setting, selector in expected.selectors.items():
        choices[setting] = _selector_choices(selector, port, values)
    return choices


def _selector_choices(selector: DatasetSelector, port: DatasetPort, values: ValueNames) -> StudioSettingChoices:
    match selector:
        case "dimension" | "dimensions":
            return StudioNameChoices(kind=selector, choices=_dimensions(port))
        case "coordinates":
            return StudioNameChoices(kind="coordinates", choices=[
                StudioChoice(value=name, label=field.label) for name, field in port.coordinates.items() if field.label
            ])
        case "coordinate_value":
            return StudioValueChoices(kind="coordinate_value", coordinates=[
                StudioCoordinateChoice(value=name, label=field.label, values=_values(field, values.get(name, {})))
                for name, field in port.coordinates.items() if field.label
            ])


def _fits(expected: DatasetInputPort, actual: FieldDescriptor, required: FieldDescriptor) -> bool:
    if expected.schema_ids == "any":
        return actual.dtype is None or required.dtype is None or actual.dtype == required.dtype
    try:
        require_dataset_fields({"field": actual}, {"field": required})
    except ValueError:
        return False
    return True


def _variable_label(name: str, field: FieldDescriptor, models: list[ModelDocument]) -> str | None:
    if name.startswith("/v1/model/state/"):
        address = model_state_address(name)
        labels = {task_start(model, address).name for model in models}
        if len(labels) == 1:
            return labels.pop()
    return field.label or field.quantity


def _dimensions(port: DatasetPort) -> list[StudioChoice]:
    """The port's dimensions that a labelled coordinate of the same name describes, in the order fields use them."""
    dims = dict.fromkeys(dim for fields in (port.variables, port.coordinates) for field in fields.values() for dim in field.dims)
    return [
        StudioChoice(value=dim, label=coordinate.label) for dim in dims
        if (coordinate := port.coordinates.get(dim)) is not None and coordinate.label
    ]


def _values(field: FieldDescriptor, names: Mapping[str, str]) -> StudioListedValues | StudioRunValues:
    if field.inline_values is None:
        return StudioRunValues(kind="at_run", numeric=field.dtype in ("int", "float"))
    return StudioListedValues(kind="listed", values=list(_named_values(field, names)))


def _named_values(field: FieldDescriptor, names: Mapping[str, str]) -> Iterable[StudioChoice]:
    """Each distinct value under its name from the Task's names, or a number as written with its units. A text
    value the Task does not name is an id, and is not offered."""
    unit = field.units if field.units and field.units != "1" else None
    seen: set[str] = set()
    for value in field.inline_values or ():
        text = value if isinstance(value, str) else canonical_json_v2_bytes(value).decode()
        if text in seen:
            continue
        seen.add(text)
        if (label := names.get(text)) is not None:
            yield StudioChoice(value=value, label=label)
        elif not isinstance(value, str):
            yield StudioChoice(value=value, label=" ".join(part for part in (text, unit) if part))
