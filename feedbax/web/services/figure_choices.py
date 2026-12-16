"""Figure authoring choices projected from the ports that Plan validates."""

from collections.abc import Mapping

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.figure_document import (
    FigureBindingKind, FigureDocument, figure_binding_errors, figure_binding_refusal, figure_field_label,
    figure_member_label, layer_bindings, planned_figure_binding,
)
from feedbax.contracts.member_stack import MEMBER
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.studio_analyze import (
    StudioChoice, StudioCoordinateChoice, StudioFigureBinding, StudioFigureBindingAtRun, StudioFigureBindingName,
    StudioFigureBindingProblem, StudioFigureCoordinateName, StudioFigureCoordinateProblem, StudioFigurePort,
    StudioFigureSelectionCoordinate, StudioListedValues, StudioRunValues,
)
from feedbax.web.services.value_lists import UNNAMED, ValueLists, port_field


def authoring_dataset_port[P: DatasetPort](port: P) -> P:
    """Project the named fields that can be authored from a full planned port."""
    return port.model_copy(update={"coordinates": {
        name: field for name, field in port.coordinates.items() if field.stack_kind != "step_identity"
    }})


def _selection_values(
    field: FieldDescriptor, names: Mapping[str, str], lists: ValueLists,
) -> StudioListedValues | StudioRunValues | None:
    if field.inline_values is None and field.dtype in ("int", "float"):
        return StudioRunValues(kind="at_run", dtype="integer" if field.dtype == "int" else "real", units=field.units)
    at = lists.once(_listed_values, field, names)
    return None if at is None else StudioListedValues(kind="listed", values=at)


def _listed_values(field: FieldDescriptor, names: Mapping[str, str]) -> list[StudioChoice]:
    values = field.inline_values
    if values is None:
        values = (False, True) if field.dtype == "bool" else tuple(names)
    listed = {}
    for value in values:
        if value is not None and not isinstance(value, (str, int, float, bool)):
            continue
        # Values are one choice where `matches_coordinate_value` says they match.
        if (at := (isinstance(value, bool), value)) not in listed and (
            label := figure_member_label(field, value, names)
        ) is not None:
            listed[at] = StudioChoice(value=value, label=label)
    return list(listed.values())


def figure_port(port: DatasetPort, lists: ValueLists) -> StudioFigurePort:
    coords = port.coordinates
    fields = port.variables | coords

    def names(kind: FigureBindingKind) -> list[StudioChoice]:
        return [
            StudioChoice(value=name, label=figure_field_label(name, field)) for name, field in fields.items()
            if figure_binding_refusal(kind, name, fields, coords) is None
        ]

    selection = [
        StudioCoordinateChoice(value=name, label=figure_field_label(name, field), values=values)
        for name, field in coords.items()
        if figure_binding_refusal("selection", name, fields, coords) is None
        and (values := _selection_values(field, port.value_labels.get(name, UNNAMED), lists)) is not None
    ]
    index_selection = names("index_selection")
    naming = {choice.value for choice in [*selection, *index_selection]}
    member = coords.get(MEMBER)
    dimensions = {
        dim: dim if dim in naming else MEMBER
        for field in fields.values() for dim in field.dims
        if dim in naming or (MEMBER in naming and member is not None and dim in member.dims)
    }
    return StudioFigurePort(
        fields={name: port_field(field) for name, field in fields.items()}, dimensions=dimensions, selection=selection, index_selection=index_selection,
        group=names("group"), position=names("position"),
        continuous_color=names("continuous_color"), ordinal_color=names("ordinal_color"),
        line_dash=names("line_dash"),
    )


def figure_bindings(
    figure: FigureDocument, schemas: Mapping[str, DatasetPort], *, plan_problems: Mapping[str, str] | None = None,
) -> dict[str, StudioFigureBinding]:
    """The same planned binding decisions, under each stored field's authoring pointer."""
    problems = {error.path: str(error) for error in figure_binding_errors(figure, schemas)}
    plan_problems = plan_problems or {}
    result = {}
    for layer in figure.layers:
        port = schemas.get(layer.role)
        for binding in layer_bindings(figure, layer):
            address = pointer(binding.path)
            coordinate: StudioFigureSelectionCoordinate | None = None
            if binding.kind in ("selection", "index_selection"):
                assert isinstance(binding.name, str)
                if port is None:
                    coordinates = {}
                    refusal = "Connect a dataset to this role."
                else:
                    coordinates = port.coordinates
                    refusal = figure_binding_refusal(binding.kind, binding.name, port.variables | coordinates, coordinates)
                if refusal is None:
                    coordinate = StudioFigureCoordinateName(
                        kind="named", label=figure_field_label(binding.name, coordinates[binding.name]),
                    )
                else:
                    coordinate = StudioFigureCoordinateProblem(kind="problem", detail=plan_problems.get(address, refusal))
            if port is None:
                result[address] = StudioFigureBindingProblem(
                    kind="problem", detail="Connect a dataset to this role.", coordinate=coordinate,
                )
                continue
            label, refusal = planned_figure_binding(port, binding)
            if problem := plan_problems.get(address) or problems.get(".".join(binding.path), refusal):
                result[address] = StudioFigureBindingProblem(kind="problem", detail=problem, coordinate=coordinate)
            elif label is not None:
                result[address] = StudioFigureBindingName(kind="named", label=label, coordinate=coordinate)
            else:
                result[address] = StudioFigureBindingAtRun(kind="at_run", coordinate=coordinate)
    return result
