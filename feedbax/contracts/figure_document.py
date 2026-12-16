"""Authored figure layers and encodings over labelled datasets."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from string import Formatter
from typing import Annotated, Generic, Literal, TypeVar, get_args

from pydantic import AfterValidator, Field, JsonValue, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from feedbax.contracts.identity import derived_once
from feedbax.contracts.base import SharedModel, StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import CoordinateScalar, DatasetDescriptor, FieldDescriptor, Name
from feedbax.contracts.figure_layout import AxisLabels, ComparisonGridParams, FigureView, PanelAxis
from feedbax.contracts.member_stack import MEMBER
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.project_inputs import NonemptyText
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.stored_members import StoredMembers, keyed_members, project_member
from feedbax.plugins.declarations import validate_declaration_key


FIGURE_DOCUMENT_SCHEMA = "feedbax.figure_document.v1"
STORED_FIGURE_DOCUMENT_SCHEMA_ID = "feedbax.figure_document.v2"


def is_figure_document_pin(payload: object) -> bool:
    """Recognize the pin fields reserved by a named figure payload."""
    return isinstance(payload, dict) and bool(payload.keys() & {"path", "sha256"})


class IndexSelection(SharedModel):
    index: Annotated[StrictInt, Field(ge=0)]


Selection = CoordinateScalar | IndexSelection


def matches_coordinate_value(value: JsonValue, choice: CoordinateScalar) -> bool:
    return value == choice and isinstance(value, bool) == isinstance(choice, bool)


class VariableBinding(SharedModel):
    variable: Name
    select: dict[Name, Selection] = Field(default_factory=dict)


Encoding = Name | VariableBinding
PaletteNumber = Annotated[StrictFloat, Field(allow_inf_nan=False)]
PaletteValue = StrictStr | StrictBool | StrictInt | PaletteNumber
ContinuousPalette = Literal["viridis", "cividis", "plasma", "turbo"]
OrdinalPalette = Literal["category10", "plotly", "dark24"]


class ColorEncoding(SharedModel):
    """One field value per plotted group, drawn on a named figure scale."""

    field: Encoding
    scale: Name


class ContinuousColorScale(SharedModel):
    kind: Literal["continuous"]
    palette: ContinuousPalette = "viridis"
    domain: tuple[PaletteNumber, PaletteNumber] | None = None
    title: str | None = None
    legend: bool = True

    @model_validator(mode="after")
    def _check_domain(self) -> ContinuousColorScale:
        if self.domain is not None and self.domain[0] >= self.domain[1]:
            raise ValueError("A continuous color domain needs increasing bounds.")
        return self


class OrdinalColorScale(SharedModel):
    kind: Literal["ordinal"]
    palette: OrdinalPalette = "category10"
    domain: Annotated[tuple[PaletteValue, ...], Field(min_length=1)] | None = None
    title: str | None = None
    legend: bool = True

    @model_validator(mode="after")
    def _check_domain(self) -> OrdinalColorScale:
        if self.domain is not None and len({ordinal_key(value) for value in self.domain}) != len(self.domain):
            raise ValueError("An ordinal color domain needs distinct values.")
        return self


ColorScale = Annotated[ContinuousColorScale | OrdinalColorScale, Field(discriminator="kind")]


def ordinal_key(value: PaletteValue) -> tuple[bool, PaletteValue]:
    """A Boolean category is distinct from a numerical one."""
    return isinstance(value, bool), value


class PositionEncodings(SharedModel):
    x: Encoding
    y: Encoding
    color: ColorEncoding | None = Field(default=None, exclude_if=lambda value: value is None)


class LineEncodings(PositionEncodings):
    line_dash: Encoding | None = Field(default=None, exclude_if=lambda value: value is None)


class TrajectoryEncodings(LineEncodings):
    z: Encoding | None = Field(default=None, exclude_if=lambda value: value is None)


class BandEncodings(PositionEncodings):
    lower: Encoding
    upper: Encoding


class ErrorBounds(SharedModel):
    """Absolute bounds of the error bar around a point's y sample."""

    lower: Encoding
    upper: Encoding


class PointsEncodings(PositionEncodings):
    error_y: ErrorBounds | None = None


ReferenceValue = Encoding | Annotated[StrictFloat, Field(allow_inf_nan=False)]


class RuleEncodings(SharedModel):
    axis: Literal["x", "y"]
    at: ReferenceValue


class SpanEncodings(SharedModel):
    axis: Literal["x", "y"]
    start: ReferenceValue
    end: ReferenceValue


LineDash = Literal["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
LINE_DASH_STYLES: tuple[LineDash, ...] = get_args(LineDash)


class LineStyle(SharedModel):
    label: str | None = None
    color: str | None = None
    line_dash: LineDash | None = None
    line_width: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    showlegend: bool | None = None


class BandStyle(LineStyle):
    band_alpha: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)


class PointsStyle(LineStyle):
    marker_size: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class SpanStyle(LineStyle):
    fill_alpha: float = Field(default=0.15, ge=0, le=1, allow_inf_nan=False)


class _Layer(SharedModel):
    role: Name
    panel: Name
    select: dict[Name, Selection] = Field(default_factory=dict)
    group: tuple[Name, ...] = ()
    """The grouping coordinates. Member grouping splits a dataset stack and leaves a single dataset whole."""


class _NamedFigureMember(SharedModel):
    name: Name


class StoredLineLayer(_Layer):
    mark: Literal["line"]
    encode: LineEncodings
    style: LineStyle = Field(default_factory=LineStyle)


class StoredTrajectoryLayer(_Layer):
    """A two-dimensional path or a three-dimensional path when z is encoded."""

    mark: Literal["trajectory"]
    encode: TrajectoryEncodings
    style: LineStyle = Field(default_factory=LineStyle)


class StoredBandLayer(_Layer):
    mark: Literal["band"]
    encode: BandEncodings
    style: BandStyle = Field(default_factory=BandStyle)


class StoredPointsLayer(_Layer):
    mark: Literal["points"]
    encode: PointsEncodings
    style: PointsStyle = Field(default_factory=PointsStyle)


class StoredRuleLayer(_Layer):
    """One reference position across the other axis of its panel."""

    mark: Literal["rule"]
    encode: RuleEncodings
    style: LineStyle = Field(default_factory=LineStyle)


class StoredSpanLayer(_Layer):
    """One shaded interval across the other axis of its panel."""

    mark: Literal["span"]
    encode: SpanEncodings
    style: SpanStyle = Field(default_factory=SpanStyle)


StoredFigureLayer = Annotated[
    StoredLineLayer | StoredTrajectoryLayer | StoredBandLayer | StoredPointsLayer | StoredRuleLayer | StoredSpanLayer,
    Field(discriminator="mark"),
]


class LineLayer(StoredLineLayer, _NamedFigureMember):
    pass


class TrajectoryLayer(StoredTrajectoryLayer, _NamedFigureMember):
    pass


class BandLayer(StoredBandLayer, _NamedFigureMember):
    pass


class PointsLayer(StoredPointsLayer, _NamedFigureMember):
    pass


class RuleLayer(StoredRuleLayer, _NamedFigureMember):
    pass


class SpanLayer(StoredSpanLayer, _NamedFigureMember):
    pass


FigureLayer = Annotated[
    LineLayer | TrajectoryLayer | BandLayer | PointsLayer | RuleLayer | SpanLayer, Field(discriminator="mark"),
]


def is_spatial_layer(layer: FigureLayer) -> bool:
    return isinstance(layer, TrajectoryLayer) and layer.encode.z is not None


def color_encoding(layer: FigureLayer) -> ColorEncoding | None:
    return layer.encode.color if isinstance(layer.encode, PositionEncodings) else None


def dash_encoding(layer: FigureLayer) -> Encoding | None:
    return layer.encode.line_dash if isinstance(layer.encode, LineEncodings) else None


def dash_coordinate(layer: FigureLayer) -> Name | None:
    encoding = dash_encoding(layer)
    return encoding.variable if isinstance(encoding, VariableBinding) else encoding


def label_fields(layer: FigureLayer) -> dict[str, bool]:
    """The fields the layer's label prints, each with whether it prints one plainly (with no format or conversion)."""
    if layer.style.label is None:
        return {}
    fields: dict[str, bool] = {}
    for _, field, specification, conversion in Formatter().parse(layer.style.label):
        if field is not None:
            name = field.partition(".")[0].partition("[")[0]
            fields[name] = fields.get(name, False) or not (specification or conversion)
    return fields


def _label_error(layer: FigureLayer) -> FigureBindingError | None:
    printed = set(layer.group) | {dash_coordinate(layer)}
    if unknown := [name for name in label_fields(layer) if name not in printed]:
        return FigureBindingError(
            f"layers.{layer.name}.style.label",
            f"The label names {', '.join(map(repr, unknown))}, which the layer does not group by.",
        )
    return None


class StoredFigurePanel(SharedModel):
    row: Annotated[StrictInt, Field(gt=0)]
    col: Annotated[StrictInt, Field(gt=0)]
    title: str | None = None
    axes_labels: AxisLabels | None = None
    x_axis: PanelAxis | None = None
    y_axis: PanelAxis | None = None
    z_axis: PanelAxis | None = Field(default=None, exclude_if=lambda value: value is None)


class FigurePanel(StoredFigurePanel, _NamedFigureMember):
    pass


class FigureDocumentView(FigureView, ComparisonGridParams):
    """Authored whole-figure and grid settings."""


_Layout = TypeVar("_Layout")
_Layers = TypeVar("_Layers")


class _FigureFields(SharedModel, Generic[_Layout, _Layers]):
    data: tuple[Name, ...] = Field(min_length=1)
    layout: _Layout = Field(min_length=1)
    layers: _Layers = Field(min_length=1)
    theme: Name = "plotly_white"
    color_scales: dict[Name, ColorScale] = Field(default_factory=dict, exclude_if=lambda value: not value)
    view: FigureDocumentView = Field(default_factory=FigureDocumentView)
    caption: str | None = None


class FigureDocument(_FigureFields[tuple[FigurePanel, ...], tuple[FigureLayer, ...]]):
    """One lowered figure composed of dataset-bound marks in rendering order."""

    schema_version: Literal["feedbax.figure_document.v1"] = FIGURE_DOCUMENT_SCHEMA

    @model_validator(mode="after")
    def _check_layout(self) -> FigureDocument:
        panels = {panel.name for panel in self.layout}
        cells = {(panel.row, panel.col) for panel in self.layout}
        if len(panels) != len(self.layout) or len(cells) != len(self.layout):
            raise ValueError("Figure panels require distinct names and grid cells.")
        if len(set(self.data)) != len(self.data):
            raise ValueError("Figure data roles must be distinct.")
        if len({layer.name for layer in self.layers}) != len(self.layers):
            raise ValueError("Figure layer names must be distinct.")
        spatial = {layer.panel for layer in self.layers if is_spatial_layer(layer)}
        for panel in self.layout:
            if panel.name not in spatial and (panel.z_axis is not None or getattr(panel.axes_labels, "z", None) is not None):
                raise ValueError(f"Panel {panel.name!r} needs a trajectory with z to use a z axis.")
        for layer in self.layers:
            if layer.panel not in panels or layer.role not in self.data:
                raise ValueError(f"Layer {layer.name!r} requires a declared panel and data role.")
            if len(set(layer.group)) != len(layer.group):
                raise ValueError(f"Layer {layer.name!r} repeats a group coordinate.")
            if layer.panel in spatial and not is_spatial_layer(layer):
                raise ValueError(f"Layer {layer.name!r} must be a trajectory with z in its 3D panel.")
            if (color := color_encoding(layer)) is not None:
                if color.scale not in self.color_scales:
                    raise ValueError(f"Layer {layer.name!r} names unknown color scale {color.scale!r}.")
                if layer.style.color is not None:
                    raise ValueError(f"Layer {layer.name!r} cannot set a fixed color and a color encoding.")
        return self


_FIGURE_LAYER_MODELS = {
    "line": (StoredLineLayer, LineLayer),
    "trajectory": (StoredTrajectoryLayer, TrajectoryLayer),
    "band": (StoredBandLayer, BandLayer),
    "points": (StoredPointsLayer, PointsLayer),
    "rule": (StoredRuleLayer, RuleLayer),
    "span": (StoredSpanLayer, SpanLayer),
}


class StoredFigureDocument(_FigureFields[StoredMembers[StoredFigurePanel], StoredMembers[StoredFigureLayer]]):
    """An authored figure whose panel and layer keys define identity and rendering order."""

    @derived_once
    def lower(self) -> FigureDocument:
        return project_member(
            self, FigureDocument,
            layout=tuple(project_member(panel, FigurePanel, name=key) for key, panel in self.layout.items()),
            layers=tuple(
                project_member(layer, _FIGURE_LAYER_MODELS[layer.mark][1], name=key)
                for key, layer in self.layers.items()
            ),
        )

    @classmethod
    def from_lowered(cls, figure: FigureDocument) -> StoredFigureDocument:
        return project_member(
            figure, cls,
            layout=keyed_members((panel.name, project_member(panel, StoredFigurePanel)) for panel in figure.layout),
            layers=keyed_members(
                (layer.name, project_member(layer, _FIGURE_LAYER_MODELS[layer.mark][0])) for layer in figure.layers
            ),
        )


FigureTemplateKey = Annotated[StrictStr, AfterValidator(validate_declaration_key)]


class FigureTemplateRef(StrictModel):
    """A figure generated from an installed declaration."""

    template: FigureTemplateKey
    settings: dict[str, JsonValue] = Field(default_factory=dict)


StoredFigureSource = StoredFigureDocument | FigureTemplateRef


PLOTLY_FIGURE_ROLE = "figure"
PLOTLY_MEDIA_TYPE = "application/vnd.feedbax.figure+json"


class PlotlyFigurePort(SharedModel):
    """Plan declaration for an eventual saved Plotly figure product."""

    kind: Literal["plotly_figure"] = "plotly_figure"


class FigureLayerOmission(StrictModel):
    layer: Name
    reason: NonemptyText


class PlotlyFigureProduct(StrictModel):
    """A saved figure object and the omissions declared by its producer."""

    content: ContentRef
    omitted_layers: tuple[FigureLayerOmission, ...] = ()

    @model_validator(mode="after")
    def _check_product(self) -> PlotlyFigureProduct:
        if (
            self.content.tree
            or self.content.size == 0
            or self.content.media_type != PLOTLY_MEDIA_TYPE
        ):
            raise ValueError("A Plotly figure requires a nonempty JSON content object.")
        if len({item.layer for item in self.omitted_layers}) != len(self.omitted_layers):
            raise ValueError("Each omitted figure layer requires one reason.")
        return self


def position_encodings(layer: FigureLayer) -> tuple[tuple[str, ReferenceValue], ...]:
    """Read the data channels that locate a mark, preserving paths for diagnostics."""
    match layer:
        case PointsLayer(encode=encoding):
            channels = (("x", encoding.x), ("y", encoding.y))
            if (bounds := encoding.error_y) is not None:
                return (*channels, ("error_y.lower", bounds.lower), ("error_y.upper", bounds.upper))
            return channels
        case RuleLayer(encode=encoding):
            return (("at", encoding.at),)
        case SpanLayer(encode=encoding):
            return (("start", encoding.start), ("end", encoding.end))
        case LineLayer(encode=encoding):
            return (("x", encoding.x), ("y", encoding.y))
        case TrajectoryLayer(encode=encoding):
            channels = (("x", encoding.x), ("y", encoding.y))
            return (*channels, ("z", encoding.z)) if encoding.z is not None else channels
        case BandLayer(encode=encoding):
            return (("x", encoding.x), ("y", encoding.y), ("lower", encoding.lower), ("upper", encoding.upper))


def layer_encodings(layer: FigureLayer) -> tuple[tuple[str, ReferenceValue], ...]:
    channels = position_encodings(layer)
    color = color_encoding(layer)
    if color is not None:
        channels = (*channels, ("color.field", color.field))
    if (dash := dash_encoding(layer)) is not None:
        channels = (*channels, ("line_dash", dash))
    return channels


class FigureBindingError(ValueError):
    def __init__(self, path: str, detail: str, *, parts: tuple[str, ...] | None = None):
        super().__init__(detail)
        self.path = path
        self.parts = parts


def dash_binding_error(path: str, count: int) -> FigureBindingError:
    return FigureBindingError(path, f"Line dash supports {len(LINE_DASH_STYLES)} distinct values; this binding has {count}.")


type FigureBindingKind = Literal[
    "position", "continuous_color", "ordinal_color", "line_dash", "group", "selection", "index_selection",
]


@dataclass(frozen=True)
class FigureBinding:
    path: tuple[str, ...]
    kind: FigureBindingKind
    name: str | float
    selection: Selection = None


def reads_trial_clock(layer: FigureLayer) -> bool:
    """Whether the layer draws a line, path or band per trial, which Mean draws on each trial's clock."""
    return "trial" in layer.group and isinstance(layer, LineLayer | TrajectoryLayer | BandLayer)


def layer_bindings(figure: FigureDocument, layer: FigureLayer) -> tuple[FigureBinding, ...]:
    """Each authored field or coordinate binding of the layer, with its authored path."""
    path = ("layers", layer.name)

    def selection(parts: tuple[str, ...], name: str, value: Selection) -> FigureBinding:
        kind = "index_selection" if isinstance(value, IndexSelection) else "selection"
        return FigureBinding((*parts, "select", name), kind, name, value)

    bindings = [FigureBinding((*path, "group", str(index)), "group", name) for index, name in enumerate(layer.group)]
    bindings.extend(selection(path, name, value) for name, value in layer.select.items())
    for channel, encoding in layer_encodings(layer):
        kind: FigureBindingKind = "position"
        if channel == "line_dash":
            kind = "line_dash"
        elif channel == "color.field":
            color = color_encoding(layer)
            assert color is not None
            scale = figure.color_scales[color.scale]
            kind = "continuous_color" if isinstance(scale, ContinuousColorScale) else "ordinal_color"
        parts = (*path, "encode", *channel.split("."))
        if isinstance(encoding, VariableBinding):
            bindings.append(FigureBinding(parts, kind, encoding.variable))
            bindings.extend(selection(parts, name, value) for name, value in encoding.select.items())
        else:
            bindings.append(FigureBinding(parts, kind, encoding))
    return tuple(bindings)


STEP_VALUE_STATED = "Choose a coordinate whose values are not steps."
"""The Problem of a setting that states a value of a step field: a step's number means nothing outside its request."""


def figure_field_label(name: str, field: FieldDescriptor) -> str:
    return field.label or field.quantity or (
        name.rsplit("/", 1)[-1].replace("~1", " ").replace("~0", "~").replace("_", " ").replace("-", " ").capitalize()
    )


def figure_binding_refusal(
    kind: FigureBindingKind, name: str, fields: Mapping[str, FieldDescriptor], coords: Mapping[str, FieldDescriptor],
) -> str | None:
    """Which field of a planned dataset a figure binding can name."""
    if name not in fields:
        return "Choose a field of this dataset."
    field = fields[name]
    if field.stack_kind == "step_identity":
        return "Choose Member to identify a stacked dataset member."
    if field.step is not None and kind == "selection":
        return STEP_VALUE_STATED
    quantity = kind in ("position", "continuous_color")
    label = figure_field_label(name, field)
    if field.stack_kind == "axis" and quantity and f"{name}.value" in coords:
        return f"Choose the value of {label} for this channel."
    if field.stack_kind == "axis_value" and not quantity:
        return f"Choose the categories of {label} for this binding."
    if kind in ("group", "selection", "index_selection", "line_dash") and name not in coords:
        return "Line dash requires a coordinate." if kind == "line_dash" else "Choose a coordinate."
    if kind in ("group", "selection", "index_selection", "line_dash") and not field.dims:
        if kind == "index_selection" or name != MEMBER:
            return f"{label} does not label a dimension."
    if kind == "continuous_color" and field.dtype not in ("int", "float"):
        return "A continuous color scale requires a numeric field."
    return None


def figure_member_label(
    field: FieldDescriptor, value: CoordinateScalar, names: Mapping[str, str],
) -> str | None:
    """A stored coordinate member's printed name, if Plan can give one."""
    if (label := names.get(str(value))) is not None:
        return label
    if not isinstance(value, str):
        value_text = canonical_json_v2_bytes(value).decode()
        return f"{value_text} {field.units}" if field.units not in (None, "1") else value_text
    return None


def planned_figure_binding(
    port: DatasetPort, binding: FigureBinding,
) -> tuple[str | None, str | None]:
    """A binding's printed name and its Plan refusal. Both are absent for a member known only at run."""
    name = binding.name
    if isinstance(name, float):
        return canonical_json_v2_bytes(name).decode(), None
    coords = port.coordinates
    fields = port.variables | coords
    if problem := figure_binding_refusal(binding.kind, name, fields, coords):
        return None, problem
    field = fields[name]
    label = figure_field_label(name, field)
    choice = binding.selection
    if isinstance(choice, IndexSelection):
        if (field.inline_values is not None and len(field.dims) == 1 and choice.index >= len(field.inline_values)
                or field.dims and all(dim in port.singleton_dimensions for dim in field.dims) and choice.index >= 1):
            return None, empty_coordinate_selection("", name, field).args[0]
    elif binding.kind == "selection":
        names = port.value_labels.get(name, {})
        listed = field.inline_values
        if listed is not None and not any(matches_coordinate_value(value, choice) for value in listed):
            return None, empty_coordinate_selection("", name, field).args[0]
        incompatible = (
            field.dtype == "bool" and not isinstance(choice, bool)
            or field.dtype == "int" and type(choice) is not int
            or field.dtype == "float" and type(choice) not in (int, float)
        )
        if listed is None and incompatible:
            return None, empty_coordinate_selection("", name, field).args[0]
        if (printed := figure_member_label(field, choice, names)) is not None:
            return printed, None
        return (None, None) if listed is None else (None, empty_coordinate_selection("", name, field).args[0])
    return label, None


def figure_binding_errors(
    figure: FigureDocument,
    schemas: Mapping[str, DatasetDescriptor | DatasetPort],
    *,
    binding_labels: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[FigureBindingError, ...]:
    """Check every figure layer against its declared fields without opening numerical tensors."""
    missing = set(figure.data) - schemas.keys()
    if missing:
        return (FigureBindingError("data", f"Missing figure data roles: {sorted(missing)}"),)
    errors = []
    for layer in figure.layers:
        if (error := _label_error(layer)) is not None:
            errors.append(error)
            continue
        schema = schemas[layer.role]
        if isinstance(schema, DatasetPort):
            refused = [
                FigureBindingError(".".join(binding.path), reason, parts=binding.path)
                for binding in layer_bindings(figure, layer)
                if (reason := planned_figure_binding(schema, binding)[1]) is not None
            ]
            if refused:
                errors.extend(refused)
                continue
        try:
            _validate_layer_dimensions(layer, schema, binding_labels=binding_labels)
        except FigureBindingError as error:
            errors.append(error)
    return tuple(errors)


def validate_figure_bindings(
    figure: FigureDocument,
    schemas: Mapping[str, DatasetDescriptor | DatasetPort],
    *,
    binding_labels: Mapping[str, Mapping[str, str]] | None = None,
) -> None:
    if errors := figure_binding_errors(figure, schemas, binding_labels=binding_labels):
        raise errors[0]


def _validate_layer_dimensions(
    layer: FigureLayer,
    schema: DatasetDescriptor | DatasetPort,
    *,
    binding_labels: Mapping[str, Mapping[str, str]] | None,
) -> None:
    path = f"layers.{layer.name}"
    if dash_encoding(layer) is not None and layer.style.line_dash is not None:
        raise FigureBindingError(path + ".style.line_dash", "Choose either a fixed line dash or a line dash encoding.")
    coords = schema.coords if isinstance(schema, DatasetDescriptor) else schema.coordinates
    if binding_labels is not None and (labels := binding_labels.get(layer.role)):
        coords = {name: field.model_copy(update={"label": labels[name]}) if name in labels else field
                  for name, field in coords.items()}
    sizes = schema.dimensions if isinstance(schema, DatasetDescriptor) else dict.fromkeys(schema.singleton_dimensions, 1)
    fields = schema.variables | coords
    stack, remaining = stack_coordinate_selections(layer.select, coords)
    if MEMBER in layer.group or stack:
        member = coords.get(MEMBER)
    else:
        member = None
    if member is not None:
        for name, choice in stack.items():
            field = coords[name]
            selection_path = path + f".select.{name}"
            if isinstance(choice, IndexSelection):
                dimension = _coordinate_axis(name, coords, sizes, (), selection_path)
                if dimension in sizes and choice.index >= sizes[dimension]:
                    raise empty_coordinate_selection(selection_path, name, field)
            elif field.inline_values is not None and not any(
                matches_coordinate_value(value, choice) for value in field.inline_values
            ):
                raise empty_coordinate_selection(selection_path, name, field)
        axes = set(member.dims)
        coords = {
            name: field.model_copy(update={"dims": kept})
            if len(field.dims) > 1 and (kept := tuple(dim for dim in field.dims if dim not in axes))
            else field
            for name, field in coords.items()
        }
    fixed = _validate_coordinates(remaining, coords, sizes, path + ".select", member.dims if member else ())
    grouped = {
        dimension for _, dimension in figure_group_order(
            tuple(name for name in layer.group if name != MEMBER), coords, sizes, fixed, path=path + ".group",
            positions={name: index for index, name in enumerate(layer.group)} if isinstance(schema, DatasetPort) else None,
        )
    }
    for channel, encoding in layer_encodings(layer):
        if isinstance(encoding, float):
            continue
        variable = encoding if isinstance(encoding, str) else encoding.variable
        if variable not in fields:
            raise FigureBindingError(
                f"{path}.encode.{channel}",
                f"Layer {layer.name!r} channel {channel!r} names unknown field {variable!r}.",
            )
        binding = f"{path}.encode.{channel}"
        selected = fixed | grouped
        if isinstance(encoding, VariableBinding):
            selected |= _validate_coordinates(
                encoding.select,
                coords,
                sizes,
                f"{path}.encode.{channel}.select",
                selected,
            )
        if variable in coords:
            _validate_coordinates((variable,), coords, sizes, f"{path}.encode.{channel}", selected)
        if channel == "line_dash":
            if variable not in coords:
                raise FigureBindingError(binding, "Line dash requires a coordinate.")
            values = coords[variable].inline_values
            if values is not None and not layer.select and not getattr(encoding, "select", None):
                count = len({ordinal_key(value) for value in values if value is not None})
                if count > len(LINE_DASH_STYLES):
                    raise dash_binding_error(binding, count)


def coordinate_dimension(
    field: FieldDescriptor, sizes: Mapping[str, int], *, fixed: Collection[str] = (),
) -> str | None:
    """The one dimension a coordinate labels: its only dimension, or its only one longer than one."""
    if len(field.dims) == 1:
        return field.dims[0]
    longer = [dim for dim in field.dims if sizes.get(dim, 2) != 1 and dim not in fixed]
    if len(longer) == 1:
        return longer[0]
    return field.dims[-1] if field.dims and not longer else None


def stack_coordinate_selections(
    selections: Mapping[str, Selection], coords: Mapping[str, FieldDescriptor],
) -> tuple[dict[str, Selection], dict[str, Selection]]:
    """Separate layer selections that choose members from those that act inside each member."""
    stack, remaining = {}, {}
    member = coords.get(MEMBER)
    dims = set(member.dims) if member is not None else set()
    for name, choice in selections.items():
        field = coords.get(name)
        if member is not None and (name == MEMBER or field is not None and field.dims and dims.issuperset(field.dims)):
            stack[name] = choice
        else:
            remaining[name] = choice
    return stack, remaining


def empty_coordinate_selection(path: str, name: str, field: FieldDescriptor) -> FigureBindingError:
    label = field.label or ("Member" if name == MEMBER else name)
    return FigureBindingError(path, f"No values of {label!r} match the selection.")


def _validate_coordinates(
    names: Mapping[str, Selection] | tuple[str, ...],
    coords: Mapping[str, FieldDescriptor],
    sizes: Mapping[str, int],
    path: str,
    fixed: Collection[str] = (),
) -> set[str]:
    resolved = set(fixed)
    for name in names:
        dimension = _coordinate_axis(name, coords, sizes, resolved, path)
        if isinstance(names, tuple) or isinstance(names[name], IndexSelection) or name == dimension:
            resolved.add(dimension)
    return resolved


def _coordinate_axis(
    name: str, coords: Mapping[str, FieldDescriptor], sizes: Mapping[str, int], fixed: Collection[str], path: str,
) -> str:
    if name not in coords:
        raise FigureBindingError(path, f"Unknown coordinate {name!r}.")
    field = coords[name]
    dimension = coordinate_dimension(field, sizes, fixed=fixed)
    if dimension is None:
        remaining = [dim for dim in field.dims if dim not in fixed and sizes.get(dim, 2) != 1]
        axes = ", ".join((coords[dim].label or dim) if dim in coords else dim for dim in remaining)
        raise FigureBindingError(
            path, f"Coordinate {field.label or name!r} still varies along {axes}. Select a member or group by an axis.",
        )
    return dimension


def figure_group_order(
    names: tuple[str, ...], coords: Mapping[str, FieldDescriptor], sizes: Mapping[str, int],
    fixed: Collection[str], *, path: str, positions: Mapping[str, int] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Group by independent axes before coordinates that depend on those axes."""
    pending = list(names)
    resolved = set(fixed)
    groups = []
    while pending:
        for name in pending:
            if (field := coords.get(name)) is not None and (
                dimension := coordinate_dimension(field, sizes, fixed=resolved)
            ) is not None:
                pending.remove(name)
                resolved.add(dimension)
                groups.append((name, dimension))
                break
        else:
            name = pending[0]
            binding = f"{path}.{positions[name]}" if positions is not None else path
            _coordinate_axis(name, coords, sizes, resolved, binding)
            raise AssertionError("Figure group did not resolve")
    return tuple(groups)
