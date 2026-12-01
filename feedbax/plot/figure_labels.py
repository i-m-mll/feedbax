"""Project current Task names onto a saved figure."""

from collections.abc import Mapping
from string import Formatter

from pydantic import JsonValue

from feedbax.contracts.dataset import CoordinateScalar
from feedbax.contracts.figure_document import (
    FigureDocument, FigureLayer, FigurePanel, VariableBinding, dash_coordinate, position_encodings,
)
from feedbax.contracts.member_stack import MEMBER
from feedbax.contracts.studio_figure import FigureNames, FigureProduct


class _EmptyGroupLabel(str):
    def __repr__(self) -> str:
        return ""

    def __format__(self, spec: str) -> str:
        return ""


def layer_group_label(
    layer: FigureLayer, group: Mapping[str, CoordinateScalar], *, dash_label: str | None = None,
) -> str:
    dash = dash_coordinate(layer)
    if dash_label is None and dash is not None and group.get(dash) is not None:
        dash_label = str(group[dash])
    if dash_label is not None and layer.style.label is None:
        return dash_label
    template = layer.style.label or layer.name
    if None not in group.values():
        label = template.format_map(group)
    else:
        values = {name: _EmptyGroupLabel() if value is None else value for name, value in group.items()}
        label = " ".join(template.format_map(values).split())
    return f"{label} · {dash_label}" if dash_label is not None and dash not in _template_fields(layer) else label


def _axis(layout: dict[str, JsonValue], reference: str | None) -> dict[str, JsonValue] | None:
    if reference is None:
        return None
    if "." in reference:
        scene, name = reference.split(".", 1)
        axes = layout.get(scene)
        axis = axes.get(name) if isinstance(axes, dict) else None
    else:
        axis = layout.get(f"{reference[0]}axis{reference[1:]}")
    return axis if isinstance(axis, dict) else None


def inferred_figure_axes(panel: FigurePanel, layer: FigureLayer) -> dict[str, str]:
    """Position encodings that supply an axis title unless one is authored."""
    axes = {}
    for dimension, encoding in position_encodings(layer):
        name = encoding.variable if isinstance(encoding, VariableBinding) else encoding
        if dimension in ("x", "y", "z") and isinstance(name, str) and getattr(panel.axes_labels, dimension, None) is None:
            axes[dimension] = name
    return axes


def categorical_axis_fields(panel: FigurePanel, layer: FigureLayer) -> dict[str, str]:
    """The channels whose axes may print categorical values."""
    fields = {}
    for dimension, encoding in position_encodings(layer):
        name = encoding.variable if isinstance(encoding, VariableBinding) else encoding
        if dimension in ("x", "y", "z") and isinstance(name, str):
            settings = getattr(panel, f"{dimension}_axis", None)
            if settings is None or settings.type is None:
                fields[dimension] = name
    return fields


def _template_fields(layer: FigureLayer) -> frozenset[str]:
    if layer.style.label is None:
        return frozenset()
    return frozenset(
        field for _, field, specification, conversion in Formatter().parse(layer.style.label)
        if field is not None and not specification and not conversion
    )


def legend_coordinate_fields(layer: FigureLayer) -> frozenset[str]:
    """A numerical format requests the value itself, even when it has a name."""
    if layer.style.showlegend is False:
        return frozenset()
    fields = _template_fields(layer).intersection(layer.group)
    return fields | {dash} if (dash := dash_coordinate(layer)) is not None else fields


def project_figure_task_labels(
    content: bytes, document: FigureDocument, names: Mapping[str, FigureNames],
    *, base_names: Mapping[str, Mapping[str, str]] | None = None,
) -> bytes:
    """Name inferred Task axes and coordinate values on a view of the exact saved figure."""
    if not any(role.axes or role.coordinates for role in names.values()):
        return content
    base_names = base_names or {}
    layers = {layer.name: layer for layer in document.layers}
    panels = {panel.name: panel for panel in document.layout}
    figure = FigureProduct.model_validate_json(content)
    first_layers = {}
    ticks: dict[str, dict[str, str]] = {}
    changed = False
    for trace in figure.data:
        layer = layers[trace.meta.layer]
        first_layers.setdefault(layer.panel, layer)
        if (task := names.get(layer.role)) is None or not task.coordinates:
            continue
        group = trace.meta.group
        printed = {field: base_names.get(field, {}).get(value, value) if isinstance(value, str) else value
                   for field, value in group.items()}
        if isinstance(member := group.get(MEMBER), str) and "condition" in printed and (
            row_name := base_names.get(MEMBER, {}).get(member)
        ) is not None:
            printed["condition"] = row_name
        extra = trace.__pydantic_extra__
        aliases = {
            field: label for field in legend_coordinate_fields(layer) & group.keys()
            if (label := task.coordinates.get(field, {}).get(str(group[field]))) is not None
        }
        dash = dash_coordinate(layer)
        dash_alias = aliases.pop(dash, None) if dash is not None and dash not in _template_fields(layer) else None
        if aliases:
            name = extra.get("name")
            trial_is_named = "trial" in aliases and name == extra.get("legendgroup")
            if trial_is_named or name == layer_group_label(layer, printed):
                label = layer_group_label(layer, printed | aliases)
                if name != label:
                    extra["name"] = label
                    changed = True
        if dash_alias is not None and (name := extra.get("name")) is not None:
            old = str(printed[dash])
            if layer.style.label is None and name == old:
                extra["name"] = dash_alias
                changed = changed or name != dash_alias
            elif name.endswith(suffix := f" · {old}"):
                extra["name"] = name.removesuffix(suffix) + f" · {dash_alias}"
                changed = changed or dash_alias != old

        view = figure.layout.meta.panels[layer.panel]
        for dimension, field in categorical_axis_fields(panels[layer.panel], layer).items():
            values = extra.get(dimension)
            labels = task.coordinates.get(field)
            reference = getattr(view, f"{dimension}_axis")
            if labels and isinstance(values, list) and reference is not None:
                ticks.setdefault(reference, {}).update({
                    value: labels.get(value, value) for value in values if isinstance(value, str)
                })

    layout = figure.layout.__pydantic_extra__
    for reference, labels in ticks.items():
        if labels and (axis := _axis(layout, reference)) is not None:
            axis.update(tickmode="array", tickvals=list(labels), ticktext=list(labels.values()))
            changed = True
    for panel in document.layout:
        layer = first_layers.get(panel.name)
        if layer is None or (task := names.get(layer.role)) is None:
            continue
        view = figure.layout.meta.panels[panel.name]
        for dimension, name in inferred_figure_axes(panel, layer).items():
            if (text := task.axes.get(name)) is None:
                continue
            axis = _axis(layout, getattr(view, f"{dimension}_axis"))
            title = axis.get("title") if axis is not None else None
            if isinstance(title, dict) and title.get("text") != text:
                title["text"] = text
                changed = True
    return figure.model_dump_json(exclude_unset=True).encode() if changed else content
