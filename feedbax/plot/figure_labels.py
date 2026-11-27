"""Project current Task signal labels onto a saved figure's inferred axes."""

from collections.abc import Mapping

from pydantic import JsonValue

from feedbax.contracts.figure_document import FigureDocument, VariableBinding, position_encodings
from feedbax.contracts.studio_figure import FigureProduct, FigureTaskNames


def _axis_title(layout: dict[str, JsonValue], reference: str) -> dict[str, JsonValue] | None:
    if "." in reference:
        scene, name = reference.split(".", 1)
        axes = layout.get(scene)
        axis = axes.get(name) if isinstance(axes, dict) else None
    else:
        axis = layout.get(f"{reference[0]}axis{reference[1:]}")
    title = axis.get("title") if isinstance(axis, dict) else None
    return title if isinstance(title, dict) else None


def project_figure_task_labels(
    content: bytes, document: FigureDocument, names: Mapping[str, FigureTaskNames],
) -> bytes:
    """Name inferred Task axes on a view of the exact saved figure."""
    if not any(role.axes for role in names.values()):
        return content
    layers = {layer.name: layer for layer in document.layers}
    figure = FigureProduct.model_validate_json(content)
    first_layers = {}
    for trace in figure.data:
        layer = layers[trace.meta.layer]
        first_layers.setdefault(layer.panel, layer)
    changed = False
    for panel in document.layout:
        layer = first_layers.get(panel.name)
        if layer is None or (task := names.get(layer.role)) is None:
            continue
        view = figure.layout.meta.panels[panel.name]
        for dimension, encoding in position_encodings(layer):
            name = encoding.variable if isinstance(encoding, VariableBinding) else encoding
            if (
                dimension not in ("x", "y", "z") or not isinstance(name, str)
                or (text := task.axes.get(name)) is None
                or getattr(panel.axes_labels, dimension, None) is not None
            ):
                continue
            reference = getattr(view, f"{dimension}_axis")
            title = _axis_title(figure.layout.__pydantic_extra__, reference) if reference is not None else None
            if title is not None and title.get("text") != text:
                title["text"] = text
                changed = True
    return figure.model_dump_json(exclude_unset=True).encode() if changed else content
