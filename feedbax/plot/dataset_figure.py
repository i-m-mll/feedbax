"""Draw a figure document from prepared variables in dataset coordinate order."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import cycle
from types import MappingProxyType
from typing import Any, assert_never

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from pydantic import JsonValue

from feedbax.analysis.dataset_selection import (
    DatasetViewSource, Label, Positions, fixed_positions, replicate_names, select_positions,
)
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import FieldDescriptor, TrialFigureTime
from feedbax.contracts.figure_document import (
    BandLayer,
    BandStyle,
    Encoding,
    FigureBindingError,
    FigureDocument,
    FigureLayer,
    IndexSelection,
    LineLayer,
    LineDash,
    LINE_DASH_STYLES,
    PointsLayer,
    ReferenceValue,
    RuleLayer,
    SpanLayer,
    TrajectoryLayer,
    VariableBinding,
    color_encoding,
    coordinate_dimension,
    dash_binding_error,
    dash_coordinate,
    dash_encoding,
    empty_coordinate_selection,
    figure_group_order,
    matches_coordinate_value,
    ordinal_key,
    position_encodings,
    reads_trial_clock,
    stack_coordinate_selections,
    validate_figure_bindings,
)
from feedbax.contracts.member_stack import MEMBER
from feedbax.contracts.rollout import CannotRun
from feedbax.contracts.studio_figure import FigureRun, FigureTaskNames, FigureTraceMeta
from feedbax.contracts.trial_clock import TrialMeanOptions, TrialMeanSelection
from feedbax.dataset import Dataset
from feedbax.execution.trial_clock import (
    AlignedSeries, TrialClockRecord, align_trials, aligned_sample_times, common_span, summarize_series, trial_origin,
)
from feedbax.plot.colors import color_add_alpha
from feedbax.plot.figure_colors import ColorSample, ResolvedColorScale, resolve_color_scale
from feedbax.plot.figure_grid import AxisReference, AxisTitle, FigureTrace, assemble_figure_grid
from feedbax.plot.figure_labels import layer_group_label
from feedbax.plot.figure_trial_clock import FigureRecordedDataset, FigureTrialSource


type Group = tuple[dict[str, Label], Positions, dict[str, int]]


def _groups(
    source: DatasetViewSource,
    coordinates: tuple[str, ...],
    positions: Positions,
    member: Mapping[str, int],
) -> Iterator[tuple[dict[str, Label], Positions]]:
    if not coordinates:
        yield {}, positions
        return

    name, *rest = coordinates
    dimension, labels = source.coordinate(name, fixed_positions(member, positions))
    groups: dict[tuple[bool, Label], list[int]] = {}
    for index in positions.get(dimension, range(len(labels))):
        value = labels[index]
        groups.setdefault((isinstance(value, bool), value), []).append(index)
    for (_, value), indices in groups.items():
        for labels_by_name, group in _groups(
            source, tuple(rest), positions | {dimension: tuple(indices)}, member,
        ):
            yield {name: value} | labels_by_name, group


def _layer_groups(
    source: DatasetViewSource, layer: FigureLayer,
) -> Iterator[Group]:
    member = source.descriptor.coords.get(MEMBER)
    coordinates = tuple(name for name in layer.group if name != MEMBER)
    stack, remaining = stack_coordinate_selections(layer.select, source.descriptor.coords)

    def groups(positions, fixed):
        ordered = figure_group_order(
            coordinates, source.descriptor.coords, source.descriptor.dimensions,
            fixed_positions(fixed, positions), path=f"layers.{layer.name}.group",
        )
        return _groups(source, tuple(name for name, _ in ordered), positions, fixed)

    if member is None or not (stack or MEMBER in layer.group and member.dims):
        for group, positions in groups(select_positions(source, layer.select, {}, {}), {}):
            yield group, positions, {}
        return

    members = [
        (dict(zip(member.dims, indices, strict=True)), str(value))
        for indices, value in np.ndenumerate(source.read(MEMBER))
    ]
    for name, choice in stack.items():
        field = source.descriptor.coords[name]
        if isinstance(choice, IndexSelection):
            dimension = coordinate_dimension(field, source.descriptor.dimensions)
            assert dimension is not None  # validated before rendering
            members = [(fixed, key) for fixed, key in members if fixed[dimension] == choice.index]
        else:
            values = source.read(name)
            members = [(fixed, key) for fixed, key in members if _matches(values, field.dims, choice, fixed)]
        if not members:
            raise empty_coordinate_selection(f"layers.{layer.name}.select.{name}", name, field)

    for fixed, value in members:
        positions = select_positions(source, remaining, {dim: (index,) for dim, index in fixed.items()}, fixed)
        member_group = {MEMBER: value} if MEMBER in layer.group else {}
        for group, positions in groups(positions, fixed):
            yield member_group | group, positions, fixed


@dataclass(frozen=True)
class _Samples:
    name: str
    field: FieldDescriptor
    dimension: str | None
    values: np.ndarray
    positions: tuple[int, ...] | None

    @property
    def label(self) -> AxisTitle:
        if self.field.trial_time is not None:
            name = "Time"
        elif self.name.startswith("/v1/task/output/"):
            name = "Task signal"
        else:
            name = self.name.replace("_", " ")
        return AxisTitle(self.field.label or self.field.quantity or name, self.field.units)


def _matches(values, dims: Sequence[str], choice, fixed: Mapping[str, int]) -> bool:
    """Whether the coordinate ``values`` at the position ``fixed`` match ``choice``."""
    value = values[tuple(fixed[dim] for dim in dims)]
    return matches_coordinate_value(value.item() if isinstance(value, np.generic) else value, choice)


def _encoded(
    source: DatasetViewSource, encoding: Encoding, positions: Positions, member: Mapping[str, int],
) -> _Samples:
    if isinstance(encoding, VariableBinding):
        name = encoding.variable
        positions = select_positions(source, encoding.select, positions, member)
    else:
        name = encoding
    descriptor = source.descriptor.field(name)
    data = source.read(name)
    dimensions = list(descriptor.dims)
    for axis, dimension in reversed(tuple(enumerate(descriptor.dims))):
        if dimension in positions:
            indices = positions[dimension]
            if len(indices) == 1:
                data = np.take(data, indices[0], axis=axis)
                dimensions.pop(axis)
            else:
                data = np.take(data, indices, axis=axis)
    for axis, dimension in reversed(tuple(enumerate(dimensions))):
        if data.shape[axis] == 1 and len(dimensions) > 1:
            data = np.take(data, 0, axis=axis)
            dimensions.pop(axis)
    if len(dimensions) > 1 or not data.size:
        raise ValueError(
            f"Field {name!r} requires nonempty scalar or one-dimensional samples, got {dimensions}."
        )
    dimension = dimensions[0] if dimensions else None
    retained = positions.get(dimension) if dimension is not None else None
    if retained is not None and len(retained) == source.descriptor.dimensions[dimension]:
        retained = None
    return _Samples(name, descriptor, dimension, np.atleast_1d(data), retained)


def _channel_sample(
    source: DatasetViewSource, encoding: Encoding, group: Group, title: str | None, channel: str,
) -> ColorSample:
    _, positions, member = group
    sample = _encoded(source, encoding, positions, member)
    value = sample.values.item(0)
    if not isinstance(value, (str, bool, int, float)) or not np.all(sample.values == value):
        raise ValueError(f"A {channel} channel requires one scalar value per plotted group.")
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"A {channel} channel requires finite numerical values.")
    shown = str(source.printed(sample.name, value))
    axis = sample.field.label or sample.field.quantity
    if axis and (title or sample.label.text).partition(" (")[0].casefold() == axis.casefold():
        shown = shown.removeprefix(axis + " ")
    return ColorSample(value, shown, sample.label.text, sample.field.units)


def _color_groups(
    figure: FigureDocument, sources: Mapping[str, DatasetViewSource],
) -> tuple[dict[str, list[tuple[Group, ColorSample]]], dict[str, ResolvedColorScale], dict[str, FigureLayer]]:
    by_scale: dict[str, list[ColorSample]] = defaultdict(list)
    grouped = {}
    first_layer = {}
    for layer in figure.layers:
        if (color := color_encoding(layer)) is None:
            continue
        source = sources[layer.role]
        try:
            title = figure.color_scales[color.scale].title
            entries = [
                (group, _channel_sample(source, color.field, group, title, "color")) for group in _layer_groups(source, layer)
            ]
        except FigureBindingError:
            raise
        except (KeyError, ValueError) as error:
            raise ValueError(f"Layer {layer.name!r} color field: {error}") from error
        grouped[layer.name] = entries
        by_scale[color.scale].extend(sample for _, sample in entries)
        first_layer.setdefault(color.scale, layer)
    scales = {}
    for name, settings in figure.color_scales.items():
        if samples := by_scale.get(name):
            try:
                scales[name] = resolve_color_scale(settings, samples)
            except ValueError as error:
                raise ValueError(f"Color scale {name!r}: {error}") from error
    return grouped, scales, first_layer


def _color_guides(
    canvas: go.Figure, figure: FigureDocument, scales: Mapping[str, ResolvedColorScale], layers: Mapping[str, FigureLayer],
) -> None:
    panels = {panel.name: panel for panel in figure.layout}
    guides = tuple(name for name in scales if figure.color_scales[name].legend)
    legend = canvas.layout.legend
    if guides and legend.x is None and legend.y is None and legend.orientation is None:
        legend.update(orientation="h", x=0, xanchor="left", y=-0.22, yanchor="top")
    for index, name in enumerate(guides):
        scale, layer = scales[name], layers[name]
        panel = panels[layer.panel]
        axis = "coloraxis" if index == 0 else f"coloraxis{index + 1}"
        bar = scale.axis["colorbar"] | {
            "x": 1.02, "y": 1 - (index + 0.5) / len(guides), "len": 0.95 / len(guides),
        }
        canvas.update_layout(**{axis: scale.axis | {"colorbar": bar}})
        spatial = isinstance(layer, TrajectoryLayer) and layer.encode.z is not None
        trace = go.Scatter3d if spatial else go.Scatter
        coordinates = {"x": [None, None], "y": [None, None]} | ({"z": [None, None]} if spatial else {})
        canvas.add_trace(trace(
            **coordinates, name="", mode="markers", showlegend=False, hoverinfo="skip",
            marker={"color": scale.limits, "coloraxis": axis, "opacity": 0},
            meta=FigureTraceMeta(layer=layer.name, group={}).model_dump(mode="json"),
        ), row=panel.row, col=panel.col)


def _check_samples(channels: Mapping[str, _Samples]) -> None:
    x = channels["x"]
    for name, samples in channels.items():
        if (samples.dimension, samples.values.shape, samples.positions) != (
            x.dimension,
            x.values.shape,
            x.positions,
        ):
            raise ValueError(f"Channel {name!r} does not share the x samples.")


def _check_bounds(channels: Mapping[str, _Samples], names: tuple[str, ...]) -> None:
    y = channels["y"].field
    for name in names:
        field = channels[name].field
        if (field.units, field.frame) != (y.units, y.frame):
            raise ValueError(f"Channel {name!r} must use the y channel's units and frame.")


def _path_trace(
    values: Mapping[str, Sequence[float] | np.ndarray],
    layer: LineLayer | BandLayer | TrajectoryLayer, label: str, color: str, group: dict[str, Label], *,
    thin: bool = False, dash: LineDash | None = None,
) -> FigureTrace:
    trace = go.Scatter3d if "z" in values else go.Scatter
    return trace(
        **values, name=label, legendgroup=label, showlegend=False if thin else layer.style.showlegend,
        mode="lines", line={"color": color, "dash": dash, "width": 1 if thin else layer.style.line_width},
        opacity=0.3 if thin else None,
        meta=FigureTraceMeta(layer=layer.name, group=group).model_dump(mode="json"),
    )


def _draw(
    layer: LineLayer | BandLayer | PointsLayer | TrajectoryLayer,
    channels: Mapping[str, _Samples],
    label: str,
    color: str,
    *,
    group: dict[str, Label],
    dash: LineDash | None,
) -> tuple[FigureTrace, ...]:
    x, y = channels["x"], channels["y"]
    if isinstance(layer, TrajectoryLayer):
        return (_path_trace({name: channel.values for name, channel in channels.items()},
                            layer, label, color, group, dash=dash),)
    meta = FigureTraceMeta(layer=layer.name, group=group).model_dump(mode="json")
    if isinstance(layer, PointsLayer):
        error_y = None
        if layer.encode.error_y is not None:
            _check_bounds(channels, ("error_y.lower", "error_y.upper"))
            up = channels["error_y.upper"].values - y.values
            down = y.values - channels["error_y.lower"].values
            if not (np.isfinite(up) & np.isfinite(down) & (up >= 0) & (down >= 0)).all():
                raise ValueError("Error bar bounds must be finite and enclose their point.")
            error_y = {"type": "data", "symmetric": False, "color": color, "array": up, "arrayminus": down}
        return (go.Scatter(
            name=label,
            legendgroup=label,
            showlegend=layer.style.showlegend,
            x=x.values,
            y=y.values,
            mode="markers",
            marker={"color": color, "size": layer.style.marker_size},
            error_y=error_y,
            meta=meta,
        ),)
    center = go.Scatter(
        name=label,
        legendgroup=label,
        showlegend=layer.style.showlegend,
        x=x.values,
        y=y.values,
        mode="lines",
        line={"color": color, "dash": dash, "width": layer.style.line_width},
        meta=meta,
    )
    if isinstance(layer, LineLayer):
        return (center,)
    if not isinstance(layer, BandLayer):
        assert_never(layer)

    _check_bounds(channels, ("lower", "upper"))
    upper, lower = (
        go.Scatter(
            name=f"{name.title()} bound",
            legendgroup=label,
            showlegend=False,
            x=x.values,
            y=channels[name].values,
            mode="lines",
            line={"color": "rgba(255,255,255,0)"},
            hoverinfo="skip",
            meta=meta,
        )
        for name in ("upper", "lower")
    )
    lower.update(fill="tonexty", fillcolor=color_add_alpha(color, layer.style.band_alpha))
    return center, upper, lower


def _label_positions(
    source: DatasetViewSource, channels: Mapping[str, _Samples], trace: FigureTrace,
    ticks: dict[str, dict[str, str]],
) -> None:
    """Set the shown text while preserving distinct stored values as distinct positions."""
    hover = []
    columns = []
    for dimension in ("x", "y", "z"):
        if (sample := channels.get(dimension)) is None:
            continue
        if sample.values.dtype.kind in "UO":
            raw = sample.values.tolist()
            labels = [source.printed(sample.name, value) for value in raw]
            text = [str(label) if label is not None else "" for label in labels]
            shown = ticks.setdefault(dimension, {})
            shown.update({value: label for value, label in zip(raw, text, strict=True) if isinstance(value, str)})
            if raw != labels:
                hover.append(f"%{{customdata[{len(columns)}]}}")
                columns.append(text)
                continue
        hover.append(f"%{{{dimension}}}")
    if columns:
        trace.update(customdata=list(zip(*columns, strict=True)), hovertemplate="<br>".join(hover))


def _position(
    source: DatasetViewSource, value: ReferenceValue, positions: Positions, member: Mapping[str, int],
) -> np.ndarray:
    if isinstance(value, float):
        return np.array([value])
    return _encoded(source, value, positions, member).values


def _references(
    source: DatasetViewSource,
    layer: RuleLayer | SpanLayer,
    positions: Positions,
    member: Mapping[str, int],
    label: str,
    color: str,
) -> tuple[AxisReference, ...]:
    """Each rule position, or each span between its start and end, read for one group."""
    line = {"color": color, "dash": layer.style.line_dash, "width": layer.style.line_width}
    legend = layer.style.showlegend is not False
    if isinstance(layer, RuleLayer):
        at = _position(source, layer.encode.at, positions, member)
        return tuple(
            AxisReference(layer.encode.axis, float(value), float(value), label, legend, line, None)
            for value in at
        )
    starts, ends = (
        _position(source, value, positions, member) for value in (layer.encode.start, layer.encode.end)
    )
    if starts.shape != ends.shape and starts.size != 1 and ends.size != 1:
        raise ValueError("Span start and end do not share their samples.")
    if (ends < starts).any():
        raise ValueError("Span end must not precede its start.")
    fill = color_add_alpha(color, layer.style.fill_alpha)
    edge = line if layer.style.line_width is not None else line | {"width": 0}
    return tuple(
        AxisReference(layer.encode.axis, float(start), float(end), label, legend, edge, fill)
        for start, end in zip(*np.broadcast_arrays(starts, ends), strict=True)
    )


def _trial_samples(source: DatasetViewSource, x: _Samples, positions: Positions) -> _Samples | None:
    """Use the bound x clock, or the time coordinate of a trajectory's sample axis."""
    if x.field.trial_time is not None:
        return x
    if x.dimension is None:
        return None
    matching = [
        name for name, field in source.descriptor.coords.items()
        if field.trial_time is not None and x.dimension in field.dims
    ]
    if "transition_start" in matching:
        # A transition is indexed by its left edge unless the layer explicitly draws another time field.
        return _encoded(source, "transition_start", positions, {})
    if len(matching) == 1:
        return _encoded(source, matching[0], positions, {})
    raise ValueError(f"Series dimension {x.dimension!r} does not identify one recorded trial clock.")


@dataclass(frozen=True)
class _TrialTrace:
    group: dict[str, Label]
    coordinates: dict[str, Label]
    channels: dict[str, _Samples]
    color: str
    dash: LineDash | None
    dash_label: str | None
    clock: _Samples | None
    record: TrialClockRecord
    options: TrialMeanOptions


@dataclass(frozen=True)
class _MeanLegend:
    layer: str
    group: dict[str, Label]
    parts: dict[str, str]
    traces: list[FigureTrace]


def _by_value_label(value: JsonValue) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_by_value_label, value)) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {_by_value_label(item)}" for key, item in value.items()) + "}"
    return value if isinstance(value, str) else canonical_json_v2_bytes(value).decode()


def _member_labels(entries: Iterable[tuple[str, Label]]) -> dict[tuple[str, Label], str]:
    """Number members only where they would otherwise have the same legend label."""
    by_label: dict[str, dict[Label, int]] = defaultdict(dict)
    for label, member in entries:
        if member is not None:
            members = by_label[label]
            members.setdefault(member, len(members) + 1)
    return {
        (label, member): f"{label} · Run {index}"
        for label, members in by_label.items() if len(members) > 1
        for member, index in members.items()
    }


def _label_means(legends: list[_MeanLegend]) -> None:
    values: dict[str, set[bytes]] = defaultdict(set)
    for legend in legends:
        for name, value in legend.group.items():
            values[name].add(canonical_json_v2_bytes(legend.parts.get(name, value) if name == "condition" else value))
    names = [
        " · ".join(text for name, text in legend.parts.items() if name != MEMBER and len(values[name]) > 1)
        or legend.layer
        for legend in legends
    ]
    labels = _member_labels((name, legend.group.get(MEMBER)) for name, legend in zip(names, legends, strict=True))
    for name, legend in zip(names, legends, strict=True):
        label = labels.get((name, legend.group.get(MEMBER)), name)
        # Distinct groups may round to the same label. Keep their legend controls independent.
        legend_group = canonical_json_v2_bytes([label, legend.group]).decode()
        for trace in legend.traces:
            trace.update(name=label, legendgroup=legend_group)


def _trial_traces(
    layer: LineLayer | BandLayer | TrajectoryLayer,
    rows: list[_TrialTrace],
    mean: TrialMeanSelection,
    legends: list[_MeanLegend],
    variable_labels: Mapping[str, str],
) -> list[FigureTrace]:
    """Draw each trial and its clock-aligned summary on the same position axes."""
    nontrial: dict[tuple[tuple[str, Label], ...], list[_TrialTrace]] = defaultdict(list)
    for row in rows:
        nontrial[tuple((name, value) for name, value in row.coordinates.items() if name != "trial")].append(row)
    traces = []
    has_color = color_encoding(layer) is not None
    for coordinates, cohort in nontrial.items():
        by = set.intersection(*({choice.id for choice in row.options.by} for row in cohort))
        align = set.intersection(*({choice.id for choice in row.options.align} for row in cohort))
        options = TrialMeanOptions(
            by=[choice for choice in cohort[0].options.by if choice.id in by],
            align=[choice for choice in cohort[0].options.align if choice.id in align],
        )
        by_trial = {row.record.id: row for row in cohort}
        is_time = cohort[0].channels["x"].field.trial_time is not None
        for condition in align_trials((row.record for row in cohort), options, mean):
            colors = {by_trial[trial.record.id].color for trial in condition.trials}
            color = (
                by_trial[condition.trials[0].record.id].color if not has_color or len(colors) == 1 else "#666666"
            )
            dashes = {by_trial[trial.record.id].dash for trial in condition.trials}
            dash = next(iter(dashes)) if len(dashes) == 1 else None
            series = []
            group = dict(coordinates)
            parts = {name: str(cohort[0].group[name]) for name in group if cohort[0].group[name] is not None}
            for name, value in condition.values.items():
                key = f"task/{name}" if name == "trial" or name in group else name
                group[key] = canonical_json_v2_bytes(value).decode() if isinstance(value, (list, dict)) else value
                printed = _by_value_label(value)
                label = variable_labels.get(name)
                parts[key] = f"{label}={printed}" if label is not None else printed
            for trial in condition.trials:
                row = by_trial[trial.record.id]
                positions = {axis: row.channels[axis].values for axis in ("x", "y", "z") if axis in row.channels}
                clock = row.clock
                if clock is None:
                    time = np.array([0.0])
                else:
                    source_time = clock.field.trial_time
                    assert source_time is not None
                    recorded = clock.values + trial_origin(trial.record, source_time.zero_epoch)
                    time = trial.times(recorded)
                if any(values.shape != time.shape for values in positions.values()):
                    raise ValueError("The plotted channels do not share the recorded trial samples.")
                samples = AlignedSeries(time, np.column_stack(tuple(positions.values())), trial.alignment.span)
                series.append(samples)
                inside = (time >= trial.alignment.span.start) & (time <= trial.alignment.span.end)
                label = layer_group_label(layer, row.group, dash_label=row.dash_label)
                if is_time:
                    positions["x"] = time
                traces.append(_path_trace(
                    {axis: values[inside].tolist() for axis, values in positions.items()}, layer, label,
                    row.color if has_color else color, row.coordinates, thin=True, dash=row.dash,
                ))
            span = common_span(item.extent for item in series)
            if span is None:
                continue
            time = aligned_sample_times([item.time for item in series], span=span)
            summary = summarize_series(series, time)
            if isinstance(layer, TrajectoryLayer):
                axes = ("x", "y", "z") if layer.encode.z is not None else ("x", "y")
                mean_path = dict(zip(axes, np.asarray(summary.mean).T, strict=True))
                if is_time:
                    mean_path["x"] = time
                trace = _path_trace(
                    {axis: value.tolist() for axis, value in mean_path.items()}, layer, layer.name, color, group, dash=dash,
                )
                traces.append(trace)
                legends.append(_MeanLegend(layer.name, group, parts, [trace]))
                continue
            x_mean, y_mean = np.asarray(summary.mean).T
            if is_time:
                x_mean = time
            alpha = layer.style.band_alpha if isinstance(layer, BandLayer) else BandStyle().band_alpha
            summary_traces = []
            for name, values in (("upper", summary.upper), ("lower", summary.lower), ("mean", summary.mean)):
                center = name == "mean"
                summary_traces.append(go.Scatter(
                    showlegend=center and layer.style.showlegend,
                    x=x_mean.tolist(), y=(y_mean if center else np.asarray(values)[:, 1]).tolist(), mode="lines",
                    line=(
                        {"color": color, "dash": dash, "width": layer.style.line_width}
                        if center else {"color": "rgba(0,0,0,0)"}
                    ),
                    fill="tonexty" if name == "lower" else None,
                    fillcolor=color_add_alpha(color, alpha) if name == "lower" else None,
                    hoverinfo=None if center else "skip",
                    meta=FigureTraceMeta(layer=layer.name, group=group).model_dump(mode="json"),
                ))
            traces.extend(summary_traces)
            legends.append(_MeanLegend(layer.name, group, parts, summary_traces))
    return traces

def render(
    figure: FigureDocument,
    datasets: Mapping[str, Dataset],
    theme: str | go.layout.Template | Mapping[str, Any] | None = None,
    *,
    names: Mapping[str, Mapping[str, str]] | None = None,
    mean: TrialMeanSelection | None = None,
    recorded_trials: Mapping[str, Sequence[FigureRecordedDataset]] | None = None,
    runs: Mapping[str, tuple[FigureRun, ...]] = MappingProxyType({}),
    task_names: Mapping[str, FigureTaskNames] = MappingProxyType({}),
    binding_labels: Mapping[str, Mapping[str, str]] | None = None,
) -> go.Figure:
    """Render only the authored bindings and prepared values, printing ``names`` for the value IDs they cover."""
    sources = {
        name: DatasetViewSource(dataset, dataset.descriptor, replicate_names(dataset) | dict(names or {}))
        for name, dataset in datasets.items()
        if name in figure.data
    }
    validate_figure_bindings(
        figure, {name: source.descriptor for name, source in sources.items()}, binding_labels=binding_labels,
    )
    canvas = go.Figure(layout={"template": figure.theme if theme is None else theme})
    colors = cycle(canvas.layout.template.layout.colorway or qualitative.Plotly)
    color_groups, scales, guide_layers = _color_groups(figure, sources)
    traces: dict[str, list[FigureTrace]] = {panel.name: [] for panel in figure.layout}
    references: dict[str, list[AxisReference]] = {panel.name: [] for panel in figure.layout}
    inferred_labels: dict[str, dict[str, AxisTitle]] = {}
    ticks: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    panel_times: dict[str, TrialFigureTime | None] = {}
    mean_panel_times: dict[str, TrialFigureTime] = {}
    mean_legends: list[_MeanLegend] = []
    for layer in figure.layers:
        source = sources[layer.role]
        before = len(traces[layer.panel]) + len(references[layer.panel])
        try:
            if isinstance(layer, RuleLayer | SpanLayer):
                for group, positions, member in _layer_groups(source, layer):
                    printed = source.group_names(group)
                    label = layer_group_label(layer, printed)
                    references[layer.panel].extend(
                        _references(source, layer, positions, member, label, layer.style.color or next(colors))
                    )
            else:
                clock = None
                trial_rows: list[_TrialTrace] = []
                layer_legends: list[tuple[str, Label, tuple[FigureTrace, ...]]] = []
                color_spec = color_encoding(layer)
                if mean is not None and reads_trial_clock(layer):
                    if recorded_trials is None or layer.role not in recorded_trials:
                        raise ValueError(f"No retained trial clock for data role {layer.role!r}.")
                    clock = FigureTrialSource(source.dataset, recorded_trials[layer.role], source.read)
                groups = color_groups[layer.name] if color_spec is not None else (
                    (group, None) for group in _layer_groups(source, layer)
                )
                dash_samples = []
                dash_styles = {}
                dash_field = dash_coordinate(layer)
                seen_dashes = set()
                if (dash_spec := dash_encoding(layer)) is not None:
                    assert dash_field is not None
                    groups = list(groups)
                    path = f"layers.{layer.name}.encode.line_dash"
                    try:
                        dash_samples = [_channel_sample(source, dash_spec, group, None, "line dash") for group, _ in groups]
                    except (KeyError, ValueError) as error:
                        raise FigureBindingError(path, str(error)) from error
                    plotted = {ordinal_key(sample.value) for sample in dash_samples}
                    ordered = (ordinal_key(value) for value in source.read(dash_field).ravel().tolist())
                    keys = tuple(dict.fromkeys(key for key in ordered if key in plotted))
                    if len(keys) > len(LINE_DASH_STYLES):
                        raise dash_binding_error(path, len(keys))
                    dash_styles = dict(zip(keys, LINE_DASH_STYLES[:len(keys)], strict=True))
                for index, ((group, positions, member), palette_value) in enumerate(groups):
                    channels = {}
                    for channel, encoding in position_encodings(layer):
                        try:
                            channels[channel] = _encoded(source, encoding, positions, member)
                        except ValueError as error:
                            raise ValueError(f"channel {channel!r}: {error}") from error
                    _check_samples(channels)
                    if isinstance(layer, TrajectoryLayer) and any(
                        channel.values.dtype.kind not in "fiu" for channel in channels.values()
                    ):
                        raise ValueError("A trajectory requires numerical position channels.")
                    dash, dash_label = layer.style.line_dash, None
                    if dash_field is not None:
                        value = dash_samples[index].value
                        group = group | {dash_field: value}
                        dash = dash_styles[ordinal_key(value)]
                        dash_label = str(source.printed(dash_field, value))
                    printed = source.group_names(group)
                    if "trial" in group:
                        dimension, _ = source.coordinate("trial", member)
                        printed["trial"] = positions[dimension][0] + 1
                    color = (
                        scales[color_spec.scale].colors[ordinal_key(palette_value.value)]
                        if color_spec is not None and palette_value is not None else layer.style.color or next(colors)
                    )
                    if clock is not None:
                        record, options = clock.project(positions)
                        trial_rows.append(_TrialTrace(
                            printed, group, channels, color, dash, dash_label,
                            _trial_samples(source, channels["x"], positions), record, options,
                        ))
                    else:
                        label = layer_group_label(layer, printed, dash_label=dash_label)
                        drawn = _draw(layer, channels, label, color, group=group, dash=dash)
                        _label_positions(source, channels, drawn[0], ticks[layer.panel])
                        if dash_field is not None and layer.style.label is None:
                            category = ordinal_key(dash_samples[index].value)
                            drawn[0].update(
                                legendgroup=canonical_json_v2_bytes([layer.name, *category]).decode(),
                                showlegend=category not in seen_dashes and layer.style.showlegend is not False,
                            )
                            seen_dashes.add(category)
                        else:
                            layer_legends.append((label, group.get(MEMBER), drawn))
                        traces[layer.panel].extend(drawn)
                    time = channels["x"].field.trial_time
                    if panel_times.setdefault(layer.panel, time) != time:
                        panel_times[layer.panel] = None
                    inferred_labels.setdefault(
                        layer.panel, {axis: channels[axis].label for axis in ("x", "y", "z") if axis in channels}
                    )
                member_labels = _member_labels((label, member) for label, member, _ in layer_legends)
                for label, member, drawn in layer_legends:
                    display = member_labels.get((label, member), label)
                    if display != label:
                        drawn[0].update(name=display)
                        for trace in drawn:
                            trace.update(legendgroup=display)
                if mean is not None and trial_rows and not isinstance(layer, PointsLayer):
                    labels = task_names.get(layer.role)
                    traces[layer.panel].extend(_trial_traces(
                        layer, trial_rows, mean, mean_legends, labels.variables if labels is not None else {},
                    ))
                    if trial_rows[0].channels["x"].field.trial_time is not None:
                        mean_panel_times[layer.panel] = TrialFigureTime(zero_epoch=mean.align)
        except (CannotRun, FigureBindingError):
            raise
        except (KeyError, ValueError) as error:
            raise ValueError(f"Layer {layer.name!r}: {error}") from error
        if len(traces[layer.panel]) + len(references[layer.panel]) == before:
            raise ValueError(f"Layer {layer.name!r} has no plotted groups.")

    _label_means(mean_legends)
    canvas = assemble_figure_grid(
        canvas, figure.layout, figure.view, traces, inferred_labels,
        references=references, panel_times=panel_times | mean_panel_times, runs=runs,
    )
    for panel in figure.layout:
        subplot = canvas.get_subplot(panel.row, panel.col)
        for dimension, labels in ticks.get(panel.name, {}).items():
            if any(value != label for value, label in labels.items()):
                axis = getattr(subplot, f"{dimension}axis")
                axis.update(tickmode="array", tickvals=list(labels), ticktext=list(labels.values()))
    _color_guides(canvas, figure, scales, guide_layers)
    return canvas
