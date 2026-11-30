"""Current Task names for the dataset sources of a planned figure."""

from collections.abc import Callable, Iterable, Mapping
from functools import cache

from feedbax.contracts.figure_document import RuleLayer, SpanLayer
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.request_specs import ReportFigureNames
from feedbax.contracts.studio_figure import FigureNames, FigureTaskNames
from feedbax.planner.project_plan import (
    ElementKey, PlannedAnalyzeRun, PlannedElement, PlannedInput, PlannedRow, PlannedRun, RunKey,
)
from feedbax.plot.figure_labels import categorical_axis_fields, inferred_figure_axes, legend_coordinate_fields


def _shared(groups: Iterable[dict[str, str]]) -> dict[str, str]:
    agreed: set[tuple[str, str]] | None = None
    for group in groups:
        names = set(group.items())
        agreed = names if agreed is None else agreed & names
    return dict(sorted(agreed or ()))


def _shared_values(groups: Iterable[Mapping[str, Mapping[str, str]]]) -> dict[str, dict[str, str]]:
    triples = None
    for group in groups:
        found = {(field, key, name) for field, labels in group.items() for key, name in labels.items()}
        triples = found if triples is None else triples & found
    result: dict[str, dict[str, str]] = {}
    for field, key, name in sorted(triples or ()):
        result.setdefault(field, {})[key] = name
    return result


def source_task_names(
    row: Callable[[RunKey], PlannedRow | None],
) -> Callable[[RunKey | ElementKey | None], FigureTaskNames]:
    """The current Task names of a dataset source, following Analyze elements to their Evaluate rows."""
    def element(key: ElementKey) -> PlannedElement:
        run = row(key.run)
        assert isinstance(run, PlannedAnalyzeRun)
        return run.elements[key]

    @cache
    def source_names(key: RunKey | ElementKey | None) -> FigureTaskNames:
        if isinstance(key, ElementKey):
            source = element(key)
            return shared_task_names(
                source_names(binding.element or binding.producer)
                for bindings in source.inputs.values() for binding in bindings
                if isinstance(binding.member.reference, ProductRef)
            )
        if key is not None and isinstance(run := row(key), PlannedRun) and run.dataset_port is not None:
            return FigureTaskNames(axes={
                name: field.label for name, field in run.dataset_port.variables.items()
                if name.startswith("/v1/task/output/") and field.label is not None
            }, variables=dict(run.task_variable_labels), coordinates=run.trial_value_names)
        return FigureTaskNames(variables={})

    return source_names


def shared_task_names(sources: Iterable[FigureTaskNames]) -> FigureTaskNames:
    """The names every one of ``sources`` gives alike."""
    sources = tuple(sources)
    return FigureTaskNames(
        axes=_shared(source.axes for source in sources),
        variables=_shared(source.variables for source in sources),
        coordinates=_shared_values(source.coordinates for source in sources),
    )


def figure_task_names(
    row: Callable[[RunKey], PlannedRow | None], figures: Iterable[PlannedElement],
) -> dict[str, FigureTaskNames]:
    """Resolve current names by data role, following Analyze elements to their Evaluate rows."""
    source_names = source_task_names(row)

    roles: dict[str, list[FigureTaskNames]] = {}
    for figure in figures:
        for role, bindings in figure.inputs.items():
            names = roles.setdefault(role, [])
            for binding in bindings:
                key = binding.element or binding.producer
                task = source_names(key)
                port = _figure_source_port(row, binding)
                axes = {}
                if isinstance(port, DatasetPort):
                    for name, label in task.axes.items():
                        if (field := port.variables.get(name)) is not None:
                            axes[name] = f"{label} ({field.units})" if field.units else label
                    for name, field in port.coordinates.items():
                        if name.startswith("/v1/task/variable/") and (label := field.label) is not None:
                            axes[name] = f"{label} ({field.units})" if field.units and field.units != "1" else label
                names.append(task.model_copy(update={"axes": axes}))

    return {role: shared_task_names(sources) for role, sources in roles.items()}


def _figure_source_port(row: Callable[[RunKey], PlannedRow | None], binding: PlannedInput) -> DatasetPort | None:
    if (key := binding.element) is not None and isinstance(ref := binding.member.reference, ProductRef):
        source = row(key.run)
        assert isinstance(source, PlannedAnalyzeRun)
        return source.elements[key].datasets.get(ref.role)
    if binding.producer is not None and isinstance(source := row(binding.producer), PlannedRun):
        return source.dataset_port
    return None


def figure_binding_labels(
    row: Callable[[RunKey], PlannedRow | None], figure: PlannedElement,
) -> dict[str, dict[str, str]]:
    """The current display names available for runtime Figure refusals."""
    names = figure_task_names(row, (figure,))
    labels = {}
    for role, bindings in figure.inputs.items():
        by_name: dict[str, set[str]] = {}
        pending = list(bindings)
        visited = set()
        while pending:
            binding = pending.pop()
            if (port := _figure_source_port(row, binding)) is not None:
                for name, coordinate in port.coordinates.items():
                    if coordinate.label is not None:
                        by_name.setdefault(name, set()).add(coordinate.label)
            for name, coordinate in binding.coordinates.items():
                if coordinate.axis_label is not None:
                    by_name.setdefault(name, set()).add(coordinate.axis_label)
            if (key := binding.element) is not None and key not in visited:
                visited.add(key)
                producer = row(key.run)
                assert isinstance(producer, PlannedAnalyzeRun)
                pending.extend(parent for inputs in producer.elements[key].inputs.values() for parent in inputs)
        labels[role] = {
            name: next(iter(found)) for name, found in by_name.items() if len(found) == 1
        } | names[role].axes
    return {role: named for role, named in labels.items() if named}


def report_figure_names(
    row: Callable[[RunKey], PlannedRow | None], inputs: Mapping[str, PlannedInput],
) -> ReportFigureNames:
    """Project only the Task names that a bound figure prints."""
    result: ReportFigureNames = {}
    for role, binding in inputs.items():
        if (key := binding.element) is None or not isinstance(producer := row(key.run), PlannedAnalyzeRun):
            continue
        if (figure := producer.figures.get(key.name)) is None:
            continue
        element = producer.elements[key]
        names = figure_task_names(row, (element,))
        axes: dict[str, dict[str, str]] = {}
        coordinates: dict[str, dict[str, dict[str, str]]] = {}
        first_layers = {}
        panels = {panel.name: panel for panel in figure.layout}
        for layer in figure.layers:
            if isinstance(layer, RuleLayer | SpanLayer):
                continue
            first_layers.setdefault(layer.panel, layer)
            if (source := names.get(layer.role)) is None:
                continue
            printed = set(legend_coordinate_fields(layer))
            for name in categorical_axis_fields(panels[layer.panel], layer).values():
                ports = (_figure_source_port(row, item) for item in element.inputs[layer.role])
                if all(port is not None and (field := port.coordinates.get(name)) is not None and field.dtype == "text"
                       for port in ports):
                    printed.add(name)
            for name in printed & source.coordinates.keys():
                coordinates.setdefault(layer.role, {})[name] = source.coordinates[name]
        for panel in figure.layout:
            if (layer := first_layers.get(panel.name)) is None or (source := names.get(layer.role)) is None:
                continue
            for name in inferred_figure_axes(panel, layer).values():
                if name in source.axes:
                    axes.setdefault(layer.role, {})[name] = source.axes[name]
        if roles := axes.keys() | coordinates.keys():
            result[role] = {
                name: FigureNames(axes=axes.get(name, {}), coordinates=coordinates.get(name, {}))
                for name in sorted(roles)
            }
    return result
