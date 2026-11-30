"""Current dataset display names for planned views."""

from collections.abc import Callable, Iterable, Mapping
from functools import cache

from feedbax.contracts.figure_document import FigureDocument, RuleLayer, SpanLayer, VariableBinding
from feedbax.contracts.operation import DatasetPort, common_coordinate_value_labels
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.request_specs import ReportPrintedNames
from feedbax.contracts.studio_figure import FigureNames, FigureTaskNames
from feedbax.contracts.table_document import TableDocument, table_header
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
            }, variables=dict(run.task_variable_labels))
        return FigureTaskNames(variables={})

    return source_names


def shared_task_names(sources: Iterable[FigureTaskNames]) -> FigureTaskNames:
    """The names every one of ``sources`` gives alike."""
    sources = tuple(sources)
    return FigureTaskNames(
        axes=_shared(source.axes for source in sources),
        variables=_shared(source.variables for source in sources),
        coordinates=common_coordinate_value_labels(source.coordinates for source in sources),
    )


def dataset_view_names(
    row: Callable[[RunKey], PlannedRow | None], elements: Iterable[PlannedElement],
) -> dict[str, FigureTaskNames]:
    """Resolve current names by data role, following Analyze elements to their Evaluate rows."""
    source_names = source_task_names(row)

    roles: dict[str, list[FigureTaskNames]] = {}
    for element in elements:
        for role, bindings in element.inputs.items():
            names = roles.setdefault(role, [])
            if (table := element.table_dataset) is not None:
                names.append(FigureTaskNames(
                    axes={name: table_header(name, field) for name, field in
                          (table.variables | table.coordinates).items()},
                    coordinates={
                        name: {value_id: item.printed for value_id, item in members.items()}
                        for name, members in element.names.items() if name in table.coordinates
                    } | table.value_labels,
                    variables={},
                ))
                continue
            for binding in bindings:
                key = binding.element or binding.producer
                task = source_names(key)
                port = _dataset_source_port(row, binding)
                axes = {}
                coordinates = port.value_labels if port is not None else {}
                if port is not None:
                    for name, label in task.axes.items():
                        if (field := port.variables.get(name)) is not None:
                            axes[name] = f"{label} ({field.units})" if field.units else label
                    for fields, prefix in (
                        (port.coordinates, "/v1/task/variable/"), (port.variables, "/v1/model/output/"),
                    ):
                        for name, field in fields.items():
                            if name.startswith(prefix) and (label := field.label) is not None:
                                axes[name] = f"{label} ({field.units})" if field.units and field.units != "1" else label
                names.append(task.model_copy(update={"axes": axes, "coordinates": coordinates}))

    return {role: shared_task_names(sources) for role, sources in roles.items()}


def _dataset_source_port(row: Callable[[RunKey], PlannedRow | None], binding: PlannedInput) -> DatasetPort | None:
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
    names = dataset_view_names(row, (figure,))
    labels = {}
    for role, bindings in figure.inputs.items():
        by_name: dict[str, set[str]] = {}
        pending = list(bindings)
        visited = set()
        while pending:
            binding = pending.pop()
            if (port := _dataset_source_port(row, binding)) is not None:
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


def report_printed_names(
    row: Callable[[RunKey], PlannedRow | None], inputs: Mapping[str, PlannedInput],
) -> ReportPrintedNames:
    """Project display names used by each of the bound views."""
    result: ReportPrintedNames = {}
    for role, binding in inputs.items():
        if (key := binding.element) is None or not isinstance(producer := row(key.run), PlannedAnalyzeRun):
            continue
        element = producer.elements[key]
        document = element.view_document
        if isinstance(document, TableDocument):
            source = dataset_view_names(row, (element,))[document.dataset]
            names = _table_printed_names(document, source)
            if names.axes or names.coordinates:
                result[role] = {document.dataset: names}
            continue
        if not isinstance(document, FigureDocument):
            continue
        figure = document
        names = dataset_view_names(row, (element,))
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
                ports = (_dataset_source_port(row, item) for item in element.inputs[layer.role])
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


def _table_printed_names(table: TableDocument, source: FigureNames) -> FigureNames:
    axes = {}
    coordinates = {}
    for column in table.columns:
        field = column.value.variable if isinstance(column.value, VariableBinding) else column.value
        if column.header is None and field in source.axes:
            axes[field] = source.axes[field]
        if field in source.coordinates:
            coordinates[field] = source.coordinates[field]
    return FigureNames(axes=axes, coordinates=coordinates)
