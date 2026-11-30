"""Current Task names for the dataset sources of a planned figure."""

from collections.abc import Callable, Iterable, Mapping
from functools import cache

from feedbax.contracts.figure_document import RuleLayer, SpanLayer
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.request_specs import ReportFigureAxisNames
from feedbax.contracts.studio_figure import FigureTaskNames
from feedbax.planner.project_plan import (
    ElementKey, PlannedAnalyzeRun, PlannedElement, PlannedInput, PlannedRow, PlannedRun, RunKey,
)
from feedbax.plot.figure_labels import inferred_figure_axes


def _shared(groups: Iterable[dict[str, str]]) -> dict[str, str]:
    agreed: set[tuple[str, str]] | None = None
    for group in groups:
        names = set(group.items())
        agreed = names if agreed is None else agreed & names
    return dict(sorted(agreed or ()))


def figure_task_names(
    row: Callable[[RunKey], PlannedRow | None], figures: Iterable[PlannedElement],
) -> dict[str, FigureTaskNames]:
    """Resolve current names by data role, following Analyze elements to their Evaluate rows."""
    def element(key: ElementKey) -> PlannedElement:
        run = row(key.run)
        assert isinstance(run, PlannedAnalyzeRun)
        return run.elements[key]

    @cache
    def source_names(key: RunKey | ElementKey | None) -> tuple[dict[str, str], dict[str, str]]:
        if isinstance(key, ElementKey):
            source = element(key)
            sources = [
                source_names(binding.element or binding.producer)
                for bindings in source.inputs.values() for binding in bindings
                if isinstance(binding.member.reference, ProductRef)
            ]
            return _shared(signals for signals, _ in sources), _shared(variables for _, variables in sources)
        if key is not None and isinstance(run := row(key), PlannedRun) and run.dataset_port is not None:
            return {
                name: field.label for name, field in run.dataset_port.variables.items()
                if name.startswith("/v1/task/output/") and field.label is not None
            }, dict(run.task_variable_labels)
        return {}, {}

    roles: dict[str, list[FigureTaskNames]] = {}
    for figure in figures:
        for role, bindings in figure.inputs.items():
            names = roles.setdefault(role, [])
            for binding in bindings:
                key = binding.element or binding.producer
                signals, variables = source_names(key)
                ref = binding.member.reference
                port = None
                if isinstance(key, ElementKey) and isinstance(ref, ProductRef):
                    port = element(key).outputs.get(ref.role)
                elif isinstance(key, RunKey) and isinstance(run := row(key), PlannedRun):
                    port = run.dataset_port
                axes = {}
                if isinstance(port, DatasetPort):
                    for name, label in signals.items():
                        if (field := port.variables.get(name)) is not None:
                            axes[name] = f"{label} ({field.units})" if field.units else label
                names.append(FigureTaskNames(axes=axes, variables=variables))

    return {
        role: FigureTaskNames(
            axes=_shared(source.axes for source in sources),
            variables=_shared(source.variables for source in sources),
        )
        for role, sources in roles.items()
    }


def report_figure_axis_names(
    row: Callable[[RunKey], PlannedRow | None], inputs: Mapping[str, PlannedInput],
) -> ReportFigureAxisNames:
    """Select Task names the bound figures use as inferred axis titles."""
    result: ReportFigureAxisNames = {}
    for role, binding in inputs.items():
        if (key := binding.element) is None or not isinstance(producer := row(key.run), PlannedAnalyzeRun):
            continue
        if (figure := producer.figures.get(key.name)) is None:
            continue
        first_layers = {}
        for layer in figure.layers:
            if not isinstance(layer, RuleLayer | SpanLayer):
                first_layers.setdefault(layer.panel, layer)
        names = figure_task_names(row, (producer.elements[key],))
        axes: dict[str, dict[str, str]] = {}
        for panel in figure.layout:
            if (layer := first_layers.get(panel.name)) is None or (source := names.get(layer.role)) is None:
                continue
            for name in inferred_figure_axes(panel, layer).values():
                if name in source.axes:
                    axes.setdefault(layer.role, {})[name] = source.axes[name]
        if axes:
            result[role] = axes
    return result
