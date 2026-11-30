"""Current Task names for the dataset sources of a planned figure."""

from collections.abc import Iterable, Mapping
from functools import cache

from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.studio_figure import FigureTaskNames
from feedbax.planner.project_plan import ElementKey, PlannedElement, PlannedRun, ProjectPlan, RunKey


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


def figure_task_names(
    plan: ProjectPlan, figures: Iterable[PlannedElement],
) -> dict[str, FigureTaskNames]:
    """Resolve current names by data role, following Analyze elements to their Evaluate rows."""
    elements = plan.elements

    @cache
    def source_names(key: RunKey | ElementKey | None) -> FigureTaskNames:
        if isinstance(key, ElementKey):
            element = elements[key]
            sources = [
                source_names(binding.element or binding.producer)
                for bindings in element.inputs.values() for binding in bindings
                if isinstance(binding.member.reference, ProductRef)
            ]
            return FigureTaskNames(
                axes=_shared(source.axes for source in sources),
                variables=_shared(source.variables for source in sources),
                coordinates=_shared_values(source.coordinates for source in sources),
            )
        if key is not None and isinstance(run := plan.row(key), PlannedRun) and run.dataset_port is not None:
            return FigureTaskNames(axes={
                name: field.label for name, field in run.dataset_port.variables.items()
                if name.startswith("/v1/task/output/") and field.label is not None
            }, variables=dict(run.task_variable_labels), coordinates=run.trial_value_names)
        return FigureTaskNames(axes={}, variables={})

    roles: dict[str, list[FigureTaskNames]] = {}
    for figure in figures:
        for role, bindings in figure.inputs.items():
            names = roles.setdefault(role, [])
            for binding in bindings:
                key = binding.element or binding.producer
                task = source_names(key)
                ref = binding.member.reference
                port = None
                if isinstance(key, ElementKey) and isinstance(ref, ProductRef):
                    port = elements[key].outputs.get(ref.role)
                elif isinstance(key, RunKey) and isinstance(run := plan.row(key), PlannedRun):
                    port = run.dataset_port
                axes = {}
                if isinstance(port, DatasetPort):
                    for name, label in task.axes.items():
                        if (field := port.variables.get(name)) is not None:
                            axes[name] = f"{label} ({field.units})" if field.units else label
                    for name, field in port.coordinates.items():
                        variable = field.label if name.startswith("/v1/task/variable/") else None
                        if variable is not None:
                            axes[name] = f"{variable} ({field.units})" if field.units and field.units != "1" else variable
                names.append(task.model_copy(update={"axes": axes}))

    return {
        role: FigureTaskNames(
            axes=_shared(source.axes for source in sources),
            variables=_shared(source.variables for source in sources),
            coordinates=_shared_values(source.coordinates for source in sources),
        )
        for role, sources in roles.items()
    }
