"""Declare one-replica training methods for package discovery."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from inspect import Parameter, signature
from typing import TYPE_CHECKING, Any, NamedTuple

from feedbax.contracts.objective_document import objective_term_labels
from feedbax.contracts.train_guard import Guard, guard_problems, metric_name
from feedbax.contracts.trial_bindings import DrivenInputs, InputDriver, input_driver
from feedbax.plugins.declarations import (
    CallableDeclaration,
    DeclarationRegistry,
    DistributionSource,
    ResolvedDeclaration,
    mark_callable,
)

if TYPE_CHECKING:
    from jax import Array

    from feedbax.contracts.operation import DatasetPort
    from jaxtyping import PyTree
    from pydantic import BaseModel

    from feedbax.contracts.objective_document import ObjectiveDocument
    from feedbax.runtime.graph import Graph
    from feedbax.training.method_runtime import TrainingContext


class TrainingState(NamedTuple):
    """The graph and the method's remaining persistent array PyTree."""

    model: Graph
    extra: PyTree[Array] = ()


type TrainingMetrics = Mapping[str, Array | TrainingMetrics]


@dataclass(frozen=True)
class Metric:
    """A metric a method reports under ``key``, shown live and in Studio's training chart. Run rules rank by the final
    value of a ``ranked`` one, which must be a scalar."""

    key: str
    label: str
    ranked: bool = True
    units: str | None = None


@dataclass(frozen=True)
class TermMetric:
    """A mapping metric a method reports under ``key``, one child per Objective term, keyed by its report key."""

    key: str
    label: str


type MetricCoordinate = str | float
type MetricCoords = Mapping[str, Sequence[MetricCoordinate]]


@dataclass(frozen=True)
class ArrayMetric:
    """An array a method reports under ``key`` on each update, with one named dimension per axis.

    ``coords`` gives the values along some dimensions, directly or as a function of the validated settings; a dimension
    without them is indexed from 0. A ``time`` dimension is the trial's step index. The array is saved with every update
    and is not shown live or in Studio's training chart.
    """

    key: str
    label: str
    dims: tuple[str, ...]
    units: str | None = None
    coords: MetricCoords | Callable[[Any], MetricCoords] | None = None

    def __post_init__(self) -> None:
        if (
            not self.dims or any(not isinstance(dim, str) or not dim.strip() for dim in self.dims)
            or len(set(self.dims)) != len(self.dims)
        ):
            raise TypeError(f"{self.label} must declare distinct, named dimensions")
        if isinstance(self.coords, Mapping) and not set(self.coords) <= set(self.dims):
            raise TypeError(f"{self.label} declares coordinates for dimensions it does not have")


type MethodMetric = Metric | TermMetric | ArrayMetric
type MetricPath = tuple[str, ...]
type MetricLabels = tuple[tuple[MetricPath, str], ...]
"""Each metric path a method reports, with its label, in the order Studio shows them."""


@dataclass(frozen=True)
class MetricDescription:
    """What a saved metric history states about one metric path."""

    path: MetricPath
    label: str
    units: str | None = None
    dims: tuple[str, ...] = ()
    coords: Mapping[str, tuple[MetricCoordinate, ...]] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        """The stored form, without default values."""
        return {
            "path": list(self.path), "label": self.label,
            **({"units": self.units} if self.units is not None else {}),
            **({"dims": list(self.dims)} if self.dims else {}),
            **({"coords": {dim: list(values) for dim, values in self.coords.items()}} if self.coords else {}),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> MetricDescription:
        coords = record.get("coords", {})
        description = cls(
            path=tuple(record["path"]), label=record["label"], units=record.get("units"),
            dims=tuple(record.get("dims", ())), coords={dim: tuple(values) for dim, values in coords.items()},
        )
        if (
            not isinstance(description.label, str) or not (description.units is None or isinstance(description.units, str))
            or any(not isinstance(dim, str) for dim in description.dims) or not set(coords) <= set(description.dims)
            or any(not _coordinate(value) for values in description.coords.values() for value in values)
        ):
            raise ValueError("Invalid Train metric description")
        return description


TRAIN_METRICS_SCHEMA = "feedbax.train_metrics.v1"
"""The dataset a Train's metrics are read as: dimensions ``update``, ``replicate``, then each metric's own."""


def metric_variable(path: MetricPath) -> str:
    """The dataset variable that holds a metric path."""
    return "/".join(path)


def metric_dataset_port(descriptions: Iterable[MetricDescription], replicas: tuple[str, ...]) -> DatasetPort:
    """The fields of the dataset a history with ``descriptions`` and ``replicas`` reads as.

    A declared coordinate is text when any of its values is, and numeric otherwise; a text value is its own label. A
    dimension without coordinates is indexed from 0. A variable's dtype is the stored one, so it is left open here.
    """
    from feedbax.contracts.dataset import REPLICATE_DIM, FieldDescriptor, replica_coordinate
    from feedbax.contracts.operation import DatasetPort
    from feedbax.contracts.rollout_dataset import UPDATE, UPDATE_COORDINATE

    variables, coordinates = {}, {UPDATE: UPDATE_COORDINATE, REPLICATE_DIM: replica_coordinate(replicas)}
    for description in descriptions:
        variables[metric_variable(description.path)] = FieldDescriptor(
            dims=(UPDATE, REPLICATE_DIM, *description.dims), units=description.units, label=description.label,
        )
        for dim in description.dims:
            values = description.coords.get(dim)
            text = values is not None and any(isinstance(value, str) for value in values)
            field = FieldDescriptor(
                dims=(dim,), dtype="text" if text else "float" if values is not None else "int",
                inline_values=tuple(str(value) for value in values) if text and values is not None else None,
            )
            if coordinates.setdefault(dim, field) != field:
                raise ValueError(f"Two metrics give different coordinates along {dim}")
    return DatasetPort(
        schema_ids=(TRAIN_METRICS_SCHEMA,), variables=variables, coordinates=coordinates,
        value_labels={
            dim: {value: value for value in field.inline_values}
            for dim, field in coordinates.items() if dim != REPLICATE_DIM and field.inline_values is not None
        },
    )


def _coordinate(value: Any) -> bool:
    return isinstance(value, str) or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _resolved_coords(metric: ArrayMetric, settings: BaseModel) -> dict[str, tuple[MetricCoordinate, ...]]:
    coords = metric.coords(settings) if callable(metric.coords) else metric.coords or {}
    if not set(coords) <= set(metric.dims):
        raise ValueError(f"{metric.label} gives coordinates for dimensions it does not have")
    resolved = {}
    for dim in metric.dims:
        if dim in coords:
            values = tuple(value if isinstance(value, str) else float(value) for value in coords[dim])
            if not all(_coordinate(value) for value in values):
                raise ValueError(f"{metric.label} gives coordinates along {dim} that are neither text nor numbers")
            resolved[dim] = values
    return resolved


def labelled_metrics[T](labels: MetricLabels, values: Mapping[MetricPath, T]) -> list[tuple[MetricPath, str, T]]:
    """The declared ones of ``values`` with their labels, in declaration order."""
    return [(path, label, values[path]) for path, label in labels if path in values]


def undeclared_metrics(declared: Iterable[MetricPath], paths: Iterable[MetricPath]) -> tuple[MetricPath, ...]:
    """The reported paths a method did not declare, in the order it reports them."""
    known = set(declared)
    return tuple(path for path in paths if path not in known)


type MethodInit[S: BaseModel] = Callable[[S, Graph, Array], TrainingState]
type MethodUpdate[S: BaseModel] = Callable[
    [TrainingState, TrainingContext[S]], tuple[TrainingState, TrainingMetrics]
]


@dataclass(frozen=True, kw_only=True)
class TrainingMethodDeclaration(CallableDeclaration):
    init: MethodInit[Any]
    metrics: tuple[MethodMetric, ...] = ()
    driven_inputs: DrivenInputs[Any] = ()
    inputs: Mapping[str, DatasetPort] = field(default_factory=dict)


def training_method[S: BaseModel](
    *, settings: type[S], init: MethodInit[S], key: str | None = None,
    label: str | None = None, renamed_from: tuple[str, ...] = (), metrics: Sequence[MethodMetric] = (),
    driven_inputs: DrivenInputs[S] = (), inputs: Mapping[str, DatasetPort] | None = None,
) -> Callable[[MethodUpdate[S]], MethodUpdate[S]]:
    """Mark a scalar update for package discovery.

    Declare the top-level metrics the update reports, in the order Studio shows them; a metric the update reports and
    does not declare is not shown. Declare driven Model input keys directly, or derive them from the validated method
    settings. Declare the Dataset roles the update reads from upstream steps, as a synthesis method does; the update
    reads each bound Dataset as ``ctx.datasets[role]``.
    """
    if inputs and "checkpoint" in inputs:
        raise TypeError("Train reserves the checkpoint input role")
    keys = [metric.key for metric in metrics]
    if len(set(keys)) != len(keys):
        raise TypeError("Training metrics must declare distinct keys")
    declaration = TrainingMethodDeclaration(
        settings_model=settings, init=init, key=key, label=label,
        renamed_from=renamed_from, metrics=tuple(metrics), driven_inputs=driven_inputs, inputs=dict(inputs or {}),
    )
    arguments = signature(init).parameters.values()
    parameter = next(iter(arguments), None)
    if parameter is None:
        raise TypeError("Training init must accept settings, model, and key")
    annotation = parameter.annotation
    if isinstance(annotation, str):
        annotation = getattr(init, "__globals__", {}).get(annotation, annotation)
    if annotation not in (Parameter.empty, settings, settings.__name__, settings.__qualname__):
        raise TypeError("Training init settings annotation differs from the declared settings model")

    def decorate(update: MethodUpdate[S]) -> MethodUpdate[S]:
        return mark_callable(update, declaration)

    return decorate


@dataclass(frozen=True, kw_only=True)
class RegisteredTrainingMethod:
    key: str
    source: DistributionSource
    settings_model: type[BaseModel]
    label: str | None
    renamed_from: tuple[str, ...]
    init: MethodInit[Any]
    update: MethodUpdate[Any]
    metrics: tuple[MethodMetric, ...]
    driven_inputs: DrivenInputs[Any] = ()
    inputs: Mapping[str, DatasetPort] = field(default_factory=dict)

    @property
    def metric_names(self) -> frozenset[str]:
        """The scalar metrics run rules rank by."""
        return frozenset(metric.key for metric in self.metrics if isinstance(metric, Metric) and metric.ranked)

    def metric_descriptions(self, objective: ObjectiveDocument, settings: BaseModel) -> tuple[MetricDescription, ...]:
        """Every metric path the update declares under ``objective``, described as its saved history states it."""
        terms = objective_term_labels(objective)
        return tuple(
            entry for metric in self.metrics for entry in (
                (MetricDescription((metric.key,), metric.label, metric.units),) if isinstance(metric, Metric)
                else (MetricDescription(
                    (metric.key,), metric.label, metric.units, metric.dims, _resolved_coords(metric, settings),
                ),) if isinstance(metric, ArrayMetric)
                else tuple(MetricDescription((metric.key, key), f"{metric.label} · {label}") for key, label in terms.items())
            )
        )

    def metric_labels(self, objective: ObjectiveDocument) -> MetricLabels:
        """The labelled paths Studio shows live and in its training chart: every declared path but an array metric's."""
        terms = objective_term_labels(objective)
        return tuple(
            entry for metric in self.metrics for entry in (
                (((metric.key,), metric.label),) if isinstance(metric, Metric)
                else () if isinstance(metric, ArrayMetric)
                else tuple(((metric.key, key), f"{metric.label} · {label}") for key, label in terms.items())
            )
        )

    def guard_problems(
        self, guards: Sequence[Guard], objective: ObjectiveDocument, *, target: int,
    ) -> list[tuple[str, str]]:
        """Each problem of ``guards`` on a Train of this method, under ``objective``, whose last update is ``target``."""
        return guard_problems(
            guards, metrics={metric_name(path): label for path, label in self.metric_labels(objective)},
            arrays=frozenset(metric.key for metric in self.metrics if isinstance(metric, ArrayMetric)), target=target,
        )

    def input_driver(self, settings: BaseModel) -> InputDriver | None:
        return input_driver(self.label or self.key, self.driven_inputs, settings)


class TrainingMethodRegistry:
    def __init__(self) -> None:
        self._declarations = DeclarationRegistry[RegisteredTrainingMethod]("training method")

    def register_declaration(
        self, function: MethodUpdate[Any], declaration: TrainingMethodDeclaration,
        *, key: str, source: DistributionSource,
    ) -> None:
        entry = RegisteredTrainingMethod(
            key=key, source=source, update=function, init=declaration.init,
            settings_model=declaration.settings_model, label=declaration.label,
            renamed_from=declaration.renamed_from, metrics=declaration.metrics, driven_inputs=declaration.driven_inputs,
            inputs=declaration.inputs,
        )
        self._declarations.add(key, source, function, entry, renamed_from=declaration.renamed_from)

    def keys(self) -> tuple[str, ...]:
        return self._declarations.keys()

    def declaration_record(self, key: str) -> ResolvedDeclaration[RegisteredTrainingMethod]:
        return self._declarations.resolve(key)

    def resolve(self, key: str) -> RegisteredTrainingMethod:
        return self.declaration_record(key).value

    def seal(self) -> None:
        self._declarations.seal()
