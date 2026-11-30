"""Declare one-replica training methods for package discovery."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import TYPE_CHECKING, Any, NamedTuple

from feedbax.contracts.objective_document import objective_term_labels
from feedbax.contracts.trial_bindings import TrainingInputDriver
from feedbax.plugins.declarations import (
    CallableDeclaration,
    DeclarationRegistry,
    DistributionSource,
    ResolvedDeclaration,
    mark_callable,
)

if TYPE_CHECKING:
    from jax import Array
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
    """A metric a method reports under ``key``. Run rules rank by the final value of a ``ranked`` one, which must be a
    scalar."""

    key: str
    label: str
    ranked: bool = True


@dataclass(frozen=True)
class TermMetric:
    """A mapping metric a method reports under ``key``, one child per Objective term, keyed by its report key."""

    key: str
    label: str


type MethodMetric = Metric | TermMetric
type MetricPath = tuple[str, ...]
type MetricLabels = tuple[tuple[MetricPath, str], ...]
"""Each metric path a method reports, with its label, in the order Studio shows them."""


def labelled_metrics[T](labels: MetricLabels, values: Mapping[MetricPath, T]) -> list[tuple[MetricPath, str, T]]:
    """The declared ones of ``values`` with their labels, in declaration order."""
    return [(path, label, values[path]) for path, label in labels if path in values]


def undeclared_metrics(labels: MetricLabels, paths: Iterable[MetricPath]) -> tuple[MetricPath, ...]:
    """The reported paths a method did not declare, in the order it reports them."""
    declared = {path for path, _ in labels}
    return tuple(path for path in paths if path not in declared)
type MethodDrivenInputs[S: BaseModel] = Sequence[str] | Callable[[S], Sequence[str]]
type MethodInit[S: BaseModel] = Callable[[S, Graph, Array], TrainingState]
type MethodUpdate[S: BaseModel] = Callable[
    [TrainingState, TrainingContext[S]], tuple[TrainingState, TrainingMetrics]
]


@dataclass(frozen=True, kw_only=True)
class TrainingMethodDeclaration(CallableDeclaration):
    init: MethodInit[Any]
    metrics: tuple[MethodMetric, ...] = ()
    driven_inputs: MethodDrivenInputs[Any] = ()


def training_method[S: BaseModel](
    *, settings: type[S], init: MethodInit[S], key: str | None = None,
    label: str | None = None, renamed_from: tuple[str, ...] = (), metrics: Sequence[MethodMetric] = (),
    driven_inputs: MethodDrivenInputs[S] = (),
) -> Callable[[MethodUpdate[S]], MethodUpdate[S]]:
    """Mark a scalar update for package discovery.

    Declare the top-level metrics the update reports, in the order Studio shows them; a metric the update reports and
    does not declare is not shown. Declare driven Model input keys directly, or derive them from the validated method
    settings.
    """
    keys = [metric.key for metric in metrics]
    if len(set(keys)) != len(keys):
        raise TypeError("Training metrics must declare distinct keys")
    declaration = TrainingMethodDeclaration(
        settings_model=settings, init=init, key=key, label=label,
        renamed_from=renamed_from, metrics=tuple(metrics), driven_inputs=driven_inputs,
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
    driven_inputs: MethodDrivenInputs[Any] = ()

    @property
    def metric_names(self) -> frozenset[str]:
        """The scalar metrics run rules rank by."""
        return frozenset(metric.key for metric in self.metrics if isinstance(metric, Metric) and metric.ranked)

    def metric_labels(self, objective: ObjectiveDocument) -> MetricLabels:
        """The labelled metric paths of the update under ``objective``; a term metric has one per Objective term."""
        terms = objective_term_labels(objective)
        return tuple(
            entry for metric in self.metrics for entry in (
                (((metric.key,), metric.label),) if isinstance(metric, Metric) else tuple(
                    ((metric.key, key), f"{metric.label} · {label}") for key, label in terms.items()
                )
            )
        )

    def input_driver(self, settings: BaseModel) -> TrainingInputDriver | None:
        keys = self.driven_inputs(settings) if callable(self.driven_inputs) else self.driven_inputs
        label = self.label or self.key
        if (
            isinstance(keys, str) or not isinstance(keys, Sequence)
            or any(not isinstance(key, str) or not key.strip() for key in keys)
            or len(set(keys)) != len(keys)
        ):
            raise ValueError(f"{label} must declare a sequence of distinct Model input keys.")
        return TrainingInputDriver(label, tuple(keys)) if keys else None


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
