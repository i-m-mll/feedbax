"""The fields of a saved Evaluate, declared before its trials run."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING

from feedbax.compiler.model_anchors import anchored_outputs
from feedbax.contracts.dataset import REPLICATE_DIM, FieldDType, FieldDescriptor, element_axes
from feedbax.contracts.expression_units import canonical_unit
from feedbax.contracts.expression_values import DrawValue, Level, ValueBase, ValueType
from feedbax.contracts.model_attachment import is_trial_binding
from feedbax.contracts.outputs import Custody, Produces, custody
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.operation import DatasetPort, with_coordinate_value_labels
from feedbax.contracts.outputs import SUMMARY
from feedbax.contracts.rollout_dataset import (
    EPOCH_FIELDS, XY, XY_NAMES, RolloutModelOutput, UpdateAxis, intervention_key, point_field, rollout_coordinates,
    rollout_leading, rollout_signal_field, task_field, term_field, trial_variable_key, value_dtype,
)
from feedbax.contracts.semantic_values import model_state_address, semantic_key
from feedbax.contracts.task_document import TaskDocument
from feedbax.execution.trial_places import TrialPlacePlan, bind_trial_places
from feedbax.execution.trial_resolution import objective_observation_sources
from feedbax.trial_dataset_coordinates import planned_trial_variable_fields

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from feedbax.compiler.model_signals import ModelMeasureScope
    from feedbax.component_registry import ComponentRegistry
    from feedbax.contracts.model_document import ModelDocument
    from feedbax.contracts.retained_state import RetainedStateField
    from feedbax.dataset import Dataset, Variable
    from feedbax.objectives.document import ObjectiveExecutor
    from feedbax.tasks.document import TrialSource


def rollout_places(
    objective: ObjectiveExecutor | None, task: TrialSource, model: ModelDocument,
    components: ComponentRegistry, scope: ModelMeasureScope,
) -> TrialPlacePlan:
    return bind_trial_places(objective, task, anchored_outputs(model, components, scope.leaves))


_TOTAL_DIMS = frozenset({"condition", "checkpoint", "update", REPLICATE_DIM})
"""The dimensions of a run's totals: a value for each Model it evaluates, and nothing finer."""


def discrete_trial_variables(task: TrialSource, document: TaskDocument | None) -> tuple[str, ...]:
    """The Task variables a trial clock groups by: those with one value per trial that take a finite set of values, a
    discrete type or one the evaluation's validation trials or Set axes assign."""
    choices = {
        variable.id for variable in document.variables
        if isinstance(variable.value, DrawValue) and variable.value.family == "choice"
    } if document is not None else set()
    if document is not None:
        choices.update(document.validation_trials[0].variables, document.validation_set_axes)
    return tuple(
        value.id for value in task.interface.variables
        if value.level < Level.STEP and (value.type.base != ValueBase.REAL or value.id in choices)
    )


def _indexes(field: FieldDescriptor) -> bool:
    """Whether a coordinate indexes a run's ``summary``: one of its trials or totals, or a dimension alone."""
    return set(field.dims) <= _TOTAL_DIMS | {"trial"} or len(field.dims) == 1


_ITEM_BYTES: Mapping[FieldDType, int] = MappingProxyType({"bool": 1, "int": 4, "float": 4, "complex": 8})
"""The bytes of one stored value of each dtype, at the rollout's 32-bit precision."""


@dataclass(frozen=True)
class KeptSize:
    """The bytes an Evaluate run stores of each output it can record, were it kept."""

    fields: Mapping[str, int]
    """Each output by name: ``summary``, and each field with the masks kept with it."""

    def times(self, copies: int) -> KeptSize:
        return KeptSize(MappingProxyType({key: size * copies for key, size in self.fields.items()}))

    def most(self, other: KeptSize) -> KeptSize:
        """The larger of two runs' sizes, output by output, for a run that evaluates one of them."""
        fields = {key: max(size, other.fields.get(key, 0)) for key, size in self.fields.items()}
        return KeptSize(MappingProxyType({**other.fields, **fields}))

    def kept(self, produces: Produces) -> int:
        """The bytes of the outputs ``produces`` marks kept."""
        return sum(size for name, size in self.fields.items() if custody(produces, name) is Custody.KEPT)


@dataclass(frozen=True)
class FieldItems:
    """Which of an Evaluate run's outputs hold each field it records."""

    holders: Mapping[str, tuple[str, ...]]
    """Each variable and coordinate with the outputs that hold it, in their order: a field its own, a mask each output
    of a field it is stored with, a coordinate ``summary`` or each output whose fields use its dimensions."""

    def read(self, names: Iterable[str]) -> tuple[str, ...]:
        """The outputs a reader of ``names`` opens, in order: ``summary``, each output of a field named, and for each
        mask or coordinate named that none of those holds, its first holder. A name the run does not record adds
        nothing."""
        chosen = {SUMMARY}
        shared = []
        for name in names:
            match self.holders.get(name, ()):
                case (own,):
                    chosen.add(own)
                case ():
                    pass
                case holders:
                    shared.append(holders)
        for holders in shared:
            if chosen.isdisjoint(holders):
                chosen.add(holders[0])
        return (SUMMARY, *sorted(chosen - {SUMMARY}))

    def unopened(self, outputs: Collection[str]) -> frozenset[str]:
        """The fields the run records that none of ``outputs`` holds: what a reader opening only those cannot see."""
        return frozenset(name for name, holders in self.holders.items() if not any(item in outputs for item in holders))


@dataclass(frozen=True)
class EvaluationFields:
    port: DatasetPort
    stored_variables: Mapping[str, FieldDescriptor]
    clock: Mapping[str, FieldDescriptor]
    source: str
    size: KeptSize = KeptSize(MappingProxyType({}))
    """The bytes of each output the run can record, for one Model: one replicate at one update."""
    companions: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    """The masks stored with each field that has any."""
    opaque: tuple[str, ...] = ()
    """The key prefixes, ending in ``/``, of the states whose leaves are known only once the Model is realized."""
    unrecorded: frozenset[str] = frozenset()
    """Declared fields a run does not record (``narrowed``)."""
    labels: Mapping[str, str] = MappingProxyType({})
    """Each output's label as Plan names it, ``summary`` excepted."""
    viewed: frozenset[str] = frozenset()
    """The outputs Scene and trial replay cannot draw without: the Model states that are positions or configurations.
    The epoch boundaries they also read are in ``summary``."""
    axis_values: Mapping[str, tuple[str | int, ...]] = MappingProxyType({})
    """The values of each coordinate along an element axis: ``xy``'s names and each Model state component's index."""
    trial_clock: frozenset[str] = frozenset()
    """The variables of each trial's clock that ``summary`` holds: the epoch fields, and each discrete Task variable
    with one value per trial that is not a coordinate."""

    def summarized(self, key: str, field: FieldDescriptor) -> bool:
        """Whether ``summary`` holds variable ``key``: one of the run's totals, or a field of its trial clock."""
        return set(field.dims) <= _TOTAL_DIMS or key in self.trial_clock

    def produces(self, kept: Callable[[str], bool], marked: Mapping[str, bool]) -> dict[str, bool | None]:
        """The outputs a run makes, all kept, as its launch names them: each declared output ``kept`` accepts; and for
        each opaque state, its prefix where ``kept`` accepts it and the entries of ``marked`` below it, which decide
        its leaves as they decide ``kept``, a leaf not kept being one not made."""
        made, unmade = Custody.KEPT.stored, Custody.NOT_MADE.stored
        opaque = {prefix: made for prefix in self.opaque if kept(prefix)} | {
            entry: made if value else unmade for entry, value in marked.items() if entry.startswith(self.opaque)
        }
        return {name: made for name in self.size.fields if kept(name)} | opaque

    def outputs_of(self, key: str) -> tuple[str, ...]:
        """The outputs variable ``key`` is stored in: ``summary``, each field a mask is stored with, or its own."""
        if self.summarized(key, self.port.variables[key]):
            return ("summary",)
        return tuple(field for field, masks in self.companions.items() if key in masks) or (key,)

    def narrowed(self, kept: Callable[[str], bool]) -> EvaluationFields:
        """These fields less the outputs ``kept`` refuses. ``summary`` is always recorded whole, with every coordinate
        that indexes it, so it is the same whatever a run keeps; another coordinate only a dropped field used goes with
        that field."""
        dropped = {
            key for key in self.port.variables
            if not any(output == "summary" or kept(output) for output in self.outputs_of(key))
        }
        if not dropped:
            return self
        variables = {key: field for key, field in self.port.variables.items() if key not in dropped}
        used = {dim for field in variables.values() for dim in field.dims} | _TOTAL_DIMS | {"trial"}
        coordinates = {
            key: field for key, field in self.port.coordinates.items()
            if key in self.clock or _indexes(field) or set(field.dims) <= used
        }
        return EvaluationFields(
            self.port.model_copy(update={"variables": variables, "coordinates": coordinates}),
            MappingProxyType({key: field for key, field in self.stored_variables.items() if key not in dropped}),
            self.clock, self.source, self.size,
            MappingProxyType({key: masks for key, masks in self.companions.items() if key not in dropped}),
            self.opaque, self.unrecorded | dropped, self.labels, self.viewed, self.axis_values, self.trial_clock,
        )

    def _groups(
        self, variables: Mapping[str, FieldDescriptor], coordinates: Mapping[str, FieldDescriptor],
    ) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
        """A run's outputs, each with the variables and coordinates it holds: ``summary``, with the run's totals, its
        trial clock and its index coordinates (those of the run's trials and of each dimension alone), then each
        recorded field with the masks stored with it, in the order of their keys. An output also holds each coordinate
        whose dimensions its fields use."""
        summary = tuple(name for name, field in variables.items() if self.summarized(name, field))
        index = {name for name, field in coordinates.items() if _indexes(field)}
        masks = {mask for group in self.companions.values() for mask in group}

        def held(names: tuple[str, ...], explicit: set[str] = set()) -> tuple[tuple[str, ...], tuple[str, ...]]:
            fields = {**variables, **coordinates}
            used = {dim for name in (*names, *explicit) for dim in fields[name].dims}
            return names, tuple(
                name for name, field in coordinates.items() if name in explicit or set(field.dims) <= used
            )

        groups = {SUMMARY: held(summary, index)}
        stored = set(summary)
        for name in sorted(variables.keys() - masks - stored):
            group = (name, *(mask for mask in self.companions.get(name, ()) if mask in variables))
            groups[name] = held(group)
            stored.update(group)
        if missing := variables.keys() - stored:
            raise ValueError(f"Evaluate of {self.source} stores mask {min(missing)!r} with no field.")
        return groups

    def outputs(self, dataset: Dataset) -> dict[str, Dataset]:
        """A run's outputs, each read lazily from ``dataset``, ``summary`` with its attributes."""
        descriptor = dataset.descriptor
        return {
            name: dataset.part(variables, coords=coords, attrs=name == SUMMARY)
            for name, (variables, coords) in self._groups(descriptor.variables, descriptor.coords).items()
        }

    def items(self) -> FieldItems:
        """Which of the run's outputs hold each field of its port."""
        holders: dict[str, tuple[str, ...]] = {}
        for output, (variables, coords) in self._groups(self.port.variables, self.port.coordinates).items():
            for name in (*variables, *coords):
                holders[name] = (*holders.get(name, ()), output)
        return FieldItems(MappingProxyType(holders))

    def kept(self, key: str) -> bool:
        """Whether a run records ``key``; a field never declared is, so that ``variable`` refuses it."""
        return key not in self.unrecorded

    def variable(self, key: str, values: ArrayLike, leading: tuple[str, ...]) -> Variable:
        """Place one emitted field on its declared axes, preserving its existing stored metadata."""
        import numpy as np

        from feedbax.dataset import Variable

        if (field := self.stored_variables.get(key)) is None:
            raise ValueError(f"Evaluate of {self.source} writes undeclared field {key!r}.")
        array = np.asarray(values)
        return Variable.from_field(array.reshape((1,) * len(leading) + array.shape), field, field.dims)

    def verify(self, result: Dataset) -> None:
        """Reject a writer that emits a different field set, axes, or dtype from its declaration."""
        descriptor = result.descriptor
        for declared, saved in ((self.port.variables, descriptor.variables), (self.port.coordinates, descriptor.coords)):
            if extra := saved.keys() - declared.keys():
                raise ValueError(f"Evaluate of {self.source} writes undeclared field {min(extra)!r}.")
            if missing := declared.keys() - saved.keys():
                raise ValueError(f"Evaluate of {self.source} does not write declared field {min(missing)!r}.")
            for key, field in declared.items():
                found = saved[key]
                if found.dims != field.dims:
                    raise ValueError(
                        f"Evaluate of {self.source} field {key!r} uses dimensions {found.dims}, declared {field.dims}."
                    )
                if field.dtype is not None and (dtype := result.field_dtype(key)) not in (field.dtype, None):
                    raise ValueError(f"Evaluate of {self.source} field {key!r} has dtype {dtype}, declared {field.dtype}.")


def _axes(key: str, shape: tuple[int, ...], leading: tuple[str, ...]) -> tuple[str, ...]:
    return (*leading, *element_axes(key, shape))


def declare_evaluation_fields(
    task: TrialSource, schema: str, update_axis: UpdateAxis | None, *,
    documented_task: TaskDocument | None,
    trials: tuple[str, ...],
    objective: ObjectiveExecutor | None,
    places: TrialPlacePlan,
    scope: ModelMeasureScope,
    model_states: tuple[RetainedStateField, ...] = (),
    model_outputs: tuple[RolloutModelOutput, ...] = (),
    signal_labels: Mapping[str, str | None] | None = None,
    intervention_labels: Mapping[str, str] | None = None,
    variable_labels: Mapping[str, str] | None = None,
    objective_labels: Mapping[str, str] | None = None,
    objective_units: Mapping[str, str | None] | None = None,
    output_labels: Mapping[str, str] | None = None,
    value_labels: Mapping[str, Mapping[str, str]] | None = None,
    opaque_owners: tuple[tuple[str, ...], ...] = (),
) -> EvaluationFields:
    """Declare every field a saved Evaluate can record: ``model_states``, every root output in ``model_outputs``,
    and each output the Objective observes that is neither. ``EvaluationFields.narrowed`` keeps those a run records.
    """
    leading = rollout_leading(update_axis)
    trial = (*leading, "trial")
    transition = (*trial, "transition")
    stored = {}
    variables = {}
    companions: dict[str, tuple[str, ...]] = {}
    def member_label(name: str, authored: str | None, kind: str, number: int) -> str:
        label = authored or name
        return f"{kind} {number}" if is_trial_binding(label) else label

    signal_names = {
        signal.id: member_label(signal.name, (signal_labels or {}).get(signal.id), "Task signal", number)
        for number, signal in enumerate(task.interface.signals, 1)
    }
    signal_name_set = set(signal_names.values())
    task_names = {}
    for number, variable in enumerate(task.interface.variables, 1):
        label = member_label(variable.name, (variable_labels or {}).get(variable.id), "Task variable", number)
        task_names[variable.id] = f"{label} · Variable" if label in signal_name_set else label

    shapes: dict[str, tuple[int, ...]] = {}
    """Each field's element shape: the sizes of its dimensions after those of the trial and its samples."""

    def add(
        key: str, field: FieldDescriptor, saved: FieldDescriptor | None = None, shape: tuple[int, ...] = (),
    ) -> None:
        variables[key] = field
        stored[key] = FieldDescriptor(dims=field.dims) if saved is None else saved
        shapes[key] = shape

    def simple(
        key: str, dims: tuple[str, ...], dtype: FieldDType, label: str, units: str | None = None,
        shape: tuple[int, ...] = (),
    ) -> None:
        add(key, FieldDescriptor(dims=dims, dtype=dtype, label=label, units=units), shape=shape)

    def typed(key: str, dims: tuple[str, ...], type_: ValueType, label: str, *, list_count: int | None = None) -> None:
        shape = type_.shape if list_count is None else (list_count, *type_.shape)
        simple(key, _axes(key, shape, dims), value_dtype(type_), label, canonical_unit(type_.dimensions), shape)

    for key, label in (("epoch_start", "Epoch start"), ("epoch_end", "Epoch end"), ("epoch_outcome", "Epoch outcome")):
        simple(key, (*trial, "epoch"), "int", label)

    by_variable = {variable.id: variable for variable in task.interface.variables}
    for address, name in task.interface.links:
        variable = by_variable[name]
        typed(task_field("initial", address), trial, variable.type, f"{task_names[name]} · Initial value",
              list_count=variable.list_count)

    for signal in task.interface.signals:
        key, saved = rollout_signal_field(signal.id, signal.type, leading)
        label = signal_names[signal.id]
        add(key, saved.model_copy(update={"label": label, "units": canonical_unit(signal.type.dimensions)}),
            saved.model_copy(update={"dtype": None}), signal.type.shape)
        simple(task_field("presence", signal.id), transition, "bool", f"{label} · Present")
        companions[key] = (task_field("presence", signal.id),)

    trial_coordinates = planned_trial_variable_fields(
        task, trial, task=documented_task, trials=trials, labels=task_names,
    )
    for variable in task.interface.variables:
        key = trial_variable_key(variable.id)
        label = task_names[variable.id]
        if key not in trial_coordinates:
            dims = transition if variable.level == Level.STEP else trial
            typed(key, dims, variable.type, label, list_count=variable.list_count)
        if variable.level == Level.STEP:
            simple(task_field("variable_defined", variable.id), transition, "bool", f"{label} · Defined")
            companions[key] = (task_field("variable_defined", variable.id),)

    if documented_task is not None:
        declared_signals = {signal.id for signal in task.interface.signals}
        for signal in documented_task.signals:
            if signal.id in declared_signals and (address := intervention_key(signal)) is not None:
                label = (intervention_labels or {}).get(signal.id, signal_names[signal.id])
                key = task_field("intervention_window", address)
                simple(key, _axes(key, signal.type.shape, transition), "bool", f"{label} · Intervention window",
                       shape=signal.type.shape)

    if objective is not None:
        simple("objective/total", leading, "float", "Objective total")
        simple("objective/trial_loss", trial, "float", "Trial loss")
        for key, trace in objective.recorded_terms(places.observations).items():
            label = (objective_labels or {}).get(key, "Objective term")
            unit = (objective_units or {}).get(key)
            simple(term_field("terms", key), leading, "float", f"{label} · Value", unit)
            simple(term_field("coverage", key), leading, "int", f"{label} · Covered trials")
            simple(term_field("steps", key), transition, "bool", f"{label} · Scored step")
            steps = term_field("steps", key)
            if trace.samples:
                simple(term_field("values", key), transition, "float", f"{label} · Step value", unit)
                companions[term_field("values", key)] = (steps,)
            if trace.weights:
                simple(term_field("weights", key), transition, "float", f"{label} · Weight")
                simple(term_field("weight_defined", key), transition, "bool", f"{label} · Weight defined")
                companions[term_field("weights", key)] = (steps, term_field("weight_defined", key))
            simple(term_field("trial_coverage", key), trial, "bool", f"{label} · Trial covered")
            simple(term_field("trial_values", key), trial, "float", f"{label} · Trial value", unit)
            for ordinal in range(trace.points):
                field = FieldDescriptor(dims=(*transition, "xy"), dtype="float", units="m", frame="world",
                                        label=f"{label} · Observed point {ordinal + 1}")
                add(point_field(key, ordinal, "values"), field, field.model_copy(update={"dtype": None, "label": None}),
                    (2,))
                simple(point_field(key, ordinal, "defined"), transition, "bool", f"{label} · Point {ordinal + 1} defined")
                companions[point_field(key, ordinal, "values")] = (steps, point_field(key, ordinal, "defined"))

    for state in model_states:
        descriptor = state.descriptor(trial)
        add(state.key, descriptor.model_copy(update={"dtype": state.dtype}), descriptor, state.shape)
    for output in model_outputs:
        descriptor = output.descriptor(leading)
        label = ".".join(((output_labels or {}).get(output.port, output.port), *map(str, output.path)))
        add(output.key, descriptor.model_copy(update={"label": label}), descriptor, output.type.shape)
    if objective is not None:
        state_addresses = {model_state_address(field.key).to_text() for field in model_states
                           if field.key.startswith("/v1/model/state/")}
        for operand, _, origin, _ in objective_observation_sources(objective, scope, model_outputs):
            key = semantic_key("model", "output", (), origin)
            if origin not in state_addresses and key not in variables:
                typed(key, transition, operand.type, operand.name)

    masks = {mask for group in companions.values() for mask in group}
    extents = {"condition": 1, "trial": len(trials), "transition": task.n_steps, "state_time": task.n_steps + 1,
               "epoch": len(task.epochs)}

    def size(key: str) -> int:
        """The bytes of one field for one Model, from the sizes of its dimensions; update axes count once."""
        field = variables[key]
        shape = shapes[key]
        outer = field.dims[:len(field.dims) - len(shape)]
        return prod(extents.get(dim, 1) for dim in outer) * prod(shape) * _ITEM_BYTES[field.dtype]

    trial_clock = frozenset((*EPOCH_FIELDS, *(
        key for key in map(trial_variable_key, discrete_trial_variables(task, documented_task)) if key in variables
    )))
    summary = [key for key, field in variables.items() if set(field.dims) <= _TOTAL_DIMS or key in trial_clock]
    field_sizes = MappingProxyType({"summary": sum(map(size, summary))} | {
        key: size(key) + sum(map(size, companions.get(key, ())))
        for key in variables if key not in masks and key not in summary
    })

    clock = rollout_coordinates(update_axis)
    components = {
        axis: (number, size)
        for state in model_states if state.key in variables
        for number, (axis, size) in enumerate(zip(state.axes, state.shape, strict=True), 1) if axis != "xy"
    }
    coordinates = clock | trial_coordinates | {
        axis: FieldDescriptor(dims=(axis,), dtype="int", label=f"Component {number}")
        for axis, (number, _) in components.items()
    }
    coordinates["trial"] = clock["trial"].model_copy(update={"inline_values": trials})
    axis_values: dict[str, tuple[str | int, ...]] = {axis: tuple(range(size)) for axis, (_, size) in components.items()}
    names = dict(value_labels or {})
    if any("xy" in field.dims for field in variables.values()):
        coordinates["xy"] = XY
        names["xy"] = XY_NAMES
        axis_values["xy"] = tuple(XY_NAMES)
    port = DatasetPort(schema_ids=(schema,), variables=variables, coordinates=coordinates,
                       singleton_dimensions=("condition",))
    source = documented_task.id if documented_task is not None else type(task).__name__
    return EvaluationFields(
        with_coordinate_value_labels(port, names), stored, clock, source, KeptSize(field_sizes),
        MappingProxyType(companions), tuple(pointer(("v1", "model", "state", *owner)) + "/" for owner in opaque_owners),
        viewed=frozenset(state.key for state in model_states if state.position or state.configuration),
        axis_values=MappingProxyType(axis_values), trial_clock=trial_clock,
    )
