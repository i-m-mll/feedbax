"""The fields a rollout publishes for its Task signals and trial clock."""

from collections.abc import Iterable, Mapping
from typing import Literal
from dataclasses import dataclass

from feedbax.contracts.dataset import FieldDType, FieldDescriptor, TrialFigureTime
from feedbax.contracts.expression_units import canonical_unit
from feedbax.contracts.expression_values import LENGTH, Level, ScopedValue, ValueBase, ValueType
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_refs import BestRank, ContentRef, ProductRef, UpdateSeriesMember, is_synthesized_model_product
from feedbax.contracts.model_values import SignalLeafPath
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.retained_state import sampled_quantity
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.task_document import SetInterventionKey, Signal, TaskDocument


type UpdateAxis = Literal["checkpoint", "update"]
UPDATE = "update"
UPDATE_COORDINATE = FieldDescriptor(dims=(UPDATE,), dtype="int", label="Update")
"""The coordinate of a dataset read from a series of checkpoints: one entry per saved update."""
XY_NAMES = {"x": "X", "y": "Y"}
XY = FieldDescriptor(dims=("xy",), dtype="text", label="Cartesian component", inline_values=tuple(XY_NAMES))
_SIGNAL_DTYPES: dict[ValueBase, FieldDType] = {
    ValueBase.REAL: "float", ValueBase.INTEGER: "int", ValueBase.BOOLEAN: "bool",
}


def value_dtype(type_: ValueType) -> FieldDType:
    return _SIGNAL_DTYPES[type_.base]


def task_field(facet: str, name: str) -> str:
    return pointer(("v1", "task", facet, name))


def term_field(facet: str, name: str) -> str:
    return "objective" + pointer((facet, name))


def point_field(term: str, index: int, facet: str) -> str:
    return "objective" + pointer(("point_places", term, str(index), facet))


def intervention_key(signal: Signal) -> str | None:
    if signal.intervention is None or signal.set_entry is None:
        return signal.intervention
    return SetInterventionKey(
        address=ModelAddress.from_text(signal.intervention), **signal.set_entry.model_dump(),
    ).to_text()


def rollout_update_axis(subject: ContentRef | ProductRef | BestRank) -> UpdateAxis | None:
    if isinstance(subject, ContentRef) or is_synthesized_model_product(subject):
        return None
    return "update" if isinstance(subject, ProductRef) and isinstance(subject.select, UpdateSeriesMember) else "checkpoint"


def rollout_leading(update_axis: UpdateAxis | None) -> tuple[str, ...]:
    return ("condition",) if update_axis is None else (update_axis, "condition")


def rollout_signal_field(
    signal_id: str, type_: ValueType, leading: tuple[str, ...],
) -> tuple[str, FieldDescriptor]:
    key = semantic_key("task", "output", (), signal_id)
    axes = (*leading, "trial", "transition")
    if type_.shape == (2,) and type_.dimensions == LENGTH:
        return key, FieldDescriptor(dims=(*axes, "xy"), dtype=_SIGNAL_DTYPES[type_.base], units="m", frame="world")
    components = tuple(f"{key}:axis{index}" for index in range(len(type_.shape)))
    return key, FieldDescriptor(dims=(*axes, *components), dtype=_SIGNAL_DTYPES[type_.base])


@dataclass(frozen=True)
class RolloutModelOutput:
    """The resolved root output leaf that Evaluate may sample and publish."""

    address: str
    port: str
    path: SignalLeafPath
    type: ValueType
    units: str | None
    reset_readable: bool
    projected: bool

    @property
    def key(self) -> str:
        return semantic_key("model", "output", (), self.address)

    def descriptor(self, leading: tuple[str, ...], *, label: str | None = None) -> FieldDescriptor:
        spatial = self.type.space is not None
        axes = ("xy",) if spatial and self.type.shape == (2,) else tuple(
            f"{self.key}:axis{index}" for index in range(len(self.type.shape))
        )
        return FieldDescriptor(
            dims=(*leading, "trial", "state_time" if self.reset_readable else "transition", *axes),
            dtype=_SIGNAL_DTYPES[self.type.base], units=self.units, label=label,
            quantity=sampled_quantity(self.units, self.type.space), space=self.type.space,
            frame="world" if spatial else None,
        )


def rollout_coordinates(update_axis: UpdateAxis | None) -> dict[str, FieldDescriptor]:
    time = TrialFigureTime()
    coordinates = {} if update_axis is None else {
        update_axis: UPDATE_COORDINATE if update_axis == UPDATE
        else FieldDescriptor(dims=(update_axis,), dtype="int", label=update_axis.capitalize()),
    }
    return {
        **coordinates,
        "condition": FieldDescriptor(dims=("condition",), dtype="text", label="Condition"),
        "trial": FieldDescriptor(dims=("trial",), dtype="text", label="Trial"),
        "state_time": FieldDescriptor(dims=("state_time",), dtype="float", units="s", label="Time", trial_time=time),
        "transition_start": FieldDescriptor(
            dims=("transition",), dtype="float", units="s", label="Transition start", trial_time=time,
        ),
        "transition_end": FieldDescriptor(
            dims=("transition",), dtype="float", units="s", label="Transition end", trial_time=time,
        ),
    }


def trial_variable_fields(
    variables: Iterable[ScopedValue], dims: tuple[str, ...], *,
    task: TaskDocument | None = None, labels: Mapping[str, str] | None = None,
) -> dict[str, FieldDescriptor]:
    """Describe scalar variables that a Task chooses separately for each trial."""
    listed = task.validation_set_axes if task is not None else ()
    assigned = task.validation_trials[0].variables if task is not None else {}
    return {
        variable.id: FieldDescriptor(
            dims=dims,
            dtype="text" if variable.id in listed else _SIGNAL_DTYPES[variable.type.base],
            units=None if variable.id in listed else canonical_unit(variable.type.dimensions),
            label=labels.get(variable.id, variable.name) if labels is not None else None,
        )
        for variable in variables
        if variable.level < Level.STEP and not variable.type.shape and variable.list_count is None
        and (variable.level == Level.TRIAL or variable.id in assigned or variable.id in listed)
    }


def trial_variable_key(variable_id: str) -> str:
    return task_field("variable", variable_id)


def listed_set_entry_key(axis: str) -> str:
    return pointer(("v1", "task", "variable", axis, "entry"))


def listed_set_family_key(axis: str, variable: str) -> str:
    return pointer(("v1", "task", "variable", axis, "family", variable))


def is_listed_set_family_key(key: str) -> bool:
    from feedbax.contracts.studio_place import path_parts

    parts = path_parts(key)
    return len(parts) == 6 and parts[:3] == ("v1", "task", "variable") and parts[4] == "family"
