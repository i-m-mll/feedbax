"""The fields a rollout publishes for its Task signals and trial clock."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal
from dataclasses import dataclass

from feedbax.contracts.dataset import FieldDType, FieldDescriptor, TrialFigureTime
from feedbax.contracts.expression_units import canonical_unit
from feedbax.contracts.expression_values import LENGTH, Level, ScopedValue, ValueBase, ValueType
from feedbax.contracts.operation import DatasetPort, common_coordinate_value_labels, with_coordinate_value_labels
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_refs import BestRank, ContentRef, ProductRef, UpdateSeriesMember, is_synthesized_model_product
from feedbax.contracts.model_values import SignalLeafPath
from feedbax.contracts.retained_state import RetainedStateField, sampled_quantity
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.task_document import Signal, TaskDocument


type UpdateAxis = Literal["checkpoint", "update"]
XY_NAMES = {"x": "X", "y": "Y"}
XY = FieldDescriptor(dims=("xy",), dtype="text", label="Cartesian component", inline_values=tuple(XY_NAMES))
_SIGNAL_DTYPES: dict[ValueBase, FieldDType] = {
    ValueBase.REAL: "float", ValueBase.INTEGER: "int", ValueBase.BOOLEAN: "bool",
}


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
        update_axis: FieldDescriptor(dims=(update_axis,), dtype="int", label=update_axis.capitalize()),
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
    return pointer(("v1", "task", "variable", variable_id))


def listed_set_entry_key(axis: str) -> str:
    return pointer(("v1", "task", "variable", axis, "entry"))


def listed_set_family_key(axis: str, variable: str) -> str:
    return pointer(("v1", "task", "variable", axis, "family", variable))


def is_listed_set_family_key(key: str) -> bool:
    from feedbax.contracts.studio_place import path_parts

    parts = path_parts(key)
    return len(parts) == 6 and parts[:3] == ("v1", "task", "variable") and parts[4] == "family"


def rollout_dataset_port(
    signals: Iterable[ScopedValue | Signal], schema: str, update_axis: UpdateAxis | None,
    *, model_states: Sequence[RetainedStateField] = (), replicate: FieldDescriptor | None = None,
    signal_labels: Mapping[str, str] | None = None,
    model_outputs: Sequence[RolloutModelOutput] = (),
    output_labels: Mapping[str, str] | None = None,
    trial_variables: Mapping[str, FieldDescriptor] | None = None,
    trial_ids: tuple[str, ...] | None = None,
    value_labels: Mapping[str, Mapping[str, str]] | None = None,
) -> DatasetPort:
    leading = rollout_leading(update_axis)
    fields = {}
    for signal in signals:
        key, descriptor = rollout_signal_field(signal.id, signal.type, leading)
        label = signal_labels.get(signal.id, signal.name) if signal_labels is not None else signal.name
        fields[key] = descriptor.model_copy(update={"label": label})
    fields.update({
        state.key: state.descriptor((*leading, "trial")).model_copy(update={"dtype": state.dtype})
        for state in model_states
    })
    if model_outputs:
        assert output_labels is not None
        fields.update({
            output.key: output.descriptor(
                leading, label=".".join((output_labels.get(output.port, output.port), *map(str, output.path))),
            )
            for output in model_outputs
        })
    coordinates = rollout_coordinates(update_axis) | {
        axis: FieldDescriptor(dims=(axis,), dtype="int") for state in model_states for axis in state.axes if axis != "xy"
    }
    if any("xy" in field.dims for field in fields.values()):
        coordinates["xy"] = XY
        value_labels = (value_labels or {}) | {"xy": XY_NAMES}
    if trial_ids is not None:
        coordinates["trial"] = coordinates["trial"].model_copy(update={"inline_values": trial_ids})
    if trial_variables:
        coordinates.update(trial_variables)
    port = DatasetPort(
        schema_ids=(schema,), variables=fields, coordinates=coordinates, singleton_dimensions=("condition",),
    )
    if value_labels:
        port = with_coordinate_value_labels(port, value_labels)
    return port.with_replicate_axis(replicate, after=update_axis) if replicate is not None else port


def common_rollout_port(ports: Sequence[DatasetPort]) -> DatasetPort:
    """Fields a Figure can read regardless of which rollout supplies it."""
    first = ports[0]
    if len(ports) == 1:
        return first

    def common(fields: Sequence[Mapping[str, FieldDescriptor]]) -> dict[str, FieldDescriptor]:
        shared = {}
        for key, descriptor in fields[0].items():
            label, values = descriptor.label, descriptor.inline_values
            for other in fields[1:]:
                candidate = other.get(key)
                if candidate is None or candidate.model_copy(update={
                    "label": descriptor.label, "inline_values": descriptor.inline_values,
                }) != descriptor:
                    break
                if label != candidate.label:
                    label = None
                if values != candidate.inline_values:
                    values = None
            else:
                shared[key] = descriptor.model_copy(update={"label": label, "inline_values": values})
        return shared

    port = DatasetPort(
        schema_ids=tuple(dict.fromkeys(schema for port in ports for schema in port.schema_ids)),
        variables=common([port.variables for port in ports]),
        coordinates=common([port.coordinates for port in ports]),
        singleton_dimensions=tuple(
            dim for dim in first.singleton_dimensions if all(dim in port.singleton_dimensions for port in ports[1:])
        ),
    )
    return with_coordinate_value_labels(port, common_coordinate_value_labels(port.value_labels for port in ports))
