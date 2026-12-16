"""The choices a planned coordinate offers, each labelled only when it is stated."""

from collections.abc import Hashable, Iterable, Mapping
from types import MappingProxyType

from feedbax.contracts.analysis_document import DatasetSource, StepInput
from feedbax.contracts.dataset import CoordinateScalar, FieldDescriptor
from feedbax.contracts.figure_document import figure_member_label
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.studio_analyze import (
    STATED_CHOICES, StudioChoice, StudioCoordinateAddress, StudioDatasetPort, StudioListedValues, StudioPortField,
)
from feedbax.planner.project_plan import PlannedAnalyzeRun

_UNNAMED: Mapping[str, str] = MappingProxyType({})


def bound_port(row: PlannedAnalyzeRun, source: DatasetSource) -> DatasetPort | None:
    """The planned port of the step input or operation output ``source``."""
    if isinstance(source, StepInput):
        return row.dataset_inputs.get(source.input)
    return row.dataset_outputs.get(source.element, {}).get(source.product)


def _matched(value: object) -> Hashable:
    """Values are one choice where `matches_coordinate_value` says they match."""
    return isinstance(value, bool), value


class CoordinateChoices:
    """The distinct values of a coordinate that Plan can name, in the coordinate's order, or in the order of its names
    when Plan lists no values. A text value with no name is an id, and is not offered."""

    def __init__(self, field: FieldDescriptor, names: Mapping[str, str]) -> None:
        self._field, self._names = field, names
        values: Iterable[CoordinateScalar]
        if field.inline_values is not None:
            values = field.inline_values
        elif field.dtype == "bool":
            values = False, True
        else:
            values = (int(name) for name in names) if field.dtype == "int" else names
        self._at: dict[Hashable, CoordinateScalar] = {}
        for value in values:
            if value in names if isinstance(value, str) else isinstance(value, (bool, int, float)):
                self._at.setdefault(_matched(value), value)
        self._values = tuple(self._at.values())

    def __len__(self) -> int:
        return len(self._values)

    def between(self, first: int, stop: int) -> list[StudioChoice]:
        return [self._choice(value) for value in self._values[first:stop]]

    def among(self, stored: Iterable[object]) -> list[StudioChoice]:
        """The choices of those of the ``stored`` values that the coordinate offers."""
        held = dict.fromkeys(_matched(value) for value in stored if isinstance(value, (str, bool, int, float)))
        return [self._choice(self._at[key]) for key in held if key in self._at]

    def _choice(self, value: CoordinateScalar) -> StudioChoice:
        label = figure_member_label(self._field, value, self._names)
        assert label is not None
        return StudioChoice(value=value, label=label)


class ValueLists:
    """The coordinates whose values a reply offers. Ports that share a coordinate's values and names share one reading
    of them."""

    def __init__(self) -> None:
        self._read: dict[Hashable, tuple[object, CoordinateChoices]] = {}

    def choices(self, port: DatasetPort, name: str) -> CoordinateChoices:
        field, names = port.coordinates[name], port.value_labels.get(name, _UNNAMED)
        key = id(field.inline_values), id(names), field.dtype, field.units
        if key not in self._read:
            # Holding what the ids are of keeps any other object from taking them.
            self._read[key] = (field.inline_values, names), CoordinateChoices(field, names)
        return self._read[key][1]

    def listed(self, port: DatasetPort, source: DatasetSource, name: str, stored: Iterable[object]) -> StudioListedValues:
        """The choices of the coordinate ``name`` of ``port``, which is ``source``'s: all of a short list, and of a
        longer one those of the ``stored`` values."""
        address = StudioCoordinateAddress(source=source, coordinate=name)
        if name not in port.coordinates:
            return StudioListedValues(kind="listed", address=address, count=0, stated=[])
        choices = self.choices(port, name)
        count = len(choices)
        return StudioListedValues(
            kind="listed", address=address, count=count,
            stated=choices.between(0, count) if count <= STATED_CHOICES else choices.among(stored),
        )


def port_field(field: FieldDescriptor) -> StudioPortField:
    return StudioPortField(
        dims=field.dims, dtype=field.dtype, label=field.label, trial_time=field.trial_time, stack_kind=field.stack_kind,
    )


def dataset_port(port: DatasetPort) -> StudioDatasetPort:
    return StudioDatasetPort(
        variables={name: port_field(field) for name, field in port.variables.items()},
        selected_variables={name: port_field(field) for name, field in port.selected_variables.items()},
        coordinates={name: port_field(field) for name, field in port.coordinates.items()},
    )
