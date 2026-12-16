"""The lists of coordinate values one reply states, each distinct list once."""

from collections.abc import Callable, Hashable, Mapping, Sequence
import json
from types import MappingProxyType

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.studio_analyze import StudioChoice, StudioDatasetPort, StudioPortField, StudioValueList

UNNAMED: Mapping[str, str] = MappingProxyType({})
"""The labels of a coordinate Plan names no value of."""


class ValueLists:
    """The lists of choices a reply's figure selections and settings name by index. What is read from the same
    objects is read once; what is equal but not shared is stated once all the same."""

    def __init__(self) -> None:
        self.lists: list[StudioValueList] = []
        self._at: dict[tuple[str, tuple[str, ...]], int] = {}
        """The index of each list by the text of its values and its labels."""
        self._read: dict[Hashable, tuple[object, int | None]] = {}

    def choices(self, choices: Sequence[StudioChoice]) -> int:
        """The index of the list of ``choices``."""
        values = [choice.value for choice in choices]
        labels = [choice.label for choice in choices]
        key = json.dumps(values), tuple(labels)
        if key not in self._at:
            self._at[key] = len(self.lists)
            self.lists.append(StudioValueList(values=values, labels=labels))
        return self._at[key]

    def once(
        self, read: Callable[[FieldDescriptor, Mapping[str, str]], Sequence[StudioChoice]], field: FieldDescriptor,
        names: Mapping[str, str],
    ) -> int | None:
        """The index of the choices ``read`` finds in a coordinate's values and their ``names``, or none when it finds
        none. ``read`` is called once for the same values, names, type and units."""
        key = read, id(field.inline_values), id(names), field.dtype, field.units
        if key not in self._read:
            found = read(field, names)
            # Holding what the ids are of keeps any other object from taking them.
            self._read[key] = (field.inline_values, names), self.choices(found) if found else None
        return self._read[key][1]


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


def named_members(field: FieldDescriptor, names: Mapping[str, str]) -> list[StudioChoice]:
    """The members Plan names, in the order of the coordinate's values, or of the names when it lists no values."""
    if field.inline_values is None:
        return [StudioChoice(value=int(key) if field.dtype == "int" else key, label=label) for key, label in names.items()]
    members: dict[str, StudioChoice] = {}
    for value in field.inline_values:
        if (text := str(value)) in names and text not in members:
            members[text] = StudioChoice(value=value, label=names[text])
    return list(members.values())
