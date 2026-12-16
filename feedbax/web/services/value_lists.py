"""The lists of coordinate values one reply states, each distinct list once."""

from collections.abc import Callable, Hashable, Mapping, Sequence
import json
from types import MappingProxyType

from pydantic import JsonValue

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.studio_analyze import StudioChoice, StudioDatasetPort, StudioPortField, StudioValueList

UNNAMED: Mapping[str, str] = MappingProxyType({})
"""The labels of a coordinate Plan names no value of."""


class ValueLists:
    """The lists a reply's ports and choices name by index. Ports share a compiled field's values and labels, so what
    is read from the same objects is read once; what is equal but not shared is stated once all the same."""

    def __init__(self) -> None:
        self.lists: list[StudioValueList] = []
        self._at: dict[str, dict[tuple[str, ...] | None, int]] = {}
        """The index of each list by the text of its values, then by its labels, or none while nothing labels it."""
        self._read: dict[Hashable, tuple[object, int | None]] = {}

    def index(self, values: Sequence[JsonValue], labels: Sequence[str] | None = None) -> int:
        """The index of the list of ``values`` with ``labels``, or with any when none are given."""
        known = self._at.setdefault(json.dumps(values), {})
        stated = None if labels is None else tuple(labels)
        if stated in known:
            return known[stated]
        if stated is None and known:
            return next(iter(known.values()))
        if None in known:
            at = known[stated] = known.pop(None)
            self.lists[at] = StudioValueList(values=list(values), labels=list(stated or ()))
            return at
        at = known[stated] = len(self.lists)
        self.lists.append(StudioValueList(values=list(values), labels=None if stated is None else list(stated)))
        return at

    def choices(self, choices: Sequence[StudioChoice]) -> int:
        return self.index([choice.value for choice in choices], [choice.label for choice in choices])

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

    def field(self, field: FieldDescriptor) -> StudioPortField:
        values = field.inline_values
        if values is None:
            at = None
        elif (held := self._read.get(id(values))) is not None:
            at = held[1]
        else:
            at = self.index(values)
            self._read[id(values)] = values, at
        return StudioPortField(
            dims=field.dims, dtype=field.dtype, label=field.label, trial_time=field.trial_time,
            stack_kind=field.stack_kind, values=at,
        )

    def port(self, port: DatasetPort) -> StudioDatasetPort:
        return StudioDatasetPort(
            variables={name: self.field(field) for name, field in port.variables.items()},
            selected_variables={name: self.field(field) for name, field in port.selected_variables.items()},
            coordinates={name: self.field(field) for name, field in port.coordinates.items()},
            value_labels={
                name: at for name, names in port.value_labels.items()
                if names and (field := port.coordinates.get(name)) is not None
                and (at := self.once(named_members, field, names)) is not None
            },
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
