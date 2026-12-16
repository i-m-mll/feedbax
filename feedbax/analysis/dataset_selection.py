"""Read fields and apply the shared Figure and Table coordinate selections."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from feedbax.contracts.dataset import REPLICATE_DIM, DatasetDescriptor
from feedbax.contracts.figure_document import IndexSelection, Selection, coordinate_dimension, matches_coordinate_value
from feedbax.contracts.member_stack import MEMBER
from feedbax.dataset import Dataset
from feedbax.dataset_replicates import replicate_ids


type Label = str | int | float | bool | None
type Positions = dict[str, tuple[int, ...]]


@dataclass
class DatasetViewSource:
    dataset: Dataset
    descriptor: DatasetDescriptor
    names: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    """The printed name of each value of a coordinate whose values name things of the project, as its request states
    them. Under a step label, the name of every number a field of that step holds, by the number as text."""
    values: dict[str, np.ndarray] = field(default_factory=dict)

    def read(self, name: str) -> np.ndarray:
        if name not in self.values:
            self.values[name] = np.asarray(self.dataset.data(name))
        return self.values[name]

    def coordinate(self, name: str, member: Mapping[str, int]) -> tuple[str, list[Label]]:
        field = self.descriptor.coords[name]
        data = self.read(name)
        dimension = coordinate_dimension(field, self.descriptor.dimensions, fixed=member)
        if dimension is None:
            raise ValueError(f"Coordinate {name!r} labels more than one dimension.")
        data = data[tuple(slice(None) if dim == dimension else member.get(dim, 0) for dim in field.dims)]
        labels = data.reshape(-1).tolist()
        if any(
            value is not None and not isinstance(value, (str, int, float, bool)) for value in labels
        ):
            raise ValueError(f"Coordinate {name!r} requires scalar labels.")
        return dimension, labels

    def printed(self, name: str, value: Label) -> Label:
        if (step := self.descriptor.field(name).step) is not None and value is not None:
            return self.names[step][str(value)]
        return self.names.get(name, {}).get(value, value) if isinstance(value, str) else value

    def group_names(self, group: Mapping[str, Label]) -> dict[str, Label]:
        labels = {name: self.printed(name, value) for name, value in group.items()}
        member = group.get(MEMBER)
        if "condition" in labels and isinstance(member, str):
            # Different saved Evaluate rows can share one semantic condition ID.
            if name := self.names.get(MEMBER, {}).get(member):
                labels["condition"] = name
        return labels


def select_positions(
    source: DatasetViewSource,
    selections: Mapping[str, Selection],
    positions: Positions,
    member: Mapping[str, int],
) -> Positions:
    result = positions.copy()
    for name, selection in selections.items():
        dimension, labels = source.coordinate(name, fixed_positions(member, result))
        candidates = result.get(dimension, range(len(labels)))
        if isinstance(selection, IndexSelection):
            matched = tuple(index for index in candidates if index == selection.index)
        else:
            matched = tuple(
                index
                for index in candidates
                if matches_coordinate_value(labels[index], selection)
            )
        if not matched:
            raise ValueError(f"Selection {name!r}={selection!r} matches no coordinate values.")
        result[dimension] = matched
    return result


def fixed_positions(member: Mapping[str, int], positions: Positions) -> dict[str, int]:
    """Indices already fixed by a stack member, group or selection."""
    return dict(member) | {dim: indices[0] for dim, indices in positions.items() if len(indices) == 1}


def replicate_names(dataset: Dataset) -> dict[str, Mapping[str, str]]:
    """Each replicate ID printed as the replicate's place among the dataset's, counted from 1."""
    ids = replicate_ids(dataset)
    return {} if ids is None else {REPLICATE_DIM: {id: str(place) for place, id in enumerate(ids, start=1)}}
