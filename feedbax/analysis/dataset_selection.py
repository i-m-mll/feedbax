"""Read fields and apply the shared Figure and Table coordinate selections."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from feedbax.contracts.dataset import REPLICATE_DIM, DatasetDescriptor
from feedbax.contracts.figure_document import IndexSelection, Selection, coordinate_dimension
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
    """The printed name of each value ID of a coordinate whose values name things of the project."""
    values: dict[str, np.ndarray] = field(default_factory=dict)

    def read(self, name: str) -> np.ndarray:
        if name not in self.values:
            self.values[name] = np.asarray(self.dataset.data(name))
        return self.values[name]

    def coordinate(self, name: str, member: Mapping[str, int]) -> tuple[str, list[Label]]:
        field = self.descriptor.coords[name]
        data = self.read(name)
        inner = tuple(dim for dim in field.dims if dim not in member)
        if len(field.dims) > 1 and inner != field.dims and inner:
            data = data[tuple(member.get(dim, slice(None)) for dim in field.dims)]
            field = field.model_copy(update={"dims": inner})
        dimension = coordinate_dimension(field, self.descriptor.dimensions)
        if dimension is None:
            raise ValueError(f"Coordinate {name!r} labels more than one dimension.")
        labels = data.reshape(-1).tolist()
        if any(
            value is not None and not isinstance(value, (str, int, float, bool)) for value in labels
        ):
            raise ValueError(f"Coordinate {name!r} requires scalar labels.")
        return dimension, labels

    def printed(self, name: str, value: Label) -> Label:
        names = self.names.get(name)
        return names.get(value, value) if names is not None and isinstance(value, str) else value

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
        dimension, labels = source.coordinate(name, member)
        candidates = result.get(dimension, range(len(labels)))
        if isinstance(selection, IndexSelection):
            matched = tuple(index for index in candidates if index == selection.index)
        else:
            matched = tuple(
                index
                for index in candidates
                if source.printed(name, labels[index]) == selection
                and isinstance(labels[index], bool) == isinstance(selection, bool)
            )
        if not matched:
            raise ValueError(f"Selection {name!r}={selection!r} matches no coordinate values.")
        result[dimension] = matched
    return result


def replicate_names(dataset: Dataset) -> dict[str, Mapping[str, str]]:
    """Each replicate ID printed as the replicate's place among the dataset's, counted from 1."""
    ids = replicate_ids(dataset)
    return {} if ids is None else {REPLICATE_DIM: {id: str(place) for place, id in enumerate(ids, start=1)}}
