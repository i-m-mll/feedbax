"""Compare two datasets variable by variable, after aligning their dimensions by name and their members by coordinate."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import numpy as np

from feedbax.contracts.comparison import (
    Comparison, DimensionMatch, DroppedDimension, FieldComparison,
)
from feedbax.dataset import Dataset

type Scalar = str | int | bool


@dataclass
class _Side:
    """One output with every dimension and field name passed through the map."""

    dataset: Dataset
    names: dict[str, str]
    """Each field's name after the map, by its name in the dataset."""
    dims: dict[str, int]
    """Each dimension's size, by its name after the map."""
    problems: list[str] = field(default_factory=list)

    @classmethod
    def of(cls, dataset: Dataset, rename: Mapping[str, str], which: str) -> _Side:
        descriptor = dataset.descriptor
        side = cls(dataset, {}, {})
        for source, size in descriptor.dimensions.items():
            side._put(side.dims, rename.get(source, source), size, which, "dimension")
        for source in (*descriptor.variables, *descriptor.coords):
            side._put(side.names, source, rename.get(source, source), which, "field")
        return side

    def _put(self, into: dict, key: str, value: object, which: str, kind: str) -> None:
        shared = value if kind == "field" else key
        if shared in (into.values() if kind == "field" else into):
            self.problems.append(f"{kind} {shared!r} is named twice in the {which} output after the map")
        into[key] = value

    def shared(self) -> dict[str, str]:
        """Each field's source name, by its name after the map."""
        return {shared: source for source, shared in self.names.items()}

    def dims_of(self, source: str, rename: Mapping[str, str]) -> tuple[str, ...]:
        return tuple(rename.get(dim, dim) for dim in self.dataset.descriptor.field(source).dims)

    def label(self, source: str) -> str | None:
        return self.dataset.descriptor.field(source).label


def _scalars(array: np.ndarray) -> list[Scalar] | None:
    """The values of a one-dimensional array that can identify a member: text, integers and booleans."""
    values = array.tolist()
    return values if all(isinstance(value, str | int | bool) for value in values) else None


@dataclass
class _Alignment:
    """The members of each shared dimension that are compared, by index into each output."""

    first: dict[str, np.ndarray] = field(default_factory=dict)
    second: dict[str, np.ndarray] = field(default_factory=dict)
    positions: dict[str, list[int]] = field(default_factory=dict)
    """The position in the first output of each compared member of a dimension, in the order compared."""
    names: dict[str, list[str]] = field(default_factory=dict)
    """The identifying values of each compared member of a dimension matched by coordinates."""
    blocked: dict[str, str] = field(default_factory=dict)
    """The dimensions whose members cannot be compared, with why."""


def _identifying(side: _Side, shared: str, rename: Mapping[str, str]) -> dict[str, list[Scalar]]:
    """The coordinates, by name after the map, that run along only dimension ``shared`` and hold text, integers or
    booleans."""
    found = {}
    for source in side.dataset.descriptor.coords:
        if side.dims_of(source, rename) == (shared,) and (values := _scalars(np.asarray(side.dataset.data(source)))) is not None:
            found[side.names[source]] = values
    return found


def _align(
    first: _Side, second: _Side, shared: list[str], rename: tuple[Mapping[str, str], Mapping[str, str]],
) -> tuple[_Alignment, list[DimensionMatch], list[str]]:
    alignment, matches, problems = _Alignment(), [], []
    for dim in shared:
        left, right = _identifying(first, dim, rename[0]), _identifying(second, dim, rename[1])
        names = sorted(left.keys() & right.keys())
        keys = [tuple(left[name][index] for name in names) for index in range(first.dims[dim])] if names else []
        other = [tuple(right[name][index] for name in names) for index in range(second.dims[dim])] if names else []
        if names and len(set(keys)) == len(keys) and len(set(other)) == len(other):
            where = {key: index for index, key in enumerate(other)}
            pairs = [(index, where[key]) for index, key in enumerate(keys) if key in where]
            alignment.first[dim] = np.array([pair[0] for pair in pairs], dtype=int)
            alignment.second[dim] = np.array([pair[1] for pair in pairs], dtype=int)
            alignment.positions[dim] = [pair[0] for pair in pairs]
            alignment.names[dim] = ["/".join(map(str, keys[pair[0]])) for pair in pairs]
            for which, own, theirs in (("first", keys, set(other)), ("second", other, set(keys))):
                if missing := [key for key in own if key not in theirs]:
                    problems.append(
                        f"dimension {dim!r} has {len(missing)} members only in the {which} output, "
                        f"such as {'/'.join(map(str, missing[0]))!r}"
                    )
            matches.append(DimensionMatch(name=dim, by="coordinates", coordinates=names, members=len(pairs)))
            continue
        matches.append(DimensionMatch(name=dim, by="position", coordinates=[], members=min(first.dims[dim], second.dims[dim])))
        if first.dims[dim] != second.dims[dim]:
            alignment.blocked[dim] = (
                f"dimension {dim!r} has {first.dims[dim]} and {second.dims[dim]} members and no coordinates "
                "that identify them once"
            )
            problems.append(alignment.blocked[dim])
            continue
        alignment.first[dim] = alignment.second[dim] = np.arange(first.dims[dim])
        alignment.positions[dim] = list(range(first.dims[dim]))
    return alignment, matches, problems


def _numeric(array: np.ndarray) -> bool:
    return array.dtype.kind in "fc"


def _compared(name: str, label: str, first: np.ndarray, second: np.ndarray, alignment: _Alignment, dims: tuple[str, ...],
              tolerance: float) -> FieldComparison:
    numeric = _numeric(first) or _numeric(second)
    if (first.dtype.kind in "bfciu") != (second.dtype.kind in "bfciu"):
        return FieldComparison(name=name, label=label, passed=False, problems=["one output holds numbers and the other text"])
    if numeric:
        complex_ = "c" in (first.dtype.kind, second.dtype.kind)
        first, second = (array.astype(np.complex128 if complex_ else np.float64) for array in (first, second))
        unfinite = ~np.isfinite(first), ~np.isfinite(second)
        both = unfinite[0] & unfinite[1]
        differing = (unfinite[0] != unfinite[1]) | (both & (np.isnan(first) != np.isnan(second))) | (
            both & ~np.isnan(first) & (first != second)
        )
        finite = ~unfinite[0] & ~unfinite[1]
        with np.errstate(invalid="ignore"):
            distance = np.where(finite, np.abs(first - second), -1.0)
        problems = [f"{int(differing.sum())} cells are NaN or infinite in one output and not in the same way in the other"] if differing.any() else []
        if not finite.any():
            return FieldComparison(
                name=name, label=label, kind="numeric", cells=first.size, max_absolute=0.0, scale=0.0, relative=0.0,
                problems=problems, passed=not problems,
            )
        at = np.unravel_index(int(np.argmax(distance)), distance.shape)
        largest = float(distance[at])
        scale = float(max(np.abs(first[finite]).max(), np.abs(second[finite]).max()))
        relative = 0.0 if largest == 0 else largest / scale
        return FieldComparison(
            name=name, label=label, kind="numeric", cells=first.size, max_absolute=largest, scale=scale,
            relative=relative, **_cell(at, dims, alignment), problems=problems,
            passed=not problems and relative <= tolerance,
        )
    equal = np.asarray(first == second, dtype=bool)
    problems = [f"{int((~equal).sum())} cells differ"] if not equal.all() else []
    at = np.unravel_index(int(np.argmin(equal)), equal.shape) if problems else None
    return FieldComparison(
        name=name, label=label, kind="exact", cells=first.size, problems=problems,
        **(_cell(at, dims, alignment) if at is not None else {}), passed=not problems,
    )


def _cell(at: tuple[int, ...], dims: tuple[str, ...], alignment: _Alignment) -> dict[str, object]:
    """The ``cell`` and ``members`` of a `FieldComparison` for the cell at ``at`` of the aligned arrays."""
    return {
        "cell": {dim: alignment.positions[dim][int(index)] for dim, index in zip(dims, at, strict=True)},
        "members": {
            dim: alignment.names[dim][int(index)] for dim, index in zip(dims, at, strict=True) if dim in alignment.names
        },
    }


def compare(
    first: Dataset, second: Dataset, *, rename: Mapping[str, str] = {}, ignore: Collection[str] = (),
    tolerance: float,
) -> Comparison:
    """``first`` and ``second`` compared. ``rename`` gives each name in ``first`` (dimension, variable or coordinate)
    the name it has in ``second``; ``ignore`` names fields to leave out, by either output's name or the shared one.

    Dimensions are matched by name, and the members of a dimension by the text, integer and boolean coordinates both
    outputs have along it, or by position where those do not identify each member once. A dimension of size one that
    only one output has is dropped; any other dimension only one has fails. A field only one output has fails. A field
    compares numerically (relative to the largest absolute value on either side, over cells finite on both) when
    either side is floating point, and exactly otherwise."""
    problems: list[str] = []
    descriptor = first.descriptor
    for name in rename:
        if name not in descriptor.dimensions and name not in descriptor.variables and name not in descriptor.coords:
            problems.append(f"the map names {name!r}, which the first output does not have")
    sides = (_Side.of(first, rename, "first"), _Side.of(second, {}, "second"))
    problems += sides[0].problems + sides[1].problems
    shared_dims = [dim for dim in sides[0].dims if dim in sides[1].dims]
    dropped: list[DroppedDimension] = []
    gone: tuple[set[str], set[str]] = (set(), set())
    for index, which in enumerate(("first", "second")):
        own, other = sides[index], sides[1 - index]
        for dim, size in own.dims.items():
            if dim in other.dims:
                continue
            if size == 1:
                dropped.append(DroppedDimension(name=dim, side=which))
                gone[index].add(dim)
            else:
                problems.append(f"dimension {dim!r} of {size} members is only in the {which} output")
    alignment, matches, mismatched = _align(*sides, shared_dims, (rename, {}))
    problems += mismatched

    found = (sides[0].shared(), sides[1].shared())
    skipped = set(ignore)
    results: list[FieldComparison] = []
    for name in dict.fromkeys((*found[0], *found[1])):
        sources = [side.get(name) for side in found]
        labels = [side.label(source) for side, source in zip(sides, sources, strict=True) if source is not None]
        label = next((text for text in reversed(labels) if text), name)
        if skipped & {name, *(source for source in sources if source is not None)}:
            continue
        if None in sources:
            where = "first" if sources[1] is None else "second"
            results.append(FieldComparison(
                name=name, label=label, passed=False, problems=[f"only the {where} output has it; ignore it, or map it"],
            ))
            continue
        arrays, dims = [], []
        for index, (side, source) in enumerate(zip(sides, sources, strict=True)):
            array = np.asarray(side.dataset.data(source))
            names = side.dims_of(source, rename if index == 0 else {})
            for axis, dim in reversed(list(enumerate(names))):
                if dim in gone[index]:
                    array = np.squeeze(array, axis=axis)
            arrays.append(array)
            dims.append(tuple(dim for dim in names if dim not in gone[index]))
        if set(dims[0]) != set(dims[1]):
            results.append(FieldComparison(
                name=name, label=label, passed=False,
                problems=[f"it runs along {list(dims[0])} in the first output and {list(dims[1])} in the second"],
            ))
            continue
        if blocked := [alignment.blocked[dim] for dim in dims[0] if dim in alignment.blocked]:
            results.append(FieldComparison(name=name, label=label, passed=False, problems=blocked))
            continue
        arrays[1] = np.transpose(arrays[1], [dims[1].index(dim) for dim in dims[0]])
        for axis, dim in enumerate(dims[0]):
            arrays[0] = np.take(arrays[0], alignment.first[dim], axis=axis)
            arrays[1] = np.take(arrays[1], alignment.second[dim], axis=axis)
        results.append(_compared(name, label, arrays[0], arrays[1], alignment, dims[0], tolerance))
    return Comparison(
        tolerance=tolerance, passed=not problems and all(item.passed for item in results), dimensions=matches,
        dropped=dropped, fields=results, problems=problems,
    )
