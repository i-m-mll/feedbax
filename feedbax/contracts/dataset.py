"""Semantic metadata for labelled datasets carried in array containers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Collection, Mapping, Sequence
from math import prod
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.expression_values import SignalSpace
from feedbax.contracts.base import SharedModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes, validate_canonical_json_v2
from feedbax.contracts.identity import freeze_json
from feedbax.contracts.refusal import Key, Name as RefusalName, Refusal, absent
from feedbax.contracts.request_refs import ContentRef, ReferenceValue, Sha256
from feedbax.contracts.step_numbers import STEP_LABELS, StepLabel


DATASET_MEDIA_TYPE = "application/vnd.safetensors"
REPLICATE_DIM = "replicate"

type CoordinateScalar = StrictStr | StrictInt | StrictFloat | StrictBool | None
"""A scalar member of a dataset coordinate."""


def _valid_name(value: str) -> str:
    if not value or value.strip() != value or not value.isprintable():
        raise ValueError("dataset names must be nonempty printable strings without edge whitespace")
    return value


type Name = Annotated[StrictStr, AfterValidator(_valid_name)]
type DimensionSize = Annotated[int, Field(ge=0, strict=True)]
type FieldDType = Literal["bool", "int", "float", "complex", "text"]
type StackCoordinateKind = Literal["member", "axis", "axis_value", "step_identity"]


_STEP_VALUES = "a step field holds integers without units"


class TrialFigureTime(SharedModel):
    """A recorded trial clock, measured from the named epoch or the trial start."""

    model_config = ConfigDict(frozen=True)

    zero_epoch: StrictStr | None = None


class FieldDescriptor(SharedModel):
    """A field's labelled dimensions, display name and scientific metadata."""

    model_config = ConfigDict(frozen=True)

    dims: tuple[Name, ...]
    dtype: FieldDType | None = Field(default=None, exclude_if=lambda value: value is None)
    units: StrictStr | None = None
    quantity: StrictStr | None = None
    label: StrictStr | None = None
    frame: StrictStr | None = None
    space: SignalSpace | None = Field(default=None, exclude_if=lambda value: value is None)
    trial_time: TrialFigureTime | None = None
    inline_values: tuple[JsonValue, ...] | None = None
    stack_kind: StackCoordinateKind | None = Field(default=None, exclude_if=lambda value: value is None)
    """The role of a coordinate on a planned stack port."""
    levels: tuple[StrictStr, ...] | None = Field(default=None, exclude_if=lambda value: value is None)
    """The values a text coordinate may take, in their order. A reader that orders the coordinate's values follows it,
    where the coordinate states it, and otherwise sorts them. A value outside it is refused."""
    step: StepLabel | None = Field(default=None, exclude_if=lambda value: value is None)
    """The step label whose numbers the field holds. Its values are then renumbered for each request that reads them,
    checked against that request's inputs, and shown by name. An operation that copies them into a field that does not
    state it, or into ``attrs``, makes plain integers of them: nothing can tell those from a count."""
    counts: Name | None = Field(default=None, exclude_if=lambda value: value is None)
    """The dimension whose members this coordinate counts, one count per member for each draw along its other
    dimension, as a resample or a fold draws them: the data stand for their members gathered that many times. It is
    carried while the counted dimension survives; a reduction across that dimension weights by it, or runs once per
    draw on the members gathered."""

    @model_validator(mode="after")
    def _step_holds_numbers(self) -> FieldDescriptor:
        if self.step is not None and (self.dtype != "int" or self.units is not None):
            raise ValueError(_STEP_VALUES)
        return self

    @model_validator(mode="after")
    def _levels_order_text(self) -> FieldDescriptor:
        if self.levels is None:
            return self
        if self.dtype not in (None, "text") or len(set(self.levels)) != len(self.levels):
            raise ValueError("Levels are the distinct values of a text coordinate.")
        if self.inline_values is not None and (
            outside := {value for value in self.inline_values if value is not None and value not in self.levels}
        ):
            raise ValueError(f"Values outside the levels: {sorted(map(str, outside))}")
        return self

    @model_validator(mode="after")
    def _counts_one_dimension(self) -> FieldDescriptor:
        if self.counts is not None and (
            len(self.dims) != 2 or self.counts not in self.dims or self.dtype not in (None, "int")
        ):
            raise ValueError("A counts coordinate holds integers along the dimension it counts and one of draws.")
        return self

    @field_validator("inline_values", mode="before")
    @classmethod
    def _validate_inline_json(cls, value: object) -> object:
        if isinstance(value, (tuple, list)):
            validate_canonical_json_v2(list(value))
        return value

    @field_validator("inline_values")
    @classmethod
    def _share_inline_json(cls, values: tuple[JsonValue, ...] | None) -> tuple[JsonValue, ...] | None:
        return None if values is None else tuple(map(freeze_json, values))

    @field_validator("dims")
    @classmethod
    def _distinct_dims(cls, dims: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(dims)) != len(dims):
            raise ValueError("a field cannot use the same dimension twice")
        return dims


def stated_steps(coordinates: dict[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
    """``coordinates`` with each integer one named by a step label stating it. Any other of that name, as a Train
    metric's text coordinate ``model``, holds no step."""
    named = {
        name: field for name in STEP_LABELS
        if (field := coordinates.get(name)) is not None and field.dtype == "int"
    }
    if other := sorted(name for name, field in named.items() if field.step not in (None, name)):
        raise ValueError(f"coordinates named by a step label state another: {other}")
    if measured := sorted(name for name, field in named.items() if field.units is not None):
        raise ValueError(f"{_STEP_VALUES}: {measured}")
    stated = {name: field.model_copy(update={"step": name}) for name, field in named.items() if field.step is None}
    return coordinates | stated if stated else coordinates


def without_coordinate_roles(variables: dict[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
    """``variables``, refused when one states a role only a coordinate has: in a stack, or counting a dimension."""
    if stacked := sorted(name for name, field in variables.items() if field.stack_kind is not None):
        raise ValueError(f"variables state the role of a stack's coordinate: {stacked}")
    if counting := sorted(name for name, field in variables.items() if field.counts is not None):
        raise ValueError(f"variables count a dimension: {counting}")
    return variables


@dataclass(frozen=True)
class Counts:
    """A counts coordinate: the dimension it counts, and that of its draws, its other dimension."""

    counted: str
    draws: str
    dims: tuple[str, ...]
    """The coordinate's dimensions, in its order."""


def counted(coordinates: Mapping[str, FieldDescriptor], dims: Collection[str] | None = None) -> dict[str, Counts]:
    """The counts coordinates of ``coordinates``, or those that count one of ``dims``, refused when two of them
    share their draws: draws shared by two dimensions are not one count per member of each."""
    chosen = {
        name: Counts(dim, next(other for other in field.dims if other != dim), field.dims)
        for name, field in coordinates.items() if (dim := field.counts) is not None and (dims is None or dim in dims)
    }
    draws = [counts.draws for counts in chosen.values()]
    if len(set(draws)) != len(draws):
        raise ValueError("Two counts coordinates of one dataset share their draws.")
    return chosen


def element_axes(key: str, shape: tuple[int, ...]) -> tuple[str, ...]:
    """The element dimensions of the field ``key`` holding values of ``shape``: ``{key}:axis{i}`` for each axis."""
    return tuple(f"{key}:axis{index}" for index in range(len(shape)))


def is_element_dimension(dim: str) -> bool:
    """Whether ``dim`` indexes the elements of one value, as ``xy`` and a field's own ``{key}:axis{i}`` do."""
    return dim == "xy" or _ELEMENT_AXIS.search(dim) is not None


_ELEMENT_AXIS = re.compile(r":axis\d+$")


def replicate_axis_index(dims: tuple[str, ...], after: str | None) -> int:
    return dims.index(after) + 1 if after is not None and after in dims else 0


def replica_coordinate(ids: tuple[str, ...] | None = None) -> FieldDescriptor:
    return FieldDescriptor(dims=(REPLICATE_DIM,), dtype="text", label="Replicate", inline_values=ids)


class DatasetDescriptor(SharedModel):
    """Versioned semantic fields and sizes, independent of physical tensor headers."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["feedbax.dataset.v1"] = "feedbax.dataset.v1"
    dimensions: dict[Name, DimensionSize]
    variables: dict[Name, FieldDescriptor]
    coords: dict[Name, FieldDescriptor] = Field(default_factory=dict)
    attrs: dict[str, JsonValue] = Field(default_factory=dict)
    schema_id: Name | None = None

    @field_validator("coords")
    @classmethod
    def _state_steps(cls, coords: dict[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
        return stated_steps(coords)

    @field_validator("variables")
    @classmethod
    def _unstacked(cls, variables: dict[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
        return without_coordinate_roles(variables)

    @field_validator("attrs", mode="before")
    @classmethod
    def _validate_attrs_json(cls, value: object) -> object:
        validate_canonical_json_v2(value)
        return value

    @model_validator(mode="after")
    def _validate_fields(self) -> DatasetDescriptor:
        counted(self.coords)
        if overlap := self.variables.keys() & self.coords.keys():
            raise ValueError(f"fields are both variables and coordinates: {sorted(overlap)}")
        for name, field in (*self.variables.items(), *self.coords.items()):
            if unknown := set(field.dims) - self.dimensions.keys():
                raise ValueError(f"field {name!r} uses undeclared dimensions: {sorted(unknown)}")
            if field.inline_values is not None and len(field.inline_values) != prod(
                self.shape(name)
            ):
                raise ValueError(f"inline values for field {name!r} do not match its dimensions")
        return self

    def __hash__(self) -> int:
        """Its content, since a refusal that holds it is hashable and its members are dicts."""
        return hash(canonical_json_v2_bytes(self.model_dump(mode="json")))

    def field(self, name: str) -> FieldDescriptor:
        """Look up a variable or coordinate by its unambiguous name."""
        if name in self.variables:
            return self.variables[name]
        return self.coords[name]

    @property
    def steps(self) -> dict[str, StepLabel]:
        """The label of each step field, by the field's name."""
        return {
            name: field.step for name, field in (*self.coords.items(), *self.variables.items()) if field.step is not None
        }

    def shape(self, name: str) -> tuple[int, ...]:
        """Derive a field shape from the sizes of its labelled dimensions."""
        return tuple(self.dimensions[dim] for dim in self.field(name).dims)

    @property
    def tensor_names(self) -> frozenset[str]:
        """The fields whose values are supplied by a numerical tensor source."""
        return frozenset(
            name
            for name, field in (*self.variables.items(), *self.coords.items())
            if field.inline_values is None
        )

    def validate_tensor_shapes(self, tensor_shapes: Mapping[str, Sequence[int]]) -> None:
        """Require an exact tensor-name and dimension-size match to the physical header."""
        expected = self.tensor_names
        if tensor_shapes.keys() != expected:
            missing = sorted(expected - tensor_shapes.keys())
            extra = sorted(tensor_shapes.keys() - expected)
            raise ValueError(f"dataset tensor names differ from descriptor: {missing=}, {extra=}")
        for name, shape in tensor_shapes.items():
            actual = tuple(shape)
            expected_shape = self.shape(name)
            if actual != expected_shape:
                raise ValueError(f"tensor {name!r} has shape {actual}, expected {expected_shape}")

    def json_value(self) -> dict[str, JsonValue]:
        """The semantic metadata value embedded by the array container. A coordinate named by its step label does not
        state it again."""
        value = self.model_dump(mode="json", exclude_none=True)
        for name in STEP_LABELS & value["coords"].keys():
            value["coords"][name].pop("step", None)
        return value

    def to_json(self) -> bytes:
        return canonical_json_v2_bytes(self.json_value())

    @classmethod
    def from_json_value(cls, value: JsonValue) -> DatasetDescriptor:
        if not isinstance(value, dict) or "schema_version" not in value:
            raise ValueError("dataset descriptor requires a schema_version")
        return cls.model_validate(value)



class OutputNotKept(Refusal, code="output_not_kept", text="{outputs} is not kept. Keep it, or run its step again."):
    producer: Key
    outputs: tuple[RefusalName, ...]
    descriptor: DatasetDescriptor | None = absent()
    """The output's shape, which remains when a values read finds the output not kept."""


class DatasetProductRef(ReferenceValue):
    """An exact dataset object and the independent digest of its array descriptor."""

    content: ContentRef
    descriptor_sha256: Sha256

    @model_validator(mode="after")
    def _require_blob(self) -> DatasetProductRef:
        if self.content.tree:
            raise ValueError("a dataset product must refer to a single content object")
        return self

    @property
    def object_ref(self) -> ContentObjectRef:
        """The custody reference derived from the portable content identity."""
        return ContentObjectRef((self.content.sha256, self.content.size))
