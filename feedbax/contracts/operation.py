"""Portable discovery of operations and their typed ports."""

from collections.abc import Collection, Iterable, Mapping
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, JsonValue, field_validator, model_validator

from feedbax.contracts._request_codec import same_typed_value

from feedbax.contracts.base import SharedModel, StrictModel
from feedbax.contracts.dataset import REPLICATE_DIM, FieldDescriptor, counted, replicate_axis_index, stated_steps, without_coordinate_roles
from feedbax.contracts.graph import ParamSchema
from feedbax.contracts.worker_environment import worker_environment


CHOSEN_FIELD_AXIS = ":axis"
"""Prefix of a selected variable's dimension that the chosen field owns: ``":axis0"`` is its first element axis."""


def chosen_axis(index: int) -> str:
    """The ``index``-th element dimension of whichever field a setting chooses, as a selected variable declares it."""
    return f"{CHOSEN_FIELD_AXIS}{index}"


def chosen_field(name: str, required: FieldDescriptor) -> FieldDescriptor:
    """A selected variable's requirement for the field ``name``, its own element dimensions named after it."""
    if not any(dim.startswith(CHOSEN_FIELD_AXIS) for dim in required.dims):
        return required
    return required.model_copy(update={
        "dims": tuple(name + dim if dim.startswith(CHOSEN_FIELD_AXIS) else dim for dim in required.dims),
    })


class DatasetPort(SharedModel):
    """Dataset schemas and fields accepted or produced by a port."""

    schema_ids: tuple[str, ...] = Field(min_length=1)
    variables: dict[str, FieldDescriptor] = Field(default_factory=dict)
    selected_variables: dict[str, FieldDescriptor] = Field(default_factory=dict)
    """Fields chosen by a setting, by the setting's name. A dimension written ``chosen_axis(i)`` is the chosen
    field's own element dimension ``{key}:axis{i}``."""
    coordinates: dict[str, FieldDescriptor] = Field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Current display labels by coordinate and stable member ID. Only planned ports supply them."""
    optional_dimensions: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    """Declared scientific axes preserved when present in the bound dataset."""
    singleton_dimensions: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    """Axes Plan knows contain exactly one member."""
    element_sizes: dict[str, int] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The size of a dimension where it is known: a planned port knows those that index a field's elements, such as
    ``xy`` and ``{key}:axis{i}``, and an operation's output keeps those of its inputs that it does not read across,
    and those its ``working`` arrays name; the port of a bound dataset knows every dimension's."""
    working: tuple[tuple[str, ...], ...] = Field(default=(), exclude_if=lambda value: not value)
    """The dimensions of each array an operation holds while it makes this output, beside its inputs and outputs. A
    dimension named twice is its size squared. Only an output's port states them."""

    @field_validator("coordinates")
    @classmethod
    def _state_steps(cls, coordinates: dict[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
        counted(coordinates)
        return stated_steps(coordinates)

    @field_validator("variables")
    @classmethod
    def _unstacked(cls, variables: dict[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
        return without_coordinate_roles(variables)

    def chosen_variables(self, parameters: BaseModel) -> dict[str, FieldDescriptor]:
        """The selected variables' requirements, by the field each setting in ``parameters`` chooses."""
        return {
            (name := getattr(parameters, setting)): chosen_field(name, required)
            for setting, required in self.selected_variables.items()
        }

    @property
    def dimensions(self) -> frozenset[str]:
        return frozenset(
            dimension for fields in (self.variables, self.coordinates)
            for field in fields.values() for dimension in field.dims
        )

    @property
    def uses_replicate_axis(self) -> bool:
        return REPLICATE_DIM in self.dimensions or any(
            REPLICATE_DIM in field.dims for field in self.selected_variables.values()
        )

    def with_replicate_axis(
        self, coordinate: FieldDescriptor, *, after: str | None = None,
    ) -> "DatasetPort":
        if self.uses_replicate_axis or REPLICATE_DIM in self.variables or REPLICATE_DIM in self.coordinates:
            raise ValueError("Mapped results must describe a single replicate")

        def replicate(field: FieldDescriptor) -> FieldDescriptor:
            dims = field.dims
            axis = replicate_axis_index(dims, after)
            return field.model_copy(update={
                "dims": (*dims[:axis], REPLICATE_DIM, *dims[axis:]), "inline_values": None,
            })

        return self.model_copy(update={
            "variables": {name: replicate(field) for name, field in self.variables.items()},
            "coordinates": {REPLICATE_DIM: coordinate, **self.coordinates},
        })

    def for_dimensions(self, dimensions: Collection[str]) -> Self:
        return self._without_dimensions(set(self.optional_dimensions) - set(dimensions))

    def _without_dimensions(self, absent: set[str]) -> Self:
        if not absent:
            return self

        def fitted(fields: dict[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
            return {
                name: field.model_copy(update={
                    "dims": tuple(dim for dim in field.dims if dim not in absent), "inline_values": None,
                }) if absent.intersection(field.dims) else field
                for name, field in fields.items()
            }

        return with_coordinate_value_labels(self.model_copy(update={
            "variables": fitted(self.variables),
            "selected_variables": fitted(self.selected_variables),
            "coordinates": fitted({
                name: field for name, field in self.coordinates.items()
                if not field.dims or not absent.issuperset(field.dims)
            }),
            "singleton_dimensions": tuple(dim for dim in self.singleton_dimensions if dim not in absent),
        }), {})


def with_coordinate_value_labels[P: DatasetPort](
    port: P, candidates: Mapping[str, Mapping[str, str]],
) -> P:
    """Project names to the members of the coordinates this port exposes."""
    labels = {}
    for name, names in (port.value_labels | dict(candidates)).items():
        if not names or (field := port.coordinates.get(name)) is None:
            continue
        if field.inline_values is None:
            labels[name] = names
        else:
            members = {str(value) for value in field.inline_values}
            if names.keys() <= members:
                labels[name] = names
            elif selected := {key: label for key, label in names.items() if key in members}:
                labels[name] = selected
    return port.model_copy(update={"value_labels": labels})


def common_coordinate_value_labels(
    candidates: Iterable[Mapping[str, Mapping[str, str]]],
) -> dict[str, dict[str, str]]:
    """Keep agreed member names in the first source's member order."""
    sources = iter(candidates)
    first = next(sources, {})
    # Stacked members share their ports, so a source repeated by identity is compared once.
    others = tuple({id(source): source for source in sources if source is not first}.values())
    common = {}
    for field, members in first.items():
        other_members = [source.get(field, {}) for source in others]
        agreed = {
            key: label for key, label in members.items()
            if all(names.get(key) == label for names in other_members)
        }
        if agreed:
            common[field] = agreed
    return common


class WholeDimensions(SharedModel):
    """The operation parameter whose value lists the label dimensions the port takes whole."""

    parameter: str = Field(min_length=1)


type Takes = Literal["all", "one"] | WholeDimensions
"""What a dataset port takes of each label dimension of what is bound: the whole stack (``all``), one member
(``one``), or the dimensions a parameter lists. The operation is one request per combination of the labels it takes
one element of."""


class CoordinateValues(SharedModel):
    """A setting selects values of one declared dataset coordinate."""

    kind: Literal["coordinate_value"] = "coordinate_value"
    coordinate: str = Field(min_length=1)


type DirectDatasetSelector = Literal[
    "dimension", "dimensions", "coordinate", "coordinates", "coordinate_value", "field", "task_variable", "task_variables",
]
type SelectorSetting = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]*(\.[A-Za-z0-9_][A-Za-z0-9_-]*)*$")]


class DependentDatasetSelector(SharedModel):
    """A selector whose choices depend on another named setting of the operation."""

    kind: Literal["by_setting"] = "by_setting"
    setting: SelectorSetting
    selector: DirectDatasetSelector


type DatasetSelector = DirectDatasetSelector | CoordinateValues | DependentDatasetSelector
"""What a setting of a dataset port names: one dimension, several dimensions, several coordinates, a coordinate and
one of its values, values of one fixed coordinate, one variable or coordinate, or one or several Task variables by the ids their Task document
gives them, whether the dataset holds each as a coordinate or a variable."""


class ReadsAcross(SharedModel):
    """The dimensions an operation reads across of one dataset input, from its settings. Along every other dimension
    it is a map: the result for one member does not depend on the others, so it may be given that dimension whole, in
    blocks, or one member per request."""

    settings: tuple[SelectorSetting, ...] = Field(default=(), exclude_if=lambda value: not value)
    """Settings of this input's selectors. One that chooses dimensions reads across them; one that chooses
    coordinates or variables reads across their dimensions."""
    dimensions: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    """Dimensions it reads across under any settings."""
    accepts_counts: bool = Field(default=False, exclude_if=lambda value: not value)
    """Whether it weights members by a counts coordinate along a dimension it reads across, keeping the counts'
    other dimension. Without, it is run once per draw of the counts, on the members gathered."""


class DatasetInputPort(DatasetPort):
    schema_ids: Annotated[tuple[str, ...], Field(min_length=1)] | Literal["any"]
    label: str = Field(pattern=r"\S")
    kind: Literal["dataset"] = "dataset"
    reads_across: ReadsAcross | None = Field(default=None, exclude_if=lambda value: value is None)
    """What the operation reads across, stated by an operation that is a map along every other dimension and is
    given those dimensions whole. Plan takes such an input's stack whole. An input that does not state it is read by
    a function written for fixed data, fed as ``takes`` and ``replicates`` say."""
    takes: Takes = "all"
    replicates: Literal["map", "all"] = Field(default="map", exclude_if=lambda value: value == "map")
    family: bool = Field(default=False, exclude_if=lambda value: not value)
    """Whether the port stands for one input per name its operation's settings give, each a role of its own."""
    selectors: dict[SelectorSetting, DatasetSelector] = Field(
        default_factory=dict, exclude_if=lambda value: not value,
    )
    """Settings that select dimensions, coordinates or a coordinate member of this port."""
    every_variable: tuple[SelectorSetting, ...] = Field(default=(), exclude_if=lambda value: not value)
    """Settings of ``selected_variables`` that, when absent, choose every variable of the input that meets their
    requirement."""

    def chosen_names(self, setting: str, value: str | None, available: Mapping[str, FieldDescriptor]) -> tuple[str, ...]:
        """The variables of ``available`` that ``setting`` chooses: the one it names, or, when it is absent and listed
        in ``every_variable``, each whose type, units and frame meet the setting's requirement."""
        if value is not None:
            return (value,)
        if setting not in self.every_variable:
            return ()
        required = self.selected_variables[setting]
        return tuple(
            name for name, field in available.items()
            if (required.dtype is None or field.dtype == required.dtype)
            and all(getattr(required, attr) in (None, getattr(field, attr)) for attr in ("units", "frame"))
        )

    @model_validator(mode="after")
    def _one_reading(self) -> "DatasetInputPort":
        if unknown := set(self.every_variable) - self.selected_variables.keys():
            raise ValueError(f"Every-variable settings that select no variable of this input: {sorted(unknown)}")
        if self.reads_across is not None:
            if self.takes != "all" or self.replicates != "map":
                raise ValueError("An input that states what it reads across is not fed by takes or replicates.")
            if unknown := set(self.reads_across.settings) - self.selectors.keys() - self.selected_variables.keys():
                raise ValueError(f"Reads across settings that select nothing of this input: {sorted(unknown)}")
        return self

    @property
    def uses_replicate_axis(self) -> bool:
        return self.reads_across is not None or self.replicates == "all" or super().uses_replicate_axis


class DatasetOutputPort(DatasetPort):
    schema_ids: Annotated[tuple[str, ...], Field(min_length=1)] | Literal["input"]
    """``"input"``: the output has the concrete schema of its carried dataset, once resolved."""
    fields: Literal["declared", "input", "resolved"] = Field(
        default="declared", exclude_if=lambda value: value == "declared",
    )
    """Where the output's fields come from: the names declared here, which a resolver may fit; its carried input's,
    with fewer members; or wholly its resolver."""
    label: str = Field(pattern=r"\S")
    carries: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The input role whose surviving coordinates and labelled entries this output carries."""
    member_dimension: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The output dimension that indexes a carried Task's trials."""
    model_state_dimension: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The output dimension partitioned by the bound Model's independent state fields."""

    @model_validator(mode="after")
    def _schema_follows_fields(self) -> "DatasetOutputPort":
        if self.schema_ids == "input" and (self.fields == "declared" or self.carries is None):
            raise ValueError("An output in its input's schema carries that input, and its fields are not declared.")
        return self


type ModelSelector = Literal["model_states", "model_signals", "model_wires"]


class ModelLiteralChoice(StrictModel):
    value: str | int | float | bool
    label: str = Field(pattern=r"\S")


class ModelPort(StrictModel):
    label: str = Field(pattern=r"\S")
    kind: Literal["model"] = "model"
    selectors: dict[str, ModelSelector] = Field(default_factory=dict, exclude_if=lambda value: not value)
    literal_choices: dict[str, tuple[ModelLiteralChoice, ...]] = Field(default_factory=dict, exclude_if=lambda value: not value)


class ObjectiveWhen(StrictModel):
    """A validated setting that must equal or contain the given value to read the Objective."""

    parameter: str = Field(min_length=1)
    value: str | int | float | bool


class TaskPort(StrictModel):
    label: str = Field(pattern=r"\S")
    kind: Literal["task"] = "task"
    task_key: str | None = None
    objective: Literal["always"] | ObjectiveWhen | None = Field(default=None, exclude_if=lambda value: value is None)
    seed_parameter: str | None = Field(default=None, exclude_if=lambda value: value is None)
    seed_input: str | None = Field(default=None, exclude_if=lambda value: value is None)


OperationInputPort = Annotated[DatasetInputPort | ModelPort | TaskPort, Field(discriminator="kind")]


class JaxOperation(StrictModel):
    """The numerical worker required to execute an operation."""

    backend: Literal["cpu", "gpu"]
    floating_point_bits: Literal[32, 64]

    def environment(self) -> dict[str, str]:
        return worker_environment(self.backend, floating_point_bits=self.floating_point_bits)


class OperationDefinition(StrictModel):
    """Data needed to discover, wire, and author a registered operation."""

    key: str
    owner: str
    owner_version: str
    renamed_from: tuple[str, ...] = ()
    label: str
    param_schema: list[ParamSchema]
    parameter_json_schema: dict[str, JsonValue]
    static_parameters: tuple[str, ...]
    inputs: dict[str, OperationInputPort]
    outputs: dict[str, DatasetOutputPort]
    numerical: JaxOperation | None = None

    @property
    def objective_requirement(self) -> Literal["always"] | ObjectiveWhen | None:
        return next((port.objective for port in self.inputs.values() if isinstance(port, TaskPort)), None)

    def requires_objective(self, parameters: BaseModel) -> bool:
        requirement = self.objective_requirement
        if not isinstance(requirement, ObjectiveWhen):
            return requirement == "always"
        value = getattr(parameters, requirement.parameter)
        values = value if isinstance(value, (list, tuple)) else (value,)
        return any(same_typed_value(item, requirement.value) for item in values)



def carried_coordinates(
    coordinates: Mapping[str, FieldDescriptor], dimensions: Collection[str],
) -> dict[str, FieldDescriptor]:
    """Inherit fields whose dimensions all survive in the product, and each counts coordinate whose counted dimension
    survives, which brings its draws."""
    return {
        name: field for name, field in coordinates.items()
        if (field.counts in dimensions if field.counts is not None else all(dim in dimensions for dim in field.dims))
    }

def operation_input_port(actual: DatasetPort, expected: DatasetPort) -> DatasetPort:
    """The input visible to one invocation after any implicit replica mapping."""
    if not actual.uses_replicate_axis or expected.uses_replicate_axis:
        return actual
    return actual._without_dimensions({REPLICATE_DIM})


def require_restricted_output(input_port: DatasetPort, output: DatasetPort) -> None:
    detail = "The operation's restricted output must preserve its input schema and fields."
    if (
        input_port.schema_ids != output.schema_ids
        or input_port.optional_dimensions != output.optional_dimensions
        or not set(input_port.singleton_dimensions) <= set(output.singleton_dimensions) <= input_port.dimensions
    ):
        raise ValueError(detail)
    for before, after in ((input_port.variables, output.variables), (input_port.coordinates, output.coordinates)):
        if before.keys() != after.keys():
            raise ValueError(detail)
        for name, narrowed in after.items():
            original = before[name]
            if original.model_copy(update={"inline_values": None}) != narrowed.model_copy(update={"inline_values": None}):
                raise ValueError(detail)
            if narrowed.inline_values is not None:
                known = iter(original.inline_values or ())
                if not all(any(same_typed_value(value, candidate) for candidate in known) for value in narrowed.inline_values):
                    raise ValueError("The operation's restricted output must preserve the order of known values.")
    if any(input_port.value_labels.get(name, {}).get(value) != label
           for name, labels in output.value_labels.items() for value, label in labels.items()):
        raise ValueError(detail)


def require_dataset_port(actual: DatasetPort, expected: DatasetPort, *, fields: bool = True) -> DatasetPort:
    if expected.schema_ids != "any" and not set(actual.schema_ids) <= set(expected.schema_ids):
        raise ValueError(f"Requires dataset schemas {expected.schema_ids}, got {actual.schema_ids}.")
    actual = operation_input_port(actual, expected)
    if fields:
        expected = expected.for_dimensions(actual.dimensions)
        require_dataset_fields(actual.variables, expected.variables)
        require_dataset_fields(actual.coordinates, expected.coordinates)
    return actual


def stacking_dimensions(name: str, actual: FieldDescriptor | None, required: FieldDescriptor) -> tuple[str, ...]:
    """The dimensions stacked in front of a field that ends in ``required``'s dimensions and metadata."""
    count = len(actual.dims) - len(required.dims) if actual is not None else -1
    if (
        actual is None
        or count < 0
        or actual.dims[count:] != required.dims
        or (required.units is not None and actual.units != required.units)
        or (required.frame is not None and actual.frame != required.frame)
    ):
        raise ValueError(
            f"Dataset field {name!r} requires {required.dims}, after any stacking dimensions, "
            "with the declared units and frame."
        )
    return actual.dims[:count]


def require_dataset_fields(
    actual: Mapping[str, FieldDescriptor],
    expected: Mapping[str, FieldDescriptor],
) -> None:
    """Require declared fields with their dimensions and scientific metadata."""
    for name, required in expected.items():
        field = actual.get(name)
        if (
            field is None
            or field.dims != required.dims
            or (required.units is not None and field.units != required.units)
            or (required.frame is not None and field.frame != required.frame)
        ):
            raise ValueError(
                f"Dataset field {name!r} requires {required.dims} with the declared units and frame."
            )
