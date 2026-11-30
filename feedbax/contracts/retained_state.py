"""Dataset fields of the Model state shared by rollout planning and recording."""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from math import prod

from feedbax.contracts.dataset import FieldDType, FieldDescriptor
from feedbax.contracts.expression_units import UNITS
from feedbax.contracts.expression_values import ANGLE, LENGTH, TIME, SignalSpace
from feedbax.contracts.model_delay import ModelDelayCarry
from feedbax.contracts.model_values import StateValue
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.semantic_values import semantic_key


_QUANTITIES = {
    LENGTH.combine(TIME, -1): "velocity",
    ANGLE: "angle",
    ANGLE.combine(TIME, -1): "angular_velocity",
    UNITS["N"].dimensions: "force",
    UNITS["N*m"].dimensions: "torque",
}


def sampled_quantity(units: str | None, space: SignalSpace | None) -> str | None:
    unit = UNITS.get(units)
    if unit is None:
        return None
    if space == "point":
        return "position"
    if space == "free" and unit.dimensions == LENGTH:
        return "displacement"
    return _QUANTITIES.get(unit.dimensions)


@dataclass(frozen=True)
class RetainedStateField:
    key: str
    axes: tuple[str, ...]
    units: str | None
    dtype: FieldDType
    space: SignalSpace | None = None
    position: bool = False
    configuration: bool = False
    shape: tuple[int, ...] = ()

    @property
    def floating(self) -> bool:
        return self.dtype == "float"

    def descriptor(self, sample_axes: tuple[str, ...]) -> FieldDescriptor:
        return FieldDescriptor(
            dims=(*sample_axes, "state_time", *self.axes), units=self.units,
            quantity=sampled_quantity(self.units, self.space),
            frame="world" if self.space is not None else None,
        )


@dataclass(frozen=True)
class RetainedStateLayout:
    fields: tuple[RetainedStateField, ...] = ()
    opaque_owners: tuple[tuple[str, ...], ...] = ()


def owner_state_field(
    owner: tuple[str, ...], declaration: StateValue, shape: tuple[int, ...], *,
    dtype: FieldDType, suffix: str = "",
) -> RetainedStateField:
    """Name one storage leaf from its owner declaration and resolved array shape."""
    symbol = declaration.symbol + suffix
    occurrence = "/".join(owner)
    if declaration.subtree:
        axes = tuple(f"{occurrence}:{symbol}:axis{axis}" for axis in range(len(shape)))
    elif declaration.axis == "xy":
        if shape != (2,):
            raise ValueError(f"{symbol} requires two Cartesian coordinates")
        axes = ("xy",)
    elif declaration.axis == "muscle" and shape == ():
        axes = ()
    else:
        if len(shape) != 1:
            raise ValueError(f"{symbol} requires a one-dimensional owner axis")
        axes = (f"{occurrence}:{declaration.axis}",)
    return RetainedStateField(
        semantic_key("model", "state", owner, symbol), axes, declaration.units, dtype,
        space=declaration.space, position=declaration.space == "point", configuration=declaration.configuration,
        shape=shape,
    )


def delay_state_field(
    scope: tuple[str, ...],
    delay: ModelDelayCarry,
    path: tuple[str, ...],
    shape: tuple[int, ...],
    dtype: FieldDType,
) -> RetainedStateField:
    """Name an independent delay leaf, with its history and signal component axes."""
    name = "/".join((*scope, delay.model_wire_id, delay.model_delay_id))
    history = (f"{name}:history",) if delay.steps > 1 else ()
    signal = name + pointer(path) if path else name
    axes = (signal,) if len(shape) == 1 else tuple(f"{signal}:axis{axis}" for axis in range(len(shape)))
    key = semantic_key("model", "carry", scope, delay.model_delay_id, wire=delay.model_wire_id)
    return RetainedStateField(
        key + pointer(path) if path else key, (*history, *axes), None if path else delay.units, dtype,
        shape=(delay.steps, *shape) if history else shape,
    )


def state_field_components(fields: Iterable[RetainedStateField]) -> tuple[str, ...]:
    """Give every floating component of the independent Step state its Model field key."""
    return tuple(
        field.key for field in fields if field.floating and not field.configuration
        for _ in range(prod(field.shape))
    )


def state_component_indices(
    components: Sequence[str], selected: Collection[str], *, excluding: bool = False,
) -> tuple[int, ...]:
    """Resolve Model state field keys to the positions of their flattened components."""
    wanted = set(selected)
    if wanted - set(components):
        raise ValueError("Choose Model states present in the bound Model.")
    if not wanted:
        return tuple(range(len(components)))
    return tuple(index for index, key in enumerate(components) if (key in wanted) != excluding)


STATE_FIELD = "state_field"


def state_field_descriptor(
    dimension: str,
    *,
    components: tuple[str, ...] | None = None,
) -> FieldDescriptor:
    return FieldDescriptor(
        dims=(dimension,), dtype="text", label="Model state", inline_values=components,
    )
