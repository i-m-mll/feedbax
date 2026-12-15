"""Whether a checkpoint's model values fit another resolved graph, read without constructing either model.

Owners are compared from the resolved specs. Only a learned owner whose resolved parameters differ is
traced: its construction runs under `jax.eval_shape`, so no array is computed and nothing compiles.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from operator import attrgetter
from typing import TYPE_CHECKING, Literal

from feedbax.contracts.canonical_json import canonical_json_v1_bytes
from feedbax.contracts.model_attachment import is_generated_attachment_node
from feedbax.contracts.model_occurrence import graph_leaf_specs
from feedbax.contracts.model_values import (
    component_model_facts, model_array_dtype_fits, model_owner_class, model_value_schema,
)
from feedbax.contracts.semantic_values import semantic_key

if TYPE_CHECKING:
    from feedbax.component_registry import ComponentRegistry
    from feedbax.contracts.graph import ComponentSpec, GraphSpec


@dataclass(frozen=True)
class ValueShape:
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class BuildRefusal:
    reason: str


type LearnedShapes = Mapping[str, ValueShape]


@dataclass(frozen=True)
class Misfit:
    """The leaf path the graphs share, or () when the misfit concerns the whole Model."""

    path: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class CheckpointProjection:
    retained: frozenset[tuple[str, ...]]
    placed_only: frozenset[tuple[str, ...]]
    product_only: frozenset[tuple[str, ...]]


_traced: dict[tuple[str, str, int | None, bytes], LearnedShapes | BuildRefusal] = {}


def learned_shapes(name: str, node: ComponentSpec, components: ComponentRegistry) -> LearnedShapes | BuildRefusal:
    """The shape of each learned value of a resolved leaf, memoised for the life of the process."""
    key = (name, node.type, node.revision, canonical_json_v1_bytes(node.params))
    if (known := _traced.get(key)) is None:
        known = _traced[key] = _trace(name, node, components)
    return known


def _trace(name: str, node: ComponentSpec, components: ComponentRegistry) -> LearnedShapes | BuildRefusal:
    import jax
    import jax.random as jr

    from feedbax.compiler.builders import build_component
    from feedbax.compiler.serialization import _materialize_component_param_value, _split_lowering_metadata

    meta = components.get(node.type)
    facts = component_model_facts(node, components)
    assert meta is not None and facts is not None

    def build():
        params, _ = _split_lowering_metadata(node, meta)
        params = {
            field: _materialize_component_param_value(value)
            for field, value in params.items()
        }
        if "key" in meta.params.build_context_fields:
            params["key"] = jr.PRNGKey(0)
        return build_component(name, node.type, params, component_registry=components, params_resolved=True)

    try:
        built = jax.eval_shape(build)
    except Exception as error:  # Component construction is foreign code; its refusal is the run's reason.
        return BuildRefusal(str(error))
    return {
        value.symbol: ValueShape(tuple(leaf.shape), str(leaf.dtype))
        for value in facts.values
        if value.kind == "parameter" and (leaf := attrgetter(value.field)(built)) is not None
    }


def checkpoint_projection(
    placed: GraphSpec, product: GraphSpec, components: ComponentRegistry,
) -> CheckpointProjection | Misfit:
    """Authoritative values can cross placement only between identical owners."""
    placed_leaves, product_leaves = map(lambda graph: dict(graph_leaf_specs(graph)), (placed, product))
    retained = placed_leaves.keys() & product_leaves.keys()
    for path in sorted(retained):
        if placed_leaves[path] != product_leaves[path]:
            return Misfit(path, "The trial Set changes an owner that is also in the published Model.")
    placed_only = placed_leaves.keys() - retained
    product_only = product_leaves.keys() - retained
    for path in sorted(placed_only | product_only):
        node = placed_leaves[path] if path in placed_only else product_leaves[path]
        facts = component_model_facts(node, components)
        if facts is None:
            return Misfit(path, "The placing step has an owner with no checkpoint declaration.")
        if facts.is_fixed_configuration(node) or not facts.values:
            continue
        if any(value.kind == "source" for value in facts.values):
            return Misfit(path, "An owner present on only one side of trial Set placement has a checkpoint value.")
        shapes = learned_shapes(path[-1], node, components)
        if isinstance(shapes, BuildRefusal):
            return Misfit(path, shapes.reason)
        if shapes:
            return Misfit(path, "An owner present on only one side of trial Set placement has a checkpoint value.")
    return CheckpointProjection(frozenset(retained), frozenset(placed_only), frozenset(product_only))


@dataclass(frozen=True)
class CheckpointTransfer:
    """How a checkpoint initialises another Model: every value it has goes to the value of the same name and schema.

    `fresh` holds the semantic addresses of values in shared components that have no source, and `added` the
    components the checkpoint lacks; both keep the target's own initialisation.
    """

    fresh: frozenset[str] = frozenset()
    added: frozenset[tuple[str, ...]] = frozenset()


@dataclass(frozen=True)
class _Value:
    schema: str
    """The value's schema, which with its kind also settles how it is stored."""
    shape: ValueShape | None
    """None for a scalar source value."""


def _values_misfit(
    source: ComponentSpec, held: Mapping[str, _Value], destination: ComponentSpec, places: Mapping[str, _Value],
) -> tuple[Literal["revision", "schema", "shape", "dtype"], str] | None:
    """Why the values ``source`` holds do not go to ``destination``, and the first that does not: what a restore
    verifies, read before one. ``places`` may hold more."""
    stated = {node.revision for node in (source, destination)} - {None}
    if destination.type == source.type and len(stated) > 1:
        return "revision", ""
    for symbol, value in held.items():
        if (place := places.get(symbol)) is None or place.schema != value.schema:
            return "schema", symbol
        if place.shape == value.shape:
            continue
        if place.shape is None or value.shape is None or place.shape.shape != value.shape.shape:
            return "shape", symbol
        if not model_array_dtype_fits(value.shape.dtype, place.shape.dtype):
            return "dtype", symbol
    return None


def checkpoint_transfer(
    source: GraphSpec, destination: GraphSpec, components: ComponentRegistry,
) -> CheckpointTransfer | Misfit:
    """Match a checkpoint's values to a destination graph's, or the first owner whose values cannot be matched."""
    leaves = dict(graph_leaf_specs(destination))
    fresh: set[str] = set()
    sources = set()
    for path, node in graph_leaf_specs(source):
        sources.add(path)
        facts = component_model_facts(node, components)
        learned = facts is not None and any(value.kind == "parameter" for value in facts.values)
        target = leaves.get(path)
        if target is None:
            if is_generated_attachment_node(path[-1], node.type) and not learned:
                continue
            return Misfit((), f"{'.'.join(path)} is in the checkpoint and not in this Model.")
        if target.type == node.type and (
            target.revision == node.revision or None in (target.revision, node.revision)
        ) and (
            not learned or target.params == node.params or facts.is_fixed_configuration(target)
        ):
            continue
        before = _values(path[-1], node, components)
        if isinstance(before, BuildRefusal):
            return Misfit(path, before.reason)
        after = _values(path[-1], target, components)
        if isinstance(after, BuildRefusal):
            return Misfit(path, after.reason)
        if (misfit := _values_misfit(node, before, target, after)) is not None:
            kind, symbol = misfit
            if kind == "revision":
                return Misfit(path, f"{node.type} in the checkpoint, {target.type} here.")
            if kind == "schema":
                return Misfit(path, f"{symbol} is in the checkpoint and not in this component.")
            changed = sorted(
                field for field in node.params.keys() | target.params.keys()
                if node.params.get(field) != target.params.get(field)
            ) if target.type == node.type else ()
            return Misfit(path, "; ".join((
                f"{symbol} is {_shown(before[symbol].shape)} in the checkpoint and {_shown(after[symbol].shape)} here",
                *(
                    f"{field} is {json.dumps(node.params.get(field))} in the checkpoint and "
                    f"{json.dumps(target.params.get(field))} here"
                    for field in changed
                ),
            )) + ".")
        fresh.update(
            semantic_key("model", "value", path, symbol)
            for symbol in after.keys() - before.keys()
        )
    return CheckpointTransfer(frozenset(fresh), frozenset(leaves.keys() - sources))


@dataclass(frozen=True)
class NoPlace:
    """A component one of two graphs holds learned values for and the other cannot take or give them at.

    ``held`` says whether the values' own graph has it; otherwise the destination asks for values no source has."""

    path: tuple[str, ...]
    held: bool
    reason: Literal["absent", "type", "revision", "shape", "dtype"]


def is_learned_value(graph: GraphSpec, path: tuple[str, ...], field: str, components: ComponentRegistry) -> bool:
    """Whether ``field`` of the component at ``path`` states where a learned value of ``graph`` starts."""
    node = dict(graph_leaf_specs(graph)).get(path)
    if node is None or not may_hold_learned_values(node, components):
        return False
    shapes = learned_shapes(path[-1], node, components)
    return not isinstance(shapes, BuildRefusal) and field in shapes


def learned_values_place(source: GraphSpec, destination: GraphSpec, components: ComponentRegistry) -> NoPlace | None:
    """The first component whose learned values do not go from ``source`` to the same key of ``destination``: it needs
    the same type there, and to take every value as a restore verifies it. Nothing is matched by type, structure or
    label."""
    held, places = _learned(source, components), _learned(destination, components)
    leaves = dict(graph_leaf_specs(destination))
    for path, node in sorted(held.items()):
        if (target := leaves.get(path)) is None:
            return NoPlace(path, True, "absent")
        if target.type != node.type:
            return NoPlace(path, True, "type")
        before, after = (_values(path[-1], item, components) for item in (node, target))
        if isinstance(before, BuildRefusal) or isinstance(after, BuildRefusal):
            if before == after:
                continue
            return NoPlace(path, True, "shape")
        if misfit := _values_misfit(node, before, target, after):
            kind, _ = misfit
            return NoPlace(path, True, "shape" if kind == "schema" else kind)
        if after.keys() - before.keys():
            return NoPlace(path, True, "shape")
    if unheld := places.keys() - held.keys():
        return NoPlace(min(unheld), False, "absent")
    return None


def _learned(graph: GraphSpec, components: ComponentRegistry) -> dict[tuple[str, ...], ComponentSpec]:
    """The components of ``graph`` that hold learned values."""
    return {
        path: node for path, node in graph_leaf_specs(graph)
        if may_hold_learned_values(node, components) and learned_shapes(path[-1], node, components)
    }


def may_hold_learned_values(node: ComponentSpec, components: ComponentRegistry) -> bool:
    facts = component_model_facts(node, components)
    return facts is not None and not facts.is_fixed_configuration(node) and any(
        value.kind == "parameter" for value in facts.values
    )


def _values(name: str, node: ComponentSpec, components: ComponentRegistry) -> dict[str, _Value] | BuildRefusal:
    """The values a checkpoint of this owner holds, by name."""
    owner = model_owner_class(node, components)
    facts = None if owner is None else owner.model_facts
    if facts is None or facts.is_fixed_configuration(node):
        return {}
    shapes = learned_shapes(name, node, components) if any(value.kind == "parameter" for value in facts.values) else {}
    if isinstance(shapes, BuildRefusal):
        return shapes
    return {
        value.symbol: _Value(model_value_schema(owner, node.type, value), shapes.get(value.symbol))
        for value in facts.values if value.kind == "source" or value.symbol in shapes
    }


def _shown(shape: ValueShape | None) -> str:
    return "a scalar" if shape is None else f"{shape.dtype} {shape.shape}"
