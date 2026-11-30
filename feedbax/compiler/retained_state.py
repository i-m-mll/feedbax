"""Project retained Model state from the graph's resolved owner declarations."""

from operator import attrgetter

import jax.numpy as jnp

from feedbax.compiler.resolution import GraphParameterResolution
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.model_delay import ModelDelayCarry
from feedbax.contracts.model_values import component_model_facts
from feedbax.contracts.retained_state import RetainedStateField, RetainedStateLayout, delay_state_field, owner_state_field


def resolve_retained_state_fields(
    resolution: GraphParameterResolution, components: ComponentRegistry,
) -> RetainedStateLayout:
    """Read fields with declared array prototypes at every qualified Model occurrence."""
    fields: list[RetainedStateField] = []
    opaque_owners: list[tuple[str, ...]] = []

    def visit(current: GraphParameterResolution, scope: tuple[str, ...]) -> None:
        for name, node in current.graph.nodes.items():
            owner = (*scope, name)
            if (child := current.subgraphs.get(name)) is not None:
                visit(child, owner)
                continue
            facts = component_model_facts(node, components)
            if facts is None or not facts.has_state(node):
                continue
            for declaration in facts.states or ():
                # An opaque storage subtree declares its leaves only when the owner is realized.
                if declaration.subtree:
                    if owner not in opaque_owners:
                        opaque_owners.append(owner)
                    continue
                port, *path = declaration.prototype
                prototype = current.node_outputs.get((name, port))
                sample = attrgetter(".".join(path))(prototype) if path else prototype
                fields.append(owner_state_field(
                    owner, declaration, sample.shape, floating=jnp.issubdtype(sample.dtype, jnp.floating),
                ))
        for wire in current.graph.wires:
            if (layout := current.delay_layouts.get((wire.target_node, wire.target_port))) is None:
                continue
            delay = ModelDelayCarry.model_validate(wire.recurrent_initializer)
            fields.extend(
                delay_state_field(scope, delay, leaf.path, leaf.shape, jnp.issubdtype(leaf.dtype, jnp.floating))
                for leaf in layout.leaves
            )

    visit(resolution, ())
    return RetainedStateLayout(tuple(fields), tuple(opaque_owners))
