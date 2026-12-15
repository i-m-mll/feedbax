"""The part of a Model that decides its interface: its structure, and its components' parameters without the real numbers.

A real number decides no port or name, and a shape or a delay's length that one decides is in the resolved prototypes and
delay layouts, which the part keeps. Where a real number stood, the part holds `REAL`, which no arithmetic or ordering
accepts, so work that is given only this part cannot compute with the number. Integers, text, flags and the lengths of
lists stay, because they decide port layouts.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import replace
from enum import Enum
from typing import Any, NewType

from pydantic import BaseModel

from feedbax._recent import Recent
from feedbax.compiler.resolution import GraphParameterResolution, prototype_key
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.identity import content_key, shared_by_content
from feedbax.contracts.model_document import CompositeComponent, GraphInterior, LeafComponent, ModelDocument


class _Elided(Enum):
    REAL = "a real number"


REAL = _Elided.REAL

InterfaceModel = NewType("InterfaceModel", ModelDocument)
InterfaceGraph = NewType("InterfaceGraph", GraphSpec)
InterfaceResolution = NewType("InterfaceResolution", GraphParameterResolution)

_PARTS: Recent[tuple, Any] = Recent(4096)
"""Components, nodes, Models and graphs without their real numbers, by content."""


def _without_reals(value: Any) -> Any:
    if isinstance(value, float):
        return REAL
    if isinstance(value, dict):
        return {name: _without_reals(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return (tuple if isinstance(value, tuple) else list)(map(_without_reals, value))
    return value


@shared_by_content(_PARTS)
def _leaf_part(component: LeafComponent) -> LeafComponent:
    return component.model_copy(update={"fields": _without_reals(component.fields)})


@shared_by_content(_PARTS)
def _node_part(node: ComponentSpec) -> ComponentSpec:
    return node.model_copy(update={"params": _without_reals(node.params)})


def _interior_part(interior: GraphInterior, graph: GraphSpec | None) -> GraphInterior:
    components = {}
    for name, component in interior.components.items():
        if isinstance(component, CompositeComponent):
            if isinstance(component.interior, GraphInterior):
                child = (graph.subgraphs or {}).get(name) if graph is not None else None
                if graph is None or isinstance(child, GraphSpec):
                    component = component.model_copy(update={"interior": _interior_part(component.interior, child)})
        elif graph is None or name in graph.nodes:
            component = _leaf_part(component)
        components[name] = component
    return interior.model_copy(update={"components": components})


def interface_model(model: ModelDocument, graph: GraphSpec | None = None) -> InterfaceModel:
    """``model`` without the real numbers of its causal components. Physical interiors stay whole.

    With the ``graph`` it was lowered to, a component the graph leaves out keeps its fields: its signals are resolved
    from them.
    """
    key = (interface_model, content_key(model), content_key(graph))
    if (part := _PARTS.get(key)) is None:
        part = InterfaceModel(model.model_copy(update={"interior": _interior_part(model.interior, graph)}))
        _PARTS.put(key, part)
    return part


@shared_by_content(_PARTS)
def interface_graph(graph: GraphSpec) -> InterfaceGraph:
    """``graph`` without the real numbers of its causal nodes' parameters. Physical subgraphs stay whole."""
    return InterfaceGraph(graph.model_copy(update={
        "nodes": {name: _node_part(node) for name, node in graph.nodes.items()},
        "subgraphs": {
            name: interface_graph(child) if isinstance(child, GraphSpec) else child
            for name, child in graph.subgraphs.items()
        } if graph.subgraphs is not None else None,
    }))


class _Configured(BaseModel):
    """Stands for a node's completed configuration, of which an interface reads only that there is one."""


_CONFIGURED = _Configured()


def interface_resolution(resolution: GraphParameterResolution) -> InterfaceResolution:
    """``resolution`` without the real numbers of its causal nodes' parameters."""
    return InterfaceResolution(replace(
        resolution, graph=interface_graph(resolution.graph),
        subgraphs={name: interface_resolution(child) for name, child in resolution.subgraphs.items()},
        node_configs=dict.fromkeys(resolution.node_configs, _CONFIGURED),
    ))


def interface_resolution_key(part: InterfaceResolution) -> Hashable:
    """A key equal for two parts exactly when they have the same content, errors apart."""
    return (
        content_key(part.graph), prototype_key(part.node_inputs), prototype_key(part.node_outputs),
        tuple(part.node_configs), tuple(part.delay_layouts.items()),
        tuple((name, interface_resolution_key(InterfaceResolution(child))) for name, child in part.subgraphs.items()),
    )
