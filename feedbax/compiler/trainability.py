"""Resolve which graph parameters the optimizer may update."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.component_registry import ComponentRegistry

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import equinox as eqx
import jax.tree as jt
from equinox.nn import StateIndex

from feedbax.component_registry.declarations import DeclaredComponent
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.model_values import ModelValue
from feedbax.runtime.graph import Graph, SelectedValues, TrainingMode


def _parameter_values(declaration: DeclaredComponent | None) -> dict[str, ModelValue]:
    facts = None if declaration is None or declaration.owner_class is None else declaration.owner_class.model_facts
    return {} if facts is None else {value.symbol: value for value in facts.values if value.kind == "parameter"}


def component_training_mode(
    node: ComponentSpec, declaration: DeclaredComponent | None, interior: object,
) -> TrainingMode:
    """Resolve the authored override before defaulting to the owner's declaration."""
    explicit = node.params.get("trainable") if declaration is not None else None
    if explicit is False:
        return "frozen"
    if isinstance(explicit, list | tuple):
        values = _parameter_values(declaration)
        if isinstance(interior, GraphSpec) or not explicit or not set(explicit) <= values.keys():
            raise ValueError(f"{node.type} cannot train only {list(explicit)!r}")
        return SelectedValues(tuple(values[name] for name in explicit))
    if isinstance(interior, GraphSpec):
        return "interior"
    if explicit is True or (declaration is not None and declaration.trainable_by_default):
        return "parameters"
    return "frozen"


def trainable_selection_problem(name: str, node: ComponentSpec, components: ComponentRegistry) -> str | None:
    """Why a component cannot train only the Model values its ``trainable`` lists, or None."""
    from feedbax.compiler.checkpoint_fit import BuildRefusal, learned_shapes

    selection: Sequence[object] = node.params["trainable"]
    declaration = components.get(node.type)
    values = _parameter_values(declaration)
    if declaration is None or declaration.is_composite or not values:
        return "This component has no values to choose from: write true or false"
    if not selection:
        return "List at least one value, or write false"
    allowed = ", ".join(values)
    for index, value in enumerate(selection):
        if value in selection[:index]:
            return f"{value} is listed more than once"
        if not isinstance(value, str) or value not in values:
            return f"{value} is not a value of this component. Choose from {allowed}"
    shapes = learned_shapes(name, node, components)
    if isinstance(shapes, BuildRefusal):
        return None
    if absent := [value for value in selection if value not in shapes]:
        present = ", ".join(value for value in values if value in shapes)
        return f"{absent[0]} is not part of this configuration. Choose from {present}"
    return None


def _selected_mask(component: Any, selection: SelectedValues) -> Any:
    fields = {tuple(value.field.split(".")): value.symbol for value in selection.values}
    leaves, structure = jt.flatten_with_path(component, is_leaf=lambda value: isinstance(value, StateIndex))
    matched: set[tuple[str, ...]] = set()
    mask = []
    for path, leaf in leaves:
        names = tuple(getattr(key, "name", None) for key in path)
        owner = next((field for field in fields if names[:len(field)] == field), None)
        selected = owner is not None and eqx.is_inexact_array(leaf)
        if selected:
            matched.add(owner)
        mask.append(selected)
    if missing := [fields[field] for field in fields if field not in matched]:
        raise ValueError(f"{type(component).__name__} has no trainable array for {missing!r}")
    return structure.unflatten(mask)


def _graph_trainability[T](
    graph: Graph, root: T, components: Callable[[Graph, T], Iterable[tuple[str, TrainingMode, T]]],
) -> tuple[tuple[str, ...], Any]:
    trainable_paths: list[str] = []

    def graph_filter(runtime: Graph, source: T, path: tuple[str, ...]) -> Any:
        node_filters = dict.fromkeys(runtime.nodes, False)
        for node_id, mode, child_source in components(runtime, source):
            if mode == "frozen":
                continue
            component = runtime.nodes[node_id]
            node_path = (*path, node_id)
            if mode == "interior":
                if not isinstance(component, Graph):
                    raise TypeError(f"Expected a runtime graph at {'.'.join(node_path)!r}")
                node_filters[node_id] = graph_filter(component, child_source, node_path)
                continue
            if isinstance(mode, SelectedValues):
                node_filters[node_id] = _selected_mask(component, mode)
                trainable_paths.extend(".".join((*node_path, value.symbol)) for value in mode.values)
                continue
            leaves, structure = jt.flatten(component, is_leaf=lambda value: isinstance(value, StateIndex))
            mask = [eqx.is_inexact_array(leaf) for leaf in leaves]
            if any(mask):
                node_filters[node_id] = structure.unflatten(mask)
                trainable_paths.append(".".join(node_path))

        # Equinox accepts mask prefixes, so unselected node subtrees share one False.
        return jt.map(
            lambda value: node_filters if value is runtime.nodes else False,
            runtime,
            is_leaf=lambda value: value is runtime.nodes,
        )

    filter_spec = graph_filter(graph, root, ())
    return tuple(trainable_paths), filter_spec


def model_trainability(graph: Graph) -> tuple[tuple[str, ...], Any]:
    """Select trainable parameters of an already realized, registered graph.

    The paths name each fully trained component by its occurrence and each selected Model value by its
    component's occurrence and the value's name.
    """
    def components(runtime: Graph, _source: None):
        for name, binding in runtime.component_bindings.items():
            yield name, binding.training_mode, None

    return _graph_trainability(graph, None, components)


def compile_trainability(graph_spec: GraphSpec, graph: Graph, registry: ComponentRegistry) -> tuple[tuple[str, ...], Any]:
    """Select trainable parameters against an explicit specification for a programmatic graph."""
    def components(runtime: Graph, spec: GraphSpec):
        subgraphs = spec.subgraphs or {}
        for name, node in spec.nodes.items():
            interior = subgraphs.get(name)
            binding = runtime.component_bindings.get(name)
            mode = (binding.training_mode if binding is not None else
                    component_training_mode(node, registry.get(node.type), interior))
            yield name, mode, interior

    return _graph_trainability(graph, graph_spec, components)
