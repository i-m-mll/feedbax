"""Resolve the qualified saved Evaluate diff against its authenticated source."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import TypeAdapter, ValidationError

from feedbax._frozen_json import FrozenObject
from feedbax._recent import Recent
from feedbax.compiler.evaluated_model import EvaluatedGraph, read_ports
from feedbax.contracts.base import validation_failures
from feedbax.contracts.identity import content_key, shared_by_content
from feedbax.contracts.expression_values import Problem
from feedbax.contracts.graph import ComponentSpec, GraphSpec, WireSpec
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.task_document import TaskSource, TaskDocument
from feedbax.contracts.model_attachment import is_trial_binding
from feedbax.contracts.model_document import ModelPorts
from feedbax.contracts.matrix_core import apply_override_patch_in_place
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.rollout import VariationEdits, authored_variation
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.model_values import (
    component_model_facts, is_finite_source_scalar, model_owner_problem, scalar_source_parameters,
)
from feedbax.contracts.rollout import CannotRun

if TYPE_CHECKING:
    from feedbax.component_registry import ComponentRegistry


_MANAGED_TASK = TypeAdapter(TaskSource)
_REPLACEMENTS: Recent[tuple, TaskSource] = Recent(256)
"""The Tasks that edits put in place of a subject's, by the edit's content, so that the rows and Models one edit reaches
share its Task."""


@dataclass(frozen=True)
class EvaluationVariant:
    """A source graph and Task with an Evaluate's variation applied: shared by every row that applies it, so read-only."""

    graph: GraphSpec
    task: TaskSource
    source_overrides: Mapping[str, float]
    edit_origins: Mapping[tuple[str, ...], str] = field(compare=False)
    ports: Mapping[str, ModelPorts] = field(default_factory=dict)
    """The port lists the variation states, by the dotted keys of the composites that hold them."""

    @property
    def evaluated(self) -> EvaluatedGraph:
        return EvaluatedGraph(graph=self.graph, ports=dict(self.ports))

    def task_refusal(self, problem: Problem) -> CannotRun:
        """Locate a failed trial pairing at the responsible Task edit when identifiable."""
        path = tuple(map(str, problem.path))
        at = (
            ("task", *path[1:]) if path[:1] in {("task",), ("python_task",)}
            else ("task", *path) if isinstance(self.task, TaskDocument) and path[:1] and path[0] in TaskDocument.model_fields
            else ()
        )
        edits = [
            target for target in self.edit_origins
            if len(target) > 1 and at and (target == at[:len(target)] or at == target[:len(at)])
        ]
        if edits:
            return CannotRun(self.edit_origins[max(edits, key=len)], problem.reason)
        if at or problem.path[:2] == ("model", "inputs"):
            task_edits = [origin for target, origin in self.edit_origins.items() if target[0] == "task"]
            if len(task_edits) == 1:
                return CannotRun(task_edits[0], problem.reason)
        return CannotRun(pointer(("inputs", "subject", *problem.path)), problem.reason)


def _edit_location(
    tokens: tuple[str, ...], wires: dict[tuple[str, ...], tuple[str, ...]],
    origins: dict[tuple[str, ...], str],
) -> str | None:
    if len(tokens) < 3:
        return None
    scope = 1
    while tokens[scope:scope + 1] == ("subgraphs",):
        scope += 2
    if tokens[scope:scope + 1] == ("wires",) and len(tokens) > scope + 1:
        index = tokens[scope + 1]
        wire_ids = wires.get(tokens[:scope], ())
        if index.isdigit() and int(index) < len(wire_ids):
            tokens = (*tokens[:scope + 1], wire_ids[int(index)], *tokens[scope + 2:])
    matches = {
        origin for target, origin in origins.items()
        if target[:len(tokens)] == tokens or tokens[:len(target)] == target
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _addressable_graph(graph: GraphSpec) -> dict:
    """The payload of ``graph`` with each graph's wires under their ids."""
    def bind(current: GraphSpec, raw: dict, path: tuple[str, ...]) -> None:
        wires = {wire.authored_id(): value for wire, value in zip(current.wires, raw["wires"], strict=True)}
        if len(wires) != len(current.wires):
            raise CannotRun(pointer(("inputs", "subject", *path, "wires")), "wire addresses are ambiguous")
        raw["wires"] = wires
        for name, child in (current.subgraphs or {}).items():
            if isinstance(child, GraphSpec):
                bind(child, raw["subgraphs"][name], (*path, "subgraphs", name))

    payload = graph.model_dump(mode="json")
    bind(graph, payload, ("graph",))
    return payload


def _list_wires(raw: dict, path: tuple[str, ...], wire_ids: dict[tuple[str, ...], tuple[str, ...]]) -> None:
    """Return each graph's wires to a list, recording the ids they were under."""
    if isinstance(wires := raw.get("wires"), dict):
        wire_ids[path] = tuple(wires)
        raw["wires"] = list(wires.values())
    for name, child in (raw.get("subgraphs") or {}).items():
        if isinstance(child, dict):
            _list_wires(child, (*path, "subgraphs", name), wire_ids)


def _wire_edit(payload: dict, parts: tuple[str, ...], patch: OverridePatch) -> OverridePatch:
    """``patch`` with the id its address gives a wire, whose stored form may leave it out."""
    owner, rest = _owner_graph(parts)
    if rest[:1] != ("wires",) or len(rest) < 2 or patch.op == "remove" and len(rest) == 2:
        return patch
    if len(rest) == 2:
        wire = WireSpec.model_validate(patch.value)
        if wire.id not in (None, rest[1]):
            raise ValueError("wire ID differs from the edited address")
        return patch.model_copy(update={"value": wire.model_copy(update={"id": rest[1]}).model_dump(mode="json")})
    raw = payload["graph"]
    for name in owner:
        raw = raw["subgraphs"][name]
    raw["wires"][rest[1]]["id"] = rest[1]
    return patch


def _owner_graph(parts: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The composites an address under ``graph`` goes through, and the rest of it."""
    scope = 1
    while parts[scope:scope + 1] == ("subgraphs",) and len(parts) > scope + 2:
        scope += 2
    return parts[2:scope:2], parts[scope:]


def _edited_component(graph: GraphSpec, parts: tuple[str, ...]) -> tuple[tuple[str, ...], ComponentSpec] | None:
    """The component of ``graph`` that an edit's address is at or under, with its path."""
    owner, rest = _owner_graph(parts)
    if rest[:1] != ("nodes",) or len(rest) < 2:
        return None
    for name in owner:
        child = (graph.subgraphs or {}).get(name)
        if not isinstance(child, GraphSpec):
            return None
        graph = child
    node = graph.nodes.get(rest[1])
    return None if node is None else ((*owner, rest[1]), node)


def validate_evaluation_source(graph: GraphSpec, components: ComponentRegistry) -> None:
    if problem := model_owner_problem(graph, "evaluate", components):
        raise CannotRun(pointer(("inputs", "subject", *problem.path)), problem.reason)


def _holds_learned_values(name: str, node: ComponentSpec, components: ComponentRegistry) -> bool:
    from feedbax.compiler.checkpoint_fit import learned_shapes, may_hold_learned_values

    return may_hold_learned_values(node, components) and bool(learned_shapes(name, node, components))


@shared_by_content(_REPLACEMENTS)
def _task_of(patch: OverridePatch) -> TaskSource:
    return _MANAGED_TASK.validate_python(patch.value)


def _replacement_task(patch, path):
    try:
        return _task_of(patch)
    except ValidationError as error:
        raise CannotRun(path, validation_failures(error)[0].message) from error


def _edit_task(task, patch, path, origins):
    parts = patch.path.split(".")
    if parts == ["task"] and patch.op == "replace":
        task = _replacement_task(patch, f"{path}/value")
        for target in tuple(origins):
            if target[0] == "task":
                del origins[target]
    elif len(parts) > 1 and (isinstance(task, TaskDocument) or len(parts) == 3 and parts[1] == "params"):
        selected = {"task": task.model_dump(mode="json")}
        apply_override_patch_in_place(selected, patch)
        task = type(task).model_validate(selected["task"])
    else:
        raise CannotRun(path, "expected an addressed task patch")
    origins[tuple(parts)] = path
    return task


def resolve_evaluation_task(
    task: TaskSource, patches: VariationEdits,
) -> TaskSource:
    """Apply the Task's part of a rollout variation independently of graph resolution."""
    origins = {}
    for path, patch in authored_variation(patches):
        if patch.path.split(".", 1)[0] == "task":
            try:
                task = _edit_task(task, patch, path, origins)
            except (ValueError, KeyError, OverflowError) as error:
                raise CannotRun(path, str(error)) from error
    return task


VARIANTS: Recent[tuple, EvaluationVariant] = Recent(256)
"""Variants by the content of their source graph, Task and variation, so that rows which apply one share its graph and
Task, and key them by identity."""


def resolve_evaluation_variant(
    graph: GraphSpec, task: TaskSource, patches: VariationEdits,
    *, components: ComponentRegistry,
) -> EvaluationVariant:
    """``graph`` and ``task`` with a variation applied, once for each distinct input."""
    key = (components, content_key(graph), content_key(task), content_key(patches))
    if (variant := VARIANTS.get(key)) is None:
        variant = _resolve_evaluation_variant(graph, task, patches, components=components)
        VARIANTS.put(key, variant)
    return variant


def _resolve_evaluation_variant(
    graph: GraphSpec, task: TaskSource, patches: VariationEdits,
    *, components: ComponentRegistry,
) -> EvaluationVariant:
    payload = {"graph": _addressable_graph(graph)}
    overrides: dict[str, float] = {}
    ports: dict[str, ModelPorts] = {}
    replacement = task
    edit_origins = {}
    for path, patch in authored_variation(patches):
        parts = tuple(patch.path.split("."))
        try:
            if parts[0] == "task":
                replacement = _edit_task(replacement, patch, path, edit_origins)
                continue
            if parts[0] != "graph" or len(parts) < 2:
                raise ValueError("expected an addressed model or task patch")
            owner, rest = _owner_graph(parts)
            if rest == ("ports",):
                ports[".".join(owner)] = read_ports(patch.value)
                edit_origins[parts] = path
                continue
            patch = _wire_edit(payload, parts, patch)
            changed = _edited_component(graph, parts)
            if changed is not None and len(parts) > 2 and parts[-2] == "params":
                owners, node = changed
                if patch.op == "add" and parts[-1] in node.params:
                    # Compilation materializes a default absent from the authored Model.
                    patch = patch.model_copy(update={"op": "replace"})
                facts = component_model_facts(node, components)
                if facts is not None and any(
                    value.kind == "source" and value.symbol == parts[-1] for value in facts.values
                ):
                    if is_finite_source_scalar(patch.value):
                        overrides[semantic_key("model", "value", owners, parts[-1])] = float(patch.value)
                    elif _holds_learned_values(owners[-1], node, components):
                        raise ValueError("A value kept beside learned values must be one finite number.")
            elif changed is not None and patch.op == "replace" and parts[-2:-1] == ("nodes",):
                owners, node = changed
                if _holds_learned_values(owners[-1], node, components):
                    # The component keeps its learned values, so what it is configured with is stated beside them.
                    target = ComponentSpec.model_validate(patch.value)
                    before = scalar_source_parameters(node, components)
                    overrides |= {
                        semantic_key("model", "value", owners, symbol): value
                        for symbol, value in scalar_source_parameters(target, components).items()
                        if before.get(symbol) != value
                    }
            apply_override_patch_in_place(payload, patch)
            edit_origins[parts] = path
        except (ValueError, KeyError, OverflowError) as error:
            raise CannotRun(path, str(error)) from error

    wire_ids = {}
    _list_wires(payload["graph"], ("graph",), wire_ids)

    def refused(tokens: tuple[str, ...], reason: str) -> CannotRun:
        return CannotRun(_edit_location(tokens, wire_ids, edit_origins) or "/inputs/subject" + pointer(tokens), reason)

    try:
        variant = GraphSpec.model_validate(payload["graph"])
    except ValidationError as error:
        failure = validation_failures(error)[0]
        raise refused(("graph", *map(str, failure.loc)), failure.message) from error
    if variant != graph and (problem := model_owner_problem(variant, "evaluated", components)):
        raise refused(problem.path, problem.reason)
    required = {name for name in variant.input_bindings.keys() - graph.input_bindings.keys() if is_trial_binding(name)}
    present = {signal.id for signal in replacement.signals} if isinstance(replacement, TaskDocument) else set()
    if required - present:
        raise CannotRun("/params/variation", "A generated intervention input has no bound Task signal.")
    return EvaluationVariant(variant, replacement, FrozenObject(overrides), FrozenObject(edit_origins), ports)
