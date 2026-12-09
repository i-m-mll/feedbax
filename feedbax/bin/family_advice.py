"""Find authored siblings that one rule could state: document members sharing a shape after abstracting
expression literals, and steps that differ in one place."""

import json
from collections.abc import Hashable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python

from feedbax.contracts.expression_values import LiteralValue, UnresolvedValue
from feedbax.contracts.member_family import StoredFamilyMember
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, StoredObjectiveDocument
from feedbax.contracts.project import (
    BasedDocument, OrderDocumentMembers, Project, RootDocument, Step, json_pointer_parts, step_set_fields,
)
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document, compose_step
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.project_sweep import input_target
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID, SetDocument
from feedbax.contracts.store_check import UnrolledFamilyAdvice
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID, StoredTaskDocument


_COLLECTIONS = {
    STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID: (StoredObjectiveDocument, "terms", "Objective terms"),
    SET_DOCUMENT_SCHEMA_ID: (SetDocument, "entries", "Set entries"),
    STORED_TASK_DOCUMENT_SCHEMA_ID: (StoredTaskDocument, "validation_trials", "validation trials"),
}


class _DraftMember(ValueError):
    pass


def _shape(value: object) -> Hashable:
    if isinstance(value, UnresolvedValue):
        raise _DraftMember()
    if isinstance(value, LiteralValue):
        return LiteralValue, type(value.value), value.unit
    if isinstance(value, BaseModel):
        return type(value), tuple((name, _shape(getattr(value, name))) for name in type(value).model_fields)
    if isinstance(value, dict):
        return dict, tuple((key, _shape(child)) for key, child in value.items())
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_shape(child) for child in value)
    assert isinstance(value, Hashable)
    return type(value), value


def _groups(members: Mapping[str, StoredFamilyMember]) -> tuple[tuple[str, ...], ...]:
    groups: dict[Hashable, list[str]] = {}
    for key, member in members.items():
        if member.over is not None:
            continue
        try:
            shape = tuple(
                (name, _shape(getattr(member, name)))
                for name in type(member).model_fields if name not in {"over", "combination", "label"}
            )
        except _DraftMember:
            continue
        groups.setdefault(shape, []).append(key)
    return tuple(tuple(keys) for keys in groups.values() if len(keys) > 1)


def _local_writes(document: BasedDocument, collection: str) -> dict[str | None, str]:
    """Locate a difference that wrote the collection or one of its members."""
    paths: dict[str | None, str] = {}
    for path, change in document.differences.items():
        parts = json_pointer_parts(path)
        if parts[:1] == (collection,) and not isinstance(change, OrderDocumentMembers):
            member = parts[1] if len(parts) > 1 else None
            paths.setdefault(member, pointer(("differences", path)))
    return paths


def unrolled_family_advice(project: Project) -> tuple[UnrolledFamilyAdvice, ...]:
    advice = []
    for name, document in project.documents.items():
        if (entry := _COLLECTIONS.get(document.schema_id)) is None:
            continue
        schema, collection, plural = entry
        if isinstance(document, BasedDocument):
            local = _local_writes(document, collection)
            if not local:
                continue
            composed = compose_document(project.documents.get, name)
        else:
            local = {None: pointer(("payload", collection))}
            composed = document
        if not isinstance(composed, RootDocument):
            continue
        try:
            members = getattr(schema.model_validate(composed.payload), collection)
        except ValidationError:
            continue
        for group in _groups(members):
            path = local.get(None) or next((local[key] for key in group if key in local), None)
            if path is None:
                continue
            count = len(group)
            advice.append(UnrolledFamilyAdvice(
                code="unrolled_member_family", address=f"documents/{name}.json", path=path, members=group, count=count,
                detail=f"{count} {plural} share an expression and structure. Consider one family for {', '.join(group)}.",
            ))
    return tuple(advice)



type _Unit = tuple[str, ...]
type _Shape = dict[_Unit, str]


def _binding_unit(path: _Unit) -> bool:
    """Whether ``path`` is an input binding: a step's own, or the value of a sweep patch that sets one."""
    return path[:1] == ("inputs",) and len(path) == 2 or (
        len(path) >= 2 and path[-1] == "value" and input_target(path[-2]) is not None
    )


def _units(value: object, path: _Unit = ()) -> _Shape:
    """Split a step into the places it can differ: each input binding whole, and each leaf of everything else."""
    if _binding_unit(path) or not isinstance(value, (dict, list)) or not value:
        return {path: json.dumps(value, sort_keys=True, ensure_ascii=False)}
    items = value.items() if isinstance(value, dict) else enumerate(value)
    return {unit: text for key, child in items for unit, text in _units(child, (*path, str(key))).items()}


def _composed_shapes(project: Project) -> dict[str, _Shape]:
    """Each step as its base composition leaves it, without what only names or places it."""
    shapes = {}
    for name, step in project.steps.items():
        template = compose_step(project, name)
        if isinstance(template, ProjectDiagnostic):
            continue
        try:
            payload = template.authored_payload()
        except ValueError:
            continue
        shapes[name] = _units(to_jsonable_python({
            "kind": step.kind, "base": payload, "sweep": template.sweep, "requires": template.requires,
            "set_fields": step_set_fields(project.steps, name), "inputs": dict(template.inputs),
        }, exclude_none=True))
    return shapes


@dataclass(frozen=True)
class _SiblingSteps:
    unit: _Unit
    members: tuple[str, ...]
    values: tuple[str | None, ...]
    following: tuple[str, ...]


def _sibling_groups(project: Project, shapes: dict[str, _Shape]) -> list[_SiblingSteps]:
    """Group steps of one kind that differ in one unit. An input reading a step of another such group, chosen by the
    same value, follows that unit and is no second difference; groups are found again until none is new."""
    found: dict[tuple[_Unit, tuple[str, ...]], _SiblingSteps] = {}
    whole = {name: frozenset(shape.items()) for name, shape in shapes.items()}
    readers = {
        name: tuple(
            (unit, text, read) for unit, text in shape.items()
            if _binding_unit(unit) and isinstance(read := json.loads(text), dict) and "step" in read
        )
        for name, shape in shapes.items()
    }
    while True:
        varies = {name: group.values[i] for group in found.values() for i, name in enumerate(group.members)}
        new = False
        for kind in dict.fromkeys(project.steps[name].kind for name in shapes):
            names = [name for name in shapes if project.steps[name].kind == kind]
            for unit in dict.fromkeys(unit for name in names for unit in shapes[name]):
                groups: dict[frozenset[tuple[_Unit, str]], list[str]] = {}
                follows: dict[str, set[_Unit]] = {}
                for name in names:
                    own = shapes[name].get(unit)
                    rest = whole[name] - {(unit, own)}
                    if own is not None:
                        for other, text, read in readers[name]:
                            if other != unit and varies.get(read["step"]) == own:
                                rest = rest - {(other, text)} | {(other, json.dumps({**read, "step": None}, sort_keys=True))}
                                follows.setdefault(name, set()).add(other)
                    groups.setdefault(rest, []).append(name)
                for group in groups.values():
                    values = tuple(shapes[name].get(unit) for name in group)
                    key = (unit, tuple(group))
                    if len(group) < 2 or len(set(values)) < 2 or key in found:
                        continue
                    following = tuple(sorted({"/".join(u[1:]) for name in group for u in follows.get(name, ())}))
                    found[key] = _SiblingSteps(unit, tuple(group), values, following)
                    new = True
        if not new:
            return list(found.values())


def _authored_pointer(step: Step, unit: _Unit) -> str | None:
    """Locate a unit in the step's own file, where the step writes it rather than inherits it."""
    parts = ("base", "inline", *unit[1:]) if unit[0] == "base" else unit
    value: object = step.model_dump(mode="json")
    for part in parts:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return pointer(parts)


def _describe(project: Project, text: str | None) -> str:
    if text is None:
        return "default"
    value = json.loads(text)
    if isinstance(value, dict) and (step := project.steps.get(value.get("step"))) is not None:
        return step.label
    if isinstance(value, dict) and isinstance(source := value.get("source", value), dict) and "document" in source:
        return str(source["document"])
    return text


def sibling_step_advice(project: Project) -> tuple[UnrolledFamilyAdvice, ...]:
    """Steps of one kind that differ in exactly one input or one field: one step across runs could replace them."""
    advice = []
    for group in _sibling_groups(project, _composed_shapes(project)):
        unit, kind = group.unit, project.steps[group.members[0]].kind
        owner, path = next(
            ((name, path) for name in group.members if (path := _authored_pointer(project.steps[name], unit)) is not None),
            (group.members[0], ""),
        )
        where = f"input {unit[1]}" if unit[0] == "inputs" else ".".join(unit[1:] if unit[0] == "base" else unit)
        if group.following:
            where += f", which {' and '.join(f'input {name}' for name in group.following)} follows"
        listed = ", ".join(
            f"{project.steps[name].label} ({_describe(project, value)})" for name, value in zip(group.members, group.values)
        )
        advice.append(UnrolledFamilyAdvice(
            code="sibling_steps", address=f"steps/{owner}.json", path=path,
            members=group.members, count=len(group.members),
            detail=f"{len(group.members)} {kind} steps differ only in {where}: {listed}. Consider one step across runs.",
        ))
    return tuple(advice)


def _stated(shape: _Shape) -> tuple[dict[str, set[str]], set[str]]:
    """What a producer step states: each binding by its role, wherever it is written, and each other value."""
    bindings: dict[str, set[str]] = {}
    values: set[str] = set()
    for unit, text in shape.items():
        if not _binding_unit(unit):
            values.add(text)
            continue
        role = unit[1] if unit[0] == "inputs" else input_target(unit[-2])
        read = json.loads(text)
        for item in read if isinstance(read, list) else (read,):
            bindings.setdefault(str(role), set()).add(json.dumps(item, sort_keys=True, ensure_ascii=False))
    return bindings, values


def followable_step_advice(project: Project) -> tuple[UnrolledFamilyAdvice, ...]:
    """Steps of one kind that read different runs of one step, chosen by the input's Runs rule, and differ otherwise
    only in inputs and values that step itself states: one step across its runs could follow them."""
    shapes = _composed_shapes(project)
    advice = []
    for kind in dict.fromkeys(project.steps[name].kind for name in shapes):
        names = [name for name in shapes if project.steps[name].kind == kind]
        roles = dict.fromkeys(unit[1] for name in names for unit in shapes[name] if unit[:1] == ("inputs",) and len(unit) == 2)
        for role in roles:
            unit = ("inputs", role)
            groups: dict[str, list[str]] = {}
            for name in names:
                read = json.loads(shapes[name][unit]) if unit in shapes[name] else None
                if isinstance(read, dict) and isinstance(read.get("step"), str):
                    groups.setdefault(json.dumps({**read, "where": None}, sort_keys=True), []).append(name)
            for group in groups.values():
                source = json.loads(shapes[group[0]][unit])["step"]
                if len(group) < 2 or source not in shapes or len({shapes[name][unit] for name in group}) < 2:
                    continue
                bindings, values = _stated(shapes[source])
                differing = [
                    other for other in dict.fromkeys(u for name in group for u in shapes[name])
                    if other != unit and len({shapes[name].get(other) for name in group}) > 1
                ]
                followed: list[str] = []
                for other in differing:
                    texts = [shapes[name].get(other) for name in group]
                    if _binding_unit(other) and other[0] == "inputs":
                        stated = bindings.get(other[1], set())
                        if all(text is not None and json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False)
                               in stated for text in texts):
                            followed.append(f"input {other[1]}")
                            continue
                    elif all(text is not None and text in values for text in texts) and other[0] == "base":
                        followed.append(".".join(other[1:]))
                        continue
                    break
                else:
                    if not followed:
                        continue
                    label = project.steps[source].label
                    listed = ", ".join(project.steps[name].label for name in group)
                    advice.append(UnrolledFamilyAdvice(
                        code="followable_steps", address=f"steps/{group[0]}.json",
                        path=_authored_pointer(project.steps[group[0]], unit) or "",
                        members=tuple(group), count=len(group),
                        detail=(
                            f"{len(group)} {kind} steps read different runs of {label} at input {role} and differ "
                            f"otherwise only in {' and '.join(followed)}, which {label}'s runs state: {listed}. "
                            f"Consider one step across {label}'s runs that follows them from input {role}."
                        ),
                    ))
    return tuple(advice)
