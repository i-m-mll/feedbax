"""Find authored siblings that one rule could state: document members sharing a shape after abstracting
expression literals, steps that differ in one place, and steps that stand for a producer's runs."""

import json
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python

from feedbax.contracts.expression_values import LiteralValue, UnresolvedValue
from feedbax.contracts.member_family import StoredFamilyMember
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, StoredObjectiveDocument
from feedbax.contracts.project import (
    BasedDocument, OrderDocumentMembers, Project, RootDocument, Step, json_pointer_parts, step_set_fields, step_text,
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
        len(path) >= 2 and path[-1] == "value" and (target := input_target(path[-2])) is not None
        and target.member is None
    )


def _units(value: object, path: _Unit = ()) -> _Shape:
    """Split a step into the places it can differ: each input binding whole, and each leaf of everything else."""
    if _binding_unit(path) or not isinstance(value, (dict, list)) or not value:
        return {path: _canonical(value)}
    items = value.items() if isinstance(value, dict) else enumerate(value)
    return {unit: text for key, child in items for unit, text in _units(child, (*path, str(key))).items()}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class _StepShape:
    """A step as its base composition leaves it, without what only names or places it, read two ways."""

    kind: str
    units: _Shape
    """Every unit, the sweep with its defaults and labels: what sibling steps differ in."""
    authored: _Shape
    """The sweep without defaults or labels: what one followed step would have to state."""
    axes: Mapping[str, frozenset[str]]
    """The value keys of each axis with authored values, including values that carry only a label."""


def _step_shapes(project: Project) -> dict[str, _StepShape]:
    shapes = {}
    for name, step in project.steps.items():
        template = compose_step(project, name)
        if isinstance(template, ProjectDiagnostic):
            continue
        try:
            payload = template.authored_payload()
        except ValueError:
            continue
        common = _units(to_jsonable_python({
            "kind": step.kind, "base": payload, "requires": template.requires,
            "set_fields": step_set_fields(project.steps, name), "inputs": dict(template.inputs),
        }, exclude_none=True))
        units, authored, axes = dict(common), dict(common), {}
        if template.sweep is not None:
            units |= _units(to_jsonable_python(template.sweep, exclude_none=True), ("sweep",))
            sweep = _units(template.sweep.model_dump(mode="json", exclude_none=True, exclude_defaults=True), ("sweep",))
            authored |= {unit: text for unit, text in sweep.items() if unit[-1] != "label"}
            keys: dict[str, set[str]] = {}
            for unit in sweep:
                if unit[:2] == ("sweep", "axes") and len(unit) > 4 and unit[3] == "values":
                    keys.setdefault(unit[2], set()).add(unit[4])
            axes = {axis: frozenset(values) for axis, values in keys.items()}
        shapes[name] = _StepShape(step.kind, units, authored, axes)
    return shapes


@dataclass(frozen=True)
class _SiblingSteps:
    unit: _Unit
    members: tuple[str, ...]
    values: tuple[str | None, ...]
    following: tuple[str, ...]


def _sibling_groups(shapes: Mapping[str, _StepShape]) -> list[_SiblingSteps]:
    """Group steps of one kind that differ in one unit. An input reading a step of another such group, chosen by the
    same value, follows that unit and is no second difference; groups are found again until none is new."""
    found: dict[tuple[_Unit, tuple[str, ...]], _SiblingSteps] = {}
    units = {name: shape.units for name, shape in shapes.items()}
    whole = {name: frozenset(shape.items()) for name, shape in units.items()}
    readers = {
        name: tuple(
            (unit, text, read) for unit, text in shape.items()
            if _binding_unit(unit) and isinstance(read := json.loads(text), dict) and "step" in read
        )
        for name, shape in units.items()
    }
    while True:
        varies = {name: group.values[i] for group in found.values() for i, name in enumerate(group.members)}
        new = False
        for kind in dict.fromkeys(shape.kind for shape in shapes.values()):
            names = [name for name, shape in shapes.items() if shape.kind == kind]
            for unit in dict.fromkeys(unit for name in names for unit in units[name]):
                groups: dict[frozenset[tuple[_Unit, str]], list[str]] = {}
                follows: dict[str, set[_Unit]] = {}
                for name in names:
                    own = units[name].get(unit)
                    rest = whole[name] - {(unit, own)}
                    if own is not None:
                        for other, text, read in readers[name]:
                            if other != unit and varies.get(read["step"]) == own:
                                rest = rest - {(other, text)} | {(other, _canonical({**read, "step": None}))}
                                follows.setdefault(name, set()).add(other)
                    groups.setdefault(rest, []).append(name)
                for group in groups.values():
                    values = tuple(units[name].get(unit) for name in group)
                    key = (unit, tuple(group))
                    if len(group) < 2 or len(set(values)) < 2 or key in found:
                        continue
                    following = tuple(sorted({"/".join(u[1:]) for name in group for u in follows.get(name, ())}))
                    found[key] = _SiblingSteps(unit, tuple(group), values, following)
                    new = True
        if not new:
            return list(found.values())


def _site(unit: _Unit) -> _Unit | None:
    """The payload path a unit writes: a base path, or a sweep patch's target followed by the path inside its value."""
    if unit[0] == "base":
        return unit[1:]
    if "patches" in unit:
        at = unit.index("patches")
        if at + 1 >= len(unit):
            return None
        rest = unit[at + 2:]
        return (*unit[at + 1].split("."), *(rest[1:] if rest[:1] == ("value",) else ()))
    return None


def _names(site: _Unit) -> tuple[str, ...]:
    return tuple(part for part in site if not part.isdigit())


def _items(text: str) -> tuple[str, ...]:
    read = json.loads(text)
    return tuple(_canonical(item) for item in (read if isinstance(read, list) else (read,)))


@dataclass(frozen=True)
class _Statement:
    """What a producer step states, by step rather than by row."""

    bindings: frozenset[str]
    values: frozenset[tuple[str, str]]
    """Each value with a site, by the site's last name."""
    names: frozenset[str]
    """Every name of every site."""


def _statement(shape: _Shape) -> _Statement:
    bindings: set[str] = set()
    values: set[tuple[str, str]] = set()
    names: set[str] = set()
    for unit, text in shape.items():
        if _binding_unit(unit):
            bindings.update(_items(text))
        elif (site := _site(unit)) is not None and (named := _names(site)):
            values.add((named[-1], text))
            names.update(named)
    return _Statement(frozenset(bindings), frozenset(values), frozenset(names))


type _Anchor = tuple[Literal["read", "definition"], str]


@dataclass(frozen=True)
class _Following:
    """Why two steps are one followable family: whose runs they stand for, and what they differ in besides."""

    anchor: _Anchor
    producers: tuple[str, ...]
    followed: tuple[_Unit, ...]
    residual: _Unit | None


@dataclass
class _Relation:
    shapes: Mapping[str, _StepShape]
    statements: dict[str, _Statement]
    axis_owners: Mapping[str, frozenset[tuple[str, str]]]
    """Each axis value key, by the steps and axes that have it."""

    def stated(self, name: str) -> _Statement:
        if (statement := self.statements.get(name)) is None:
            statement = self.statements[name] = _statement(self.shapes[name].authored)
        return statement

    def classify(self, unit: _Unit, texts: tuple[str | None, str | None], producers: tuple[str, str],
                 axis: str | None) -> Literal["free", "followed", "residual", "unrelated"]:
        """Judge one differing unit against each member's own producer; a unit no sweep or producer states leaves the
        steps unrelated."""
        sweep = unit[0] == "sweep"
        defining = axis is not None and unit[:4] == ("sweep", "axes", axis, "values")
        if sweep and unit[1] == "exceptions" and len(unit) > 3 and unit[3] == "where" or defining and len(unit) == 5:
            return "free"
        if sweep and not (unit[1] == "exceptions" or defining):
            return "unrelated"
        if _binding_unit(unit):
            def bound(text: str | None, producer: str) -> bool:
                if text is None:
                    return sweep
                return set(_items(text)) <= self.stated(producer).bindings
            return "followed" if all(map(bound, texts, producers)) else "residual"
        if (site := _site(unit)) is None or not (named := _names(site)):
            return "unrelated"

        def stated(text: str | None, producer: str) -> bool:
            if text is None:
                return len(named) > 1 and named[-2] in self.stated(producer).names
            return (named[-1], text) in self.stated(producer).values
        return "followed" if all(map(stated, texts, producers)) else "residual"

    def judge(self, units: list[_Unit], a: str, b: str, producers: tuple[str, str], anchor: _Anchor,
              skip: _Unit | None = None) -> _Following | None:
        axis = anchor[1] if anchor[0] == "definition" else None
        followed: list[_Unit] = []
        residual: list[_Unit] = []
        for unit in units:
            if unit == skip:
                continue
            texts = (self.shapes[a].authored.get(unit), self.shapes[b].authored.get(unit))
            match self.classify(unit, texts, producers, axis):
                case "followed":
                    followed.append(unit)
                case "residual":
                    residual.append(unit)
                    if len(residual) > 1:
                        return None
                case "unrelated":
                    return None
        if not followed:
            return None
        return _Following(anchor, tuple(dict.fromkeys(producers)), tuple(followed), residual[0] if residual else None)


def _step_read(text: str | None) -> dict | None:
    if text is None:
        return None
    read = json.loads(text)
    return read if isinstance(read, dict) and isinstance(read.get("step"), str) else None


def _without_choice(read: dict) -> str:
    return _canonical({key: value for key, value in read.items() if key not in ("step", "where")})


def _related(relation: _Relation, a: str, b: str) -> _Following | None:
    """Whether two steps of one kind share an anchor on a producer's runs and differ otherwise only in what each one's
    producer states, plus at most one difference that a sweep can state."""
    shapes = relation.shapes
    left, right = shapes[a].authored, shapes[b].authored
    units = list(dict.fromkeys(unit for unit, _ in left.items() ^ right.items()))
    if len(units) < 2:
        return None
    for anchor in units:
        if anchor[0] != "inputs" or len(anchor) != 2:
            continue
        reads = _step_read(left.get(anchor)), _step_read(right.get(anchor))
        if None in reads or _without_choice(reads[0]) != _without_choice(reads[1]):
            continue
        producers = reads[0]["step"], reads[1]["step"]
        if not all(producer in shapes for producer in producers):
            continue
        if (found := relation.judge(units, a, b, producers, ("read", anchor[1]), anchor)) is not None:
            return found
    for axis in shapes[a].axes.keys() & shapes[b].axes.keys():
        keys = shapes[a].axes[axis], shapes[b].axes[axis]
        if keys[0] & keys[1]:
            continue
        owners = frozenset.intersection(*(relation.axis_owners[key] for key in keys[0] | keys[1]))
        for producer, _ in sorted(owner for owner in owners if owner[0] not in (a, b)):
            if (found := relation.judge(units, a, b, (producer, producer), ("definition", axis))) is not None:
                return found
    return None


def _components(edges: Iterable[tuple[str, str]], order: Mapping[str, int]) -> list[tuple[str, ...]]:
    parent: dict[str, str] = {}

    def root(name: str) -> str:
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for a, b in edges:
        parent[root(a)] = root(b)
    groups: dict[str, list[str]] = {}
    for name in parent:
        groups.setdefault(root(name), []).append(name)
    return sorted((tuple(sorted(group, key=order.__getitem__)) for group in groups.values()), key=lambda g: order[g[0]])


def _followable_pairs(shapes: Mapping[str, _StepShape], siblings: list[_SiblingSteps]) -> dict[tuple[str, str], _Following]:
    """Compare only steps that could share an anchor: those reading a step through one input alike apart from the
    runs it chooses, and those with an axis of one name whose values they author."""
    buckets: dict[tuple[str, ...], list[str]] = {}
    axis_owners: dict[str, set[tuple[str, str]]] = {}
    for name, shape in shapes.items():
        for unit, text in shape.authored.items():
            if unit[0] == "inputs" and len(unit) == 2 and (read := _step_read(text)) is not None:
                buckets.setdefault((shape.kind, "input", unit[1], _without_choice(read)), []).append(name)
        for axis, keys in shape.axes.items():
            buckets.setdefault((shape.kind, "axis", axis), []).append(name)
            for key in keys:
                axis_owners.setdefault(key, set()).add((name, axis))
    groups: dict[str, set[int]] = {}
    for index, group in enumerate(siblings):
        for name in group.members:
            groups.setdefault(name, set()).add(index)
    relation = _Relation(shapes, {}, {key: frozenset(owners) for key, owners in axis_owners.items()})
    pairs: dict[tuple[str, str], _Following] = {}
    compared: set[tuple[str, str]] = set()
    for bucket in buckets.values():
        for a, b in combinations(bucket, 2):
            if (a, b) in compared or groups.get(a, set()) & groups.get(b, set()):
                continue
            compared.add((a, b))
            if (found := _related(relation, a, b)) is not None:
                pairs[a, b] = found
    return pairs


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


def _located(project: Project, members: Iterable[str], unit: _Unit) -> tuple[str, str]:
    members = tuple(members)
    return next(
        ((name, path) for name in members if (path := _authored_pointer(project.steps[name], unit)) is not None),
        (members[0], ""),
    )


def _name(project: Project, key: str) -> str:
    step = project.steps[key]
    return step_text(step.group, step.label)


def _describe(project: Project, text: str | None) -> str:
    if text is None:
        return "default"
    value = json.loads(text)
    if isinstance(value, dict) and (step := project.steps.get(value.get("step"))) is not None:
        return step_text(step.group, step.label)
    if isinstance(value, dict) and isinstance(source := value.get("source", value), dict) and "document" in source:
        return str(source["document"])
    return text


def _sibling_place(group: _SiblingSteps) -> str:
    unit = group.unit
    where = f"input {unit[1]}" if unit[0] == "inputs" else ".".join(unit[1:] if unit[0] == "base" else unit)
    if group.following:
        where += f", which {' and '.join(f'input {name}' for name in group.following)} follows"
    return where


def _sibling_advice(project: Project, groups: list[_SiblingSteps], order: Mapping[str, int]) -> UnrolledFamilyAdvice:
    kind = project.steps[groups[0].members[0]].kind
    owner, path = _located(project, groups[0].members, groups[0].unit)
    if len(groups) == 1:
        (group,) = groups
        members = group.members
        listed = ", ".join(
            f"{_name(project, name)} ({_describe(project, value)})" for name, value in zip(group.members, group.values)
        )
        places = _sibling_place(group)
    else:
        members = tuple(sorted({name for group in groups for name in group.members}, key=order.__getitem__))
        listed = ", ".join(_name(project, name) for name in members)
        places = _listed(list(dict.fromkeys(_sibling_place(group) for group in groups)))
    return UnrolledFamilyAdvice(
        code="sibling_steps", address=f"steps/{owner}.json", path=path, members=members, count=len(members),
        detail=f"{len(members)} {kind} steps differ only in {places}: {listed}. Consider one step across runs.",
    )


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _place(unit: _Unit) -> str:
    if _binding_unit(unit):
        return f"input {unit[1] if unit[0] == 'inputs' else input_target(unit[-2]).role}"
    site = _site(unit)
    return ".".join(site if site is not None else unit)


def _followable_advice(project: Project, members: tuple[str, ...], edges: list[_Following]) -> UnrolledFamilyAdvice:
    kind = project.steps[members[0]].kind
    anchor_kind, anchor = edges[0].anchor
    producers = tuple(dict.fromkeys(p for edge in edges if edge.anchor == edges[0].anchor for p in edge.producers))
    units = sorted((unit for edge in edges for unit in edge.followed), key=lambda unit: not _binding_unit(unit))
    followed = _listed(list(dict.fromkeys(map(_place, units))))
    residuals = list(dict.fromkeys(_place(edge.residual) for edge in edges if edge.residual is not None))
    labels = [_name(project, name) for name in producers]
    listed = ", ".join(_name(project, name) for name in members)
    if anchor_kind == "read":
        unit = ("inputs", anchor)
        found = f"{len(members)} {kind} steps read runs of {_listed(labels)} at input {anchor}"
        if len(producers) == 1:
            consider = f"one step across {labels[0]}'s runs that follows them from input {anchor}"
        else:
            consider = (f"one step whose input {anchor} reads {_listed(labels)}, across their runs, that follows them "
                        f"from input {anchor}")
    else:
        unit = ("sweep", "axes", anchor)
        found = f"{len(members)} {kind} steps sweep {anchor} over runs of {labels[0]}"
        consider = f"one step with a definition role bound to {labels[0]}, across its runs, that follows them from that role"
    found += f" and differ otherwise only in {followed}, which those runs state"
    if residuals:
        found += f", and in {_listed(residuals)}"
        consider += f", setting {_listed(residuals)} per run by a sweep value or exception"
    owner, path = _located(project, members, unit)
    return UnrolledFamilyAdvice(
        code="followable_steps", address=f"steps/{owner}.json", path=path, members=members, count=len(members),
        detail=f"{found}: {listed}. Consider {consider}.",
    )


def step_family_advice(project: Project) -> tuple[UnrolledFamilyAdvice, ...]:
    """Steps that one step across runs could replace: a followable family, whose members stand for a producer's runs
    and differ otherwise in what that producer states and at most one thing a sweep states, and sibling steps, which
    differ in one place. A sibling group inside a followable family is not reported; groups sharing a step are one."""
    order = {name: index for index, name in enumerate(project.steps)}
    shapes = _step_shapes(project)
    siblings = _sibling_groups(shapes)
    pairs = _followable_pairs(shapes, siblings)
    families = _components(pairs, order)
    family_of = {name: index for index, family in enumerate(families) for name in family}
    advice = [
        _followable_advice(project, family, [edge for (a, _), edge in pairs.items() if family_of[a] == index])
        for index, family in enumerate(families)
    ]
    kept = [
        group for group in siblings
        if len({family_of.get(name) for name in group.members}) != 1 or group.members[0] not in family_of
    ]
    for merged in _components(((name, group.members[0]) for group in kept for name in group.members), order):
        inside = set(merged)
        advice.append(_sibling_advice(project, [group for group in kept if group.members[0] in inside], order))
    return tuple(advice)
