"""Which runs an edit reaches: the rows that state a document or step the edit changes, in their own step's lineage
or the documents they read themselves, and whose signature differs between the saved plan and the plan the edited
project would have.

Only the steps whose documents name a changed member (`naming_steps`) are compiled and compared; nothing is compiled to
find them. A row that reads a changed member only through the run it reads is not reached: its own authored content is
unchanged.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

from typing import Literal

from pydantic import BaseModel

from feedbax.contracts.document_kinds import document_kind_named
from feedbax.contracts.project import Project, base_chain, step_lineage
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.project_storage import stored_keyed_collection
from feedbax.contracts.project_sweep import SetAxis
from feedbax.contracts.stored_model import model_member_order
from feedbax.planner.project_plan import AuthoredKind, PlannedRun, ProjectPlan, SelectedRunDefinition

type StepAt = tuple[str, str]


def _changed(before: Mapping[str, BaseModel], after: Mapping[str, BaseModel]) -> Iterator[str]:
    """The names whose member differs, in content or in the order of its members, which equality does not see: a
    member shared by both projects is the same object."""
    for name, member in after.items():
        if (old := before.get(name)) is not member and (
            old is None or old != member or old.model_dump_json() != member.model_dump_json()
        ):
            yield name
    yield from (name for name in before if name not in after)


def changed_members(before: Project, after: Project) -> Iterator[tuple[AuthoredKind, str]]:
    """Each document and step that differs between two projects, of which the second is the first patched."""
    if before is after:
        return
    yield from (("document", name) for name in _changed(before.documents, after.documents))
    yield from (("step", name) for name in _changed(before.steps, after.steps))


def _named(value: object, keys: Collection[str]) -> Iterator[str]:
    """The members a stored value names by one of ``keys``."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys and isinstance(item, str):
                yield item
            else:
                yield from _named(item, keys)
    elif isinstance(value, list):
        for item in value:
            yield from _named(item, keys)


_DOCUMENT_KEYS = ("document", "set")
"""The keys by which a stored value names a document: a reference to one, and a Set used across runs or in trials."""


def _stored(project: Project, kind: AuthoredKind, name: str) -> dict | None:
    member = (project.documents if kind == "document" else project.steps).get(name)
    return None if member is None else member.model_dump(mode="json", exclude_unset=True)


def naming_steps(project: Project, members: Collection[tuple[AuthoredKind, str]]) -> frozenset[str]:
    """The steps of ``project`` whose documents name one of ``members``, read from the documents with nothing compiled.

    A step names what its own file and its bases' files name: a changed step among them, a changed document, one based
    on it, a document that names one (such as a Set it uses across runs or in trials), and one that a step it reads
    names itself, since a run states the Model of the run it reads. The steps whose compile reads a document
    are among them."""
    changed_steps = {name for kind, name in members if kind == "step"}
    documents = {name for kind, name in members if kind == "document"}
    found: dict[tuple[str, str], bool] = {}

    def names(kind: Literal["document", "step", "read"], name: str) -> bool:
        """Whether the document or step ``name``, through its bases and the documents they name, names a changed
        document; a ``step`` also through the ``read`` steps it names, which do not follow the steps they read."""
        if (known := found.get((kind, name))) is not None:
            return known
        found[kind, name] = False
        chain = base_chain(project.documents, name) if kind == "document" else step_lineage(project.steps, name)
        result = any(
            kind == "document" and member in documents
            or (value := _stored(project, "document" if kind == "document" else "step", member)) is not None and (
                any(names("document", other) for other in _named(value, _DOCUMENT_KEYS))
                or kind == "step" and any(names("read", other) for other in _named(value, ("step",)))
            )
            for member in chain or (name,)
        )
        found[kind, name] = result
        return result

    return frozenset(
        name for name in project.steps
        if not changed_steps.isdisjoint(step_lineage(project.steps, name)) or documents and names("step", name)
    )


def reading_steps(project: Project, steps: Collection[str]) -> frozenset[str]:
    """``steps`` and the steps of ``project`` that read one of them, through their bases or their inputs, at any
    depth: the steps whose requests follow theirs."""
    readers: dict[str, set[str]] = {}
    for name in project.steps:
        lineage = step_lineage(project.steps, name)
        for read in {*lineage[1:], *(
            other for member in lineage if (value := _stored(project, "step", member)) is not None
            for other in _named(value, ("step",))
        )}:
            readers.setdefault(read, set()).add(name)
    reached, pending = set(steps), list(steps)
    while pending:
        for reader in readers.get(pending.pop(), ()):
            if reader not in reached:
                reached.add(reader)
                pending.append(reader)
    return frozenset(reached)


@dataclass(frozen=True)
class Changes:
    """What an edit changes: in each variant, the documents and steps whose stored form differs."""

    members: Mapping[str, frozenset[tuple[AuthoredKind, str]]]

    @classmethod
    def between(cls, saved: ProjectPlan, candidate: ProjectPlan) -> Changes:
        """The changes from ``saved`` to ``candidate``, which holds its variants' projects."""
        return cls({
            variant: frozenset(changed_members(
                saved.variant_projects.get(variant, Project()), candidate.variant_projects.get(variant, Project()),
            ))
            for variant in saved.variant_projects.keys() | candidate.variant_projects.keys()
        })

    def steps(self, saved: ProjectPlan, candidate: ProjectPlan) -> frozenset[StepAt]:
        """The steps, in either plan's variant projects, whose documents name a changed member (`naming_steps`)."""
        steps: set[StepAt] = set()
        for variant, members in self.members.items():
            for plan in (saved, candidate):
                if (project := plan.variant_projects.get(variant)) is not None:
                    steps.update((variant, name) for name in naming_steps(project, members))
        return frozenset(steps)

    def authors(self, plan: ProjectPlan, key: RunKey) -> bool:
        """Whether row ``key`` of ``plan`` states a changed member: a step of its step's lineage, or a document it
        reads itself, not through the run it reads, or a Set its step uses, or a document that one is based on."""
        row = plan.row(key)
        members = self.members.get(key.variant, frozenset())
        if row is None or not members:
            return False
        project = plan.variant_projects.get(key.variant, Project())
        if any(("step", name) in members for name in step_lineage(project.steps, key.step)):
            return True
        reads = set(row.document_uses - row.followed_documents)
        reads.update(field.axis.set for field in plan.run_set_fields(key).values())
        if (sweep := plan.steps[key.variant, key.step].sweep) is not None:
            reads.update(axis.set for axis in sweep.axes.values() if isinstance(axis, SetAxis))
        return any(("document", name) in members for read in reads for name in base_chain(project.documents, read))


def _keyed_orders(value: object, schema: str, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], tuple]]:
    if not isinstance(value, dict):
        return
    if stored_keyed_collection(schema, path):
        yield path, tuple(value)
    for key, child in value.items():
        yield from _keyed_orders(child, schema, (*path, key))


def producer(plan: ProjectPlan, key: RunKey) -> RunKey | None:
    """The run whose Model row ``key`` runs, when it reads one."""
    row = plan.row(key)
    subject = row.inputs.get("subject") if isinstance(row, PlannedRun) else None
    return subject.producer if subject is not None and subject.producer != key else None


def _model(plan: ProjectPlan, key: RunKey) -> object:
    """The stored Model row ``key`` runs: stated in its own definition, or the Model of the run it reads."""
    definition = plan.selected_definitions.get(key)
    if definition is not None:
        nested = definition.payload.get("trial_documents")
        slots = nested if isinstance(nested, dict) else definition.payload
        if (model := slots.get("model")) is not None:
            return model
        if (subject := definition.input_documents.get("subject")) is not None:
            return subject.payload
    return _model(plan, reading) if (reading := producer(plan, key)) is not None else None


def _content(plan: ProjectPlan, key: RunKey, definition: SelectedRunDefinition) -> tuple:
    """The resolved definition, with the Model the row runs apart from where it is stated, and the member orders of
    that Model, the Task and the Objective, which equality of their content does not see."""
    payload = definition.payload
    nested = payload.get("trial_documents")
    slots = nested if isinstance(nested, dict) else payload
    if "model" in slots:
        rest = {name: value for name, value in slots.items() if name != "model"}
        payload = rest if slots is payload else {name: value for name, value in payload.items() if name != "trial_documents"} | (
            {"trial_documents": rest} if rest else {}
        )
    model = _model(plan, key)
    orders = []
    for role in ("task", "objective"):
        held = definition.input_documents[role].payload if role in definition.input_documents else slots.get(role)
        if held is not None:
            orders.append((role, tuple(_keyed_orders(held, document_kind_named(role).schema_id))))
    if model is not None:
        orders.append(("model", tuple((path, tuple(members)) for path, members in model_member_order(model))))
    return payload, model, definition.input_documents, definition.task_additions, tuple(orders)


def row_signature(plan: ProjectPlan, key: RunKey) -> object:
    """What an edit must change for row ``key`` to be reached: its resolved definition, with the Model it runs wherever
    that is stated, and the member orders of its documents; its coordinates without their numbering; its documents;
    its Train facts; the Sets it uses in trials with their content; and its Problems. None when ``plan`` has no such
    row. ``plan`` holds the row's definition, if it has one."""
    row = plan.row(key)
    if row is None:
        return None
    definition = plan.selected_definitions.get(key)
    content = None if definition is None else _content(plan, key, definition)
    # Removing or duplicating one value can renumber the display positions of unchanged values.
    coordinates = {
        name: replace(value, number=1) if value.number != 1 else value for name, value in row.coordinates.items()
    }
    sets = plan.run_set_fields(key)
    documents = plan.variant_projects.get(key.variant, Project()).documents
    used = {
        field.axis.set: tuple(documents.get(name) for name in base_chain(documents, field.axis.set))
        for field in sets.values()
    }
    return content, coordinates, row.document_ids, row.train, row.resolved, row.problems, sets, used


def reached_rows(
    saved: ProjectPlan, candidate: ProjectPlan, steps: Iterable[StepAt], changes: Changes,
) -> frozenset[RunKey]:
    """The rows of ``steps`` that state a changed member, in either plan, and whose signature differs or that one plan
    has and the other has not. Both plans hold ``steps`` that they have, with their rows' definitions."""
    reached = set()
    for at in steps:
        keys = {
            row.key for plan in (saved, candidate) if (part := plan.parts.get(at)) is not None for row in part.rows
        }
        reached.update(
            key for key in keys
            if (changes.authors(saved, key) or changes.authors(candidate, key))
            and row_signature(saved, key) != row_signature(candidate, key)
        )
    return frozenset(reached)
