"""What the step labels of a saved result name, read from its stored request.

A planned element says what its own request's step labels name. A result that nothing planned states any more, such as a
previous one, still states which request made each member it read, and those requests are runs of steps. Each number is
followed to the requests it stands for, through the stored request of each producer whose dataset brought it, and is
named by the step that has or had those requests.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

from feedbax.contracts.request_refs import BestRank, ContentRef, InputMember, ProductRef, RequestId, RequestInputs
from feedbax.contracts.step_numbers import STEP_LABELS, StepLabel, StepNames, StepNumber
from feedbax.planner.project_plan import (
    LabelName, PlannedElement, PlannedRun, ProjectPlan, label_id, step_label_name, subject_model,
)


class Maker(NamedTuple):
    """A place of the project that a job once made a request for: a step, and the element of an Analyze step."""

    variant: str
    step: str
    element: str | None = None


@dataclass(frozen=True)
class RemovedName:
    """What a number names that the project no longer holds: the step or operation that had ``requests``, the ``nth`` of
    those one role tells apart."""

    kind: Literal["step", "operation"]
    requests: frozenset[str]
    nth: int


type StoredName = LabelName | RemovedName
type _End = RequestId | LabelName
"""A request whose step or operation a label names, or the name itself where the plan or the request states it."""

_MODELS = frozenset({"checkpoint", "model"})
"""The products read as a Model, whose members carry no step label."""


@dataclass(eq=False)
class _Subject:
    """What one number stands for under one label: for each member that states it, the requests it may name."""

    label: StepLabel
    members: list[tuple[_End, ...]] = field(default_factory=list)

    @property
    def ends(self) -> frozenset[_End]:
        return frozenset(end for member in self.members for end in member)


def _kind(request: RequestId) -> str:
    return request.partition(":")[0]


def stored_step_names(
    plan: ProjectPlan, inputs: RequestInputs, *, read_inputs: Callable[[RequestId], RequestInputs],
    made_at: Callable[[Collection[RequestId]], Mapping[RequestId, Collection[Maker]]],
) -> StepNames[StoredName]:
    """What every step label that an output of a request stating ``inputs`` can hold names.

    ``read_inputs`` reads a producer's request, and is called once for each producer followed. ``made_at`` says where
    the project made each request before, and is called at most once, when ``plan`` does not hold every request named.
    """
    reading = _Reading(plan, read_inputs)
    table = reading.table(inputs)
    subjects = dict.fromkeys(subject for group in reading.groups for subject in group)
    requests = {end for subject in subjects for end in subject.ends if not isinstance(end, LabelName)}
    names = {request: reading.held(request) for request in requests}
    named = _named(reading.groups, names)
    if not all(names.values()) or any(isinstance(name, RemovedName) for name in named.values()):
        for request, makers in made_at(requests).items():
            names[request] = tuple(dict.fromkeys((*names[request], *reading.kept(makers))))
        named = _named(reading.groups, names)
    return StepNames.stored({key: named[subject] for key, subject in table.items()})


class _Reading:
    def __init__(self, plan: ProjectPlan, read_inputs: Callable[[RequestId], RequestInputs]) -> None:
        self.plan = plan
        self.groups: list[list[_Subject]] = []
        """The subjects each role of a request tells apart by one label."""
        self._read = read_inputs
        self._inputs: dict[RequestId, RequestInputs] = {}
        self._tables: dict[RequestId, dict[tuple[str, StepNumber], _Subject]] = {}
        self._holders: dict[RequestId, list[PlannedRun | PlannedElement]] = {}

    def inputs(self, request: RequestId) -> RequestInputs:
        if request not in self._inputs:
            self._inputs[request] = self._read(request)
        return self._inputs[request]

    def table(self, inputs: RequestInputs) -> dict[tuple[str, StepNumber], _Subject]:
        stated: dict[tuple[str, StepNumber], _Subject] = {}
        held: dict[tuple[str, StepNumber], _Subject] = {}
        for _, members in sorted(inputs.items()):
            groups: dict[str, dict[StepNumber, _Subject]] = {}
            for member in members:
                for label in sorted(STEP_LABELS & member.labels.keys()):
                    number = member.labels[label].value_id
                    assert isinstance(number, int)
                    subject = groups.setdefault(label, {}).setdefault(StepNumber(number), _Subject(label))
                    subject.members.append(self.ends(label, member))
                for (label, number), subject in self._held(member).items():
                    held.setdefault((label, member.numbers[number - 1] if member.numbers else number), subject)
            for label, group in groups.items():
                self.groups.append(list(group.values()))
                for number, subject in group.items():
                    stated.setdefault((label, number), subject)
        return held | stated

    def _held(self, member: InputMember) -> dict[tuple[str, StepNumber], _Subject]:
        """The table of the request that made the member's dataset, whose step labels hold that request's numbers."""
        reference = member.reference
        if not isinstance(reference, ProductRef) or reference.role in _MODELS:
            return {}
        request = reference.request_id
        if _kind(request) not in {"analyze", "synthesize"}:
            return {}
        if request not in self._tables:
            self._tables[request] = self.table(self.inputs(request))
        return self._tables[request]

    def ends(self, label: StepLabel, member: InputMember) -> tuple[_End, ...]:
        """What ``label`` names on a member that reads ``member``'s product."""
        reference = member.reference
        if not isinstance(reference, ProductRef) or reference.role in _MODELS:
            return ()
        request = reference.request_id
        match label, _kind(request):
            case ("element", _) | ("source", "evaluate" | "train" | "synthesize"):
                return (request,)
            case "model", "evaluate":
                return self._subject_model(request)
            case _:
                return self._carried(label, request)

    def _subject_model(self, request: RequestId) -> tuple[_End, ...]:
        """The requests of the step that trained the Model an Evaluate request reads, or the Model's name."""
        if found := tuple(dict.fromkeys(
            model[1] for row in self.holders(request) if isinstance(row, PlannedRun)
            if (model := subject_model(self.plan.variant_projects, row)) is not None
        )):
            return found
        for subject in self.inputs(request).get("subject", ()):
            reference = subject.reference
            if isinstance(reference, BestRank):
                return tuple(dict.fromkeys(candidate.request_id for candidate in reference.candidates))
            if not isinstance(reference, ContentRef):
                return (reference.request_id,)
        return (LabelName(request, kind="document"),)

    def _carried(self, label: StepLabel, request: RequestId) -> tuple[_End, ...]:
        """What ``label`` names on an output of ``request``, which is one of several made for its values: what it names
        on the members the request reads. An operation mapped over the label states it on none of the members it was
        mapped by, and a run of a step swept over them states one value of it; a role that states several is a stack."""
        for element in self.holders(request):
            if isinstance(element, PlannedElement) and label in element.mapped:
                return (element.names[label][label_id(element.mapped[label])],)
        roles = [members for _, members in sorted(self.inputs(request).items())]
        stated = [{member.labels[label].value_id for member in members if label in member.labels} for members in roles]
        for count in (0, 1):
            if found := tuple(dict.fromkeys(
                end for members, numbers in zip(roles, stated, strict=True) if len(numbers) == count
                for member in members for end in self.ends(label, member)
            )):
                return found
        return ()

    def holders(self, request: RequestId) -> Sequence[PlannedRun | PlannedElement]:
        """The runs and elements of the plan that have ``request``, in plan order."""
        if request not in self._holders:
            self._holders[request] = [
                node for _, part in self.plan.parts_of(self.plan.holding_steps([request]))
                for node in (*part.runs, *part.elements.values()) if node.request_id == request
            ]
        return self._holders[request]

    def held(self, request: RequestId) -> tuple[LabelName, ...]:
        return self.kept(
            Maker(node.key.run.variant, node.key.run.step, node.key.name) if isinstance(node, PlannedElement)
            else Maker(node.key.variant, node.key.step)
            for node in self.holders(request)
        )

    def kept(self, makers: Iterable[Maker]) -> tuple[LabelName, ...]:
        """The names of the ``makers`` the project still has, in plan order."""
        wanted = set(makers)
        found: dict[LabelName, None] = {}
        for variant, project in self.plan.variant_projects.items():
            for maker in sorted(
                (maker for maker in wanted if maker.variant == variant and maker.step in project.steps),
                key=lambda maker: (list(project.steps).index(maker.step), maker.element or ""),
            ):
                if maker.element is None:
                    found[step_label_name(project.steps[maker.step], maker.step)] = None
                elif (part := self.plan.parts.get((variant, maker.step))) is not None and (element := next(
                    (element for key, element in part.elements.items() if key.name == maker.element), None,
                )) is not None:
                    found[LabelName(maker.element, element.label, kind="element", card=maker.step)] = None
        return tuple(found)


def _named(
    groups: Iterable[Sequence[_Subject]], names: Mapping[RequestId, Sequence[LabelName]],
) -> dict[_Subject, StoredName]:
    """One name for each subject of ``groups``. The numbers one role states under one label name different things, so
    a name that every one of them could have tells none apart, and one that is taken goes to no other that stands for
    the same requests."""

    def candidates(subject: _Subject) -> list[LabelName]:
        members = [
            dict.fromkeys(
                name for end in member for name in ((end,) if isinstance(end, LabelName) else names.get(end, ()))
            ) for member in subject.members
        ]
        common = [name for name in members[0] if all(name in other for other in members)]
        return common or list(dict.fromkeys(name for member in members for name in member))

    named: dict[_Subject, StoredName] = {}
    for group in groups:
        choices = {subject: candidates(subject) for subject in group}
        shared = set.intersection(*map(set, choices.values())) if len(group) > 1 else set()
        if shared and all(set(found) - shared for found in choices.values()):
            choices = {subject: [name for name in found if name not in shared] for subject, found in choices.items()}
        taken: dict[LabelName, frozenset[_End]] = {}
        removed: dict[frozenset[_End], int] = {}
        for subject in sorted(group, key=lambda subject: len(choices[subject])):
            found, ends = choices[subject], subject.ends
            name = next((name for name in found if name not in taken), None) or next(
                (name for name in found if taken[name] != ends), None,
            )
            if name is not None:
                named[subject] = name
                taken.setdefault(name, ends)
                continue
            removed[ends] = removed.get(ends, 0) + 1
            named[subject] = RemovedName(
                "operation" if subject.label == "element" else "step",
                frozenset(end for end in ends if not isinstance(end, LabelName)), removed[ends],
            )
    return named
