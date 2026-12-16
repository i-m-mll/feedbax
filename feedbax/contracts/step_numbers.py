# pyright: strict
"""Step labels as numbers local to the request that states them.

Plan compares the values of step labels by a digest of their producers' requests, which it never stores. Where a
request is encoded, each digest becomes a whole number, counted in order of first appearance over the request's roles,
their members and what the members' datasets can hold. One digest has one number in a request, whichever label states
it. A number means nothing outside its request and the outputs that request makes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, NewType, get_args

type StepLabel = Literal["source", "model", "element"]
"""A member label whose values are named things of the project: ``source`` the step whose states the data came from,
``model`` the Train step, ``element`` the operation output a listed member came from."""
STEP_LABELS: frozenset[StepLabel] = frozenset(get_args(StepLabel.__value__))

StepIdentity = NewType("StepIdentity", str)
"""What Plan compares the values of step labels by, across requests: a digest, held in Plan's memory only."""
StepNumber = NewType("StepNumber", int)
"""A step label's value in one request and its outputs, counted from 1."""

type StepNumbers = Mapping[StepIdentity, StepNumber]
"""The number one request gives each identity its members state or their datasets can hold, in ascending order."""


def request_numbers(members: Iterable[tuple[Mapping[str, StepIdentity], StepNumbers]]) -> dict[StepIdentity, StepNumber]:
    """The numbers of a request, from each member's step labels and the numbers of the request that made its dataset.

    Members are given by role name, then as stated. A dataset can hold any number its request gives, as an output can
    hold a step label without being a stack of entries, so a reader numbers all of them.
    """
    numbers: dict[StepIdentity, StepNumber] = {}
    for labels, held in members:
        for identity in (*(labels[name] for name in sorted(labels)), *held):
            numbers.setdefault(identity, StepNumber(len(numbers) + 1))
    return numbers


def member_numbers(held: StepNumbers, numbers: StepNumbers) -> tuple[StepNumber, ...]:
    """The reader's number for each of 1, 2, … in a member's dataset, or nothing when they all agree."""
    stated = tuple(numbers[identity] for identity in held)
    return () if stated == tuple(held.values()) else stated


class StepNames[N]:
    """What one request's step numbers name: as Plan made the request (`planned`), or as its stored form says
    (`stored`). It reads one label's number at a time and cannot be joined with another request's, where the same number
    names something else."""

    __slots__ = ("_names",)

    def __init__(self, names: dict[tuple[str, StepNumber], N]) -> None:
        self._names = names

    @classmethod
    def planned(cls, names: Mapping[str, Mapping[str, N]], numbers: StepNumbers) -> StepNames[N]:
        """From what each identity names, and the number the request gives it."""
        return cls({
            (label, number): name
            for label in STEP_LABELS & names.keys() for identity, name in names[label].items()
            if (number := numbers.get(StepIdentity(identity))) is not None
        })

    @classmethod
    def stored(cls, names: Mapping[tuple[str, StepNumber], N]) -> StepNames[N]:
        """From what each number of each label stands for (`feedbax.planner.stored_step_names`)."""
        return cls(dict(names))

    def __getitem__(self, value: tuple[str, StepNumber]) -> N:
        return self._names[value]
