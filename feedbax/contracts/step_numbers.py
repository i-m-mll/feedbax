"""Step labels as numbers local to the request that states them.

Plan compares step labels by a digest of their producers' requests (``_identified``), which it never stores. Where a
request is encoded, each digest becomes a number, counted in order of first appearance over the request's roles, its
members and what the members' datasets can hold. One digest has one number in a request, whichever label or member key
states it, so the map is one-to-one over the whole request.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import re

from feedbax.contracts.project_sweep import STEP_LABELS
from feedbax.contracts.request_refs import InputMember, MemberLabel

type StepNumbers = Mapping[str, str]
"""Each digest a request's members state or can hold, and its number in that request, in the numbers' order."""

DIGEST = re.compile(r"members-[0-9a-f]{64}(?:-[0-9]+)?")
"""A step label's value as Plan compares it, which a member's key also holds when its producer maps over the label."""


def request_numbers(members: Iterable[tuple[InputMember, StepNumbers]]) -> dict[str, str]:
    """The numbers of a request whose members, in role order, are given with their producers' own numbers.

    A dataset holds only values its request numbers, so a member's are all of its producer's: an output can hold a
    step label without being a stack of entries.
    """
    numbers: dict[str, str] = {}
    for member, held in members:
        stated = (label.value_id for name, label in member.labels.items() if name in STEP_LABELS)
        for digest in (*stated, *DIGEST.findall(member.key), *held):
            numbers.setdefault(digest, str(len(numbers) + 1))
    return numbers


def numbered(text: str, numbers: StepNumbers) -> str:
    """``text``, a step label's value or a member key, with each digest as its number."""
    return DIGEST.sub(lambda found: numbers[found.group()], text)


def numbered_member(member: InputMember, held: StepNumbers, numbers: StepNumbers) -> InputMember:
    """``member`` as its request states it: its step labels and key in the request's numbers, and the request's number
    for each number its dataset holds, unless they all agree."""
    map = tuple(numbers[digest] for digest in held)
    return member.model_copy(update={
        "key": numbered(member.key, numbers),
        "labels": {
            name: MemberLabel(value_id=numbered(label.value_id, numbers), value=label.value) if name in STEP_LABELS else label
            for name, label in member.labels.items()
        },
        "numbers": () if map == tuple(held.values()) else map,
    })
