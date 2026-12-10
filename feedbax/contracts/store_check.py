"""Verification of immutable Store content and advice on authored project members."""

from typing import Annotated, Literal

from pydantic import Field

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import StrictModel


class StoreCheckFinding(StrictModel):
    code: Literal["damaged_object", "check_incomplete", "uncommitted_supersession_time"]
    address: str
    path: str
    detail: str


class UnrolledFamilyAdvice(StrictModel):
    """Siblings written one by one that one rule could state: members of a document collection that share a
    shape (``unrolled_member_family``), steps that differ in one place (``sibling_steps``), or steps that stand for
    a producer's runs, read or named by a sweep's values, and differ otherwise only in what each one's producer states
    and at most one thing a sweep can state (``followable_steps``)."""

    code: Literal["unrolled_member_family", "sibling_steps", "followable_steps"]
    address: str
    path: str
    members: tuple[str, ...] = Field(min_length=2)
    count: int = Field(ge=2)
    detail: str


class RestatedDefaultAdvice(StrictModel):
    code: Literal["restated_default"]
    address: str
    path: str
    detail: str


class RedundantLabelAdvice(StrictModel):
    """A label that repeats what its group, its siblings or its own values already say (``rule``), reported on the
    group ``group``, outermost first, or on one step in it. ``members`` are the steps concerned, by key."""

    code: Literal["redundant_label"]
    rule: Literal["group_name", "shared_phrase", "own_value", "duplicate", "value_label"]
    address: str
    path: str
    group: tuple[str, ...]
    members: tuple[str, ...] = Field(min_length=1)
    detail: str


type CheckAdvice = Annotated[
    UnrolledFamilyAdvice | RestatedDefaultAdvice | RedundantLabelAdvice, Field(discriminator="code"),
]


class ProjectScope(StrictModel):
    """The project's files, and the damage already recorded in its Store's ``integrity/`` folder."""

    kind: Literal["project"]


class StoreScope(StrictModel):
    """Every object in the Store, every closure its references reach, and every tensor of its containers."""

    kind: Literal["store"]
    verified_objects: int
    verified_bytes: int


class AttemptScope(StrictModel):
    """One committed result and its bound inputs."""

    kind: Literal["attempt"]
    attempt: str
    receipt: ContentObjectRef
    verified_objects: int
    verified_bytes: int


type CheckScope = Annotated[ProjectScope | StoreScope | AttemptScope, Field(discriminator="kind")]


class CheckResult(StrictModel):
    store: str
    scope: CheckScope
    findings: tuple[StoreCheckFinding, ...]
    advice: tuple[CheckAdvice, ...] = Field(default=(), exclude_if=lambda value: not value)
