"""Typed Host admission and snapshot records above the worker bootstrap boundary."""

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from pydantic import TypeAdapter

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.host.protocol import Disposition, HostCursor, Job, JsonObject, ReusePolicy

@dataclass(frozen=True, slots=True)
class TerminalReuse:
    receipt: ContentObjectRef
    producer: str
    """The Train request whose terminal Model the reused Evaluate read."""


@dataclass(frozen=True, slots=True)
class DeferredReuse:
    attempt: str
    receipt: ContentObjectRef
    policy: ReusePolicy
    threshold_seconds: float
    """The last attempt's duration beyond which an ``automatic`` run may not start. An ``unconfirmed`` run, which the
    admission found long, may not start whatever its duration."""


@dataclass(frozen=True, slots=True)
class AdmissionItem:
    run_key: str
    job: Job | None = None
    disposition: Literal["reused", "rejected"] | None = None
    reason: JsonObject | str | None = None
    checked_through: HostCursor | None = None
    terminal_reuse: TerminalReuse | None = None
    deferred_reuse: DeferredReuse | None = None
    force_execution: bool = False

    def to_payload(self) -> JsonObject:
        return _ADMISSION_ITEM.dump_python(self, mode="json")


_ADMISSION_ITEM = TypeAdapter(AdmissionItem)


class AdmissionResult(TypedDict):
    run_key: str
    disposition: Disposition
    job_id: str | None
    reason: JsonObject | str | None


class Admission(TypedDict):
    id: str
    token: str
    record: JsonObject
    items: list[AdmissionResult]


class HeldRequests(TypedDict):
    """What a Host holds for one Store of the outputs Stores do not keep: a request's entry changes only with an event
    of that request."""

    requests: dict[str, dict[str, int]]
    """The outputs held for one Store, by producer request: each one's size by its digest."""


class HeldState(HeldRequests):
    """What a Host holds of the outputs Stores do not keep (`feedbax.host.held_outputs.held_state`): its own reply,
    with the totals over every Store, which change with no event of a request."""

    bytes: int
    failed_bytes: int
    """The bytes of held objects that no live job reads: held for runs that ended without success."""


class TouchedRequests(TypedDict):
    cursor: HostCursor
    requests: list[str]


class JobsEvidence(TypedDict):
    """The Host evidence of jobs and requests, as of a cursor."""

    cursor: HostCursor
    jobs: list[JsonObject]
    requests: NotRequired[list[str]]
    """With a read of named requests, the requests whose jobs it holds in full."""
    attempt_addresses: NotRequired[dict[str, list[str]]]
    checkpoint_differences: NotRequired[dict[str, JsonObject]]
    checkpoint_catalogs: NotRequired[dict[str, list[int]]]
    """The updates each Train saves, by its rule and its readers' demand, by request."""
    finished_checkpoints: NotRequired[dict[str, list[int]]]
    """The checkpoint coordinates each finished Train producer published, by request."""
    retained_checkpoints: NotRequired[dict[str, list[int]]]
    """Published coordinates of Train lineages that closed without success, by request."""


class JobsSnapshot(JobsEvidence):
    """The Host's reply to a read of jobs."""

    held: NotRequired[HeldState]
    """With ``held_store``, what the Host holds now."""


class KeptEvidence(JobsEvidence):
    """What kept Host evidence returns: the entries of the Store's held outputs, and no totals."""

    held: NotRequired[HeldRequests]
