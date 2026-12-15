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


type HeldRequests = dict[str, dict[str, int]]
"""The outputs a Host holds for one Store that the Store does not keep, by producer request: each one's size by its
digest."""


class HeldTotals(TypedDict):
    """What a Host holds over every Store of the outputs Stores do not keep. It changes with no event of a request."""

    bytes: int
    failed_bytes: int
    """The bytes of held objects that no live job reads: held for runs that ended without success."""


class TouchedRequests(TypedDict):
    cursor: HostCursor
    requests: list[str]


class JobsSnapshot(TypedDict):
    """The jobs asked for, what is derived from them, and the cursor they were read at: the Host's reply to a read of
    jobs, and what a backend has kept of such replies."""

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
    held: NotRequired[HeldRequests]
    """With ``held_store``, what the Host holds of the requests read in full."""
