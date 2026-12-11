"""Typed Host admission and snapshot records above the worker bootstrap boundary."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from pydantic import TypeAdapter

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.host.protocol import Disposition, HostCursor, Job, JsonObject, ReusePolicy

if TYPE_CHECKING:
    from feedbax.contracts.effective_success import TerminalTrainSubject


@dataclass(frozen=True, slots=True)
class TerminalReuse:
    receipt: ContentObjectRef
    anchor: str | None


@dataclass(frozen=True, slots=True)
class DeferredReuse:
    attempt: str
    receipt: ContentObjectRef
    policy: ReusePolicy
    threshold_seconds: float
    """The last attempt's duration beyond which the run may not start under ``policy``: the quick duration of an
    automatic run, the long duration of an unconfirmed one."""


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


class HeldState(TypedDict):
    """What a Host holds of the outputs Stores do not keep (`feedbax.host.held_outputs.held_state`)."""

    requests: dict[str, int]
    """The size of each output held for one Store, by producer request."""
    bytes: int
    failed_bytes: int
    """The bytes of held objects that no live job reads: held for runs that ended without success."""


class TouchedRequests(TypedDict):
    cursor: HostCursor
    requests: list[str]
    held: NotRequired[HeldState]


class JobsSnapshot(TypedDict):
    cursor: HostCursor
    jobs: list[JsonObject]
    requests: NotRequired[list[str]]
    """With a read of named requests, the requests whose jobs it holds in full."""
    attempt_addresses: NotRequired[dict[str, list[str]]]
    terminal_train_subjects: NotRequired[dict[str, "TerminalTrainSubject"]]
    checkpoint_differences: NotRequired[dict[str, JsonObject]]
    checkpoint_catalogs: NotRequired[dict[str, list[int]]]
    """The coordinates each current Train producer publishes, native or held in the Store, by request."""
    finished_checkpoints: NotRequired[dict[str, list[int]]]
    """The checkpoint coordinates each finished Train producer published, by request."""
    retained_checkpoints: NotRequired[dict[str, list[int]]]
    """Published coordinates of Train lineages that closed without success, by request."""
    held: NotRequired[HeldState]
