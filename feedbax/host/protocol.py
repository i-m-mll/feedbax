"""Local Host wire vocabulary available to the isolated worker bootstrap."""

from dataclasses import dataclass, field
from typing import Literal, NotRequired, TypedDict

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]
type JsonObject = dict[str, Json]
type Slot = Literal["compute", "light"]
type StopMode = Literal["checkpoint", "force"]
type ShutdownMode = Literal["defer", "checkpoint", "force", "interrupt"]
type State = Literal[
    "queued",
    "blocked",
    "not_chosen",
    "assigned",
    "running",
    "stopping",
    "succeeded",
    "reused",
    "stopped",
    "failed",
    "interrupted",
]
type Disposition = Literal["admitted", "attached", "reused", "rejected"]
type ReusePolicy = Literal["selected", "automatic", "prerequisite", "unconfirmed"]
type StoreRoot = str
"""The path of a Store a Host call reads or writes. The Host settles that Store's conversion before the call
(`feedbax.host.conversions`); a call's parameter states that it names a Store by this type, as `StoreAt` or as
`AdmissionItems`."""
type StoreAt = tuple[StoreRoot, list[str]]
"""A Store's path and the names a call reads in it."""
type AdmissionItems = list[dict]
"""The items of an admission, each of whose job names its Store as its launch payload's ``manifest_root``."""


def store_roots(kind: object, value: object) -> list[str]:
    """The paths of the Stores ``value``, an argument of type ``kind``, names."""
    if value is None:
        return []
    if kind is StoreRoot:
        return [value] if isinstance(value, str) else []
    if kind is StoreAt:
        return [value[0]] if isinstance(value, list | tuple) and value and isinstance(value[0], str) else []
    if kind is AdmissionItems:
        roots = []
        for item in value if isinstance(value, list) else ():
            job = item.get("job") if isinstance(item, dict) else None
            launch = job.get("launch") if isinstance(job, dict) else None
            payload = launch.get("payload") if isinstance(launch, dict) else None
            if isinstance(payload, dict) and isinstance(root := payload.get("manifest_root"), str):
                roots.append(root)
        return roots
    return []


STORE_KINDS = (StoreRoot, StoreAt, AdmissionItems)
"""The types by which a Host call's parameter names Stores."""

# Ends a hung exchange with the Host, and only that: no wait that load can stretch may reach it.
HANG_SECONDS = 60
# The operations a client sends that the Host runs on its writer thread, one after another. `ping` reports the write
# running there; a client waits for the answer to one of these for as long as the Host answers and is writing.
WRITES = frozenset({
    "session_epoch", "adopt_session", "recover_session_close", "claim_session_close", "acknowledge_collection",
    "retire_runtime", "admit", "warm", "policy", "memory", "stop", "mark_satisfied",
    "record_put", "hold_output", "keep_success",
})
LIGHT_ENTRYPOINT = "feedbax.host.light_worker:main"
TRAINING_ENTRYPOINT = "feedbax.host.training_worker:main"
EVALUATE_ENTRYPOINT = "feedbax.host.evaluate_worker:main"
MANAGED_ENTRYPOINTS = frozenset({LIGHT_ENTRYPOINT, TRAINING_ENTRYPOINT, EVALUATE_ENTRYPOINT})

VERSION = 2
MAX_RPC_BYTES = 32 * 1024 * 1024
LIVE_STATES = ("queued", "assigned", "running", "stopping")
TERMINAL_STATES = ("succeeded", "reused", "stopped", "failed", "interrupted", "blocked", "not_chosen")


class MalformedCall(Exception):
    """A call the Host's protocol does not allow. It is its caller's defect, which the Host answers with a ref."""


class HostDefect(Exception):
    """The Host failed on a call: its answer is the ref under which the Host logged the cause."""

    def __init__(self, ref: str):
        super().__init__(f"The Host failed; host.log has defect {ref}.")
        self.ref = ref


@dataclass(frozen=True, slots=True)
class SessionAccess:
    session_id: str
    epoch: int
    token: str = field(repr=False)


class SessionStatus(TypedDict):
    session_id: str
    stream_id: str
    operator: str
    epoch: int
    expires_at: float
    closing: bool
    expired: bool
    live_jobs: list[str]
    pending: dict[str, str]
    collections: dict[str, str]
    idle_since_ms: NotRequired[int | None]


class SessionCloseClaim(TypedDict):
    session_id: str
    operator: str
    epoch: int


@dataclass(frozen=True, slots=True)
class Launch:
    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    payload: JsonObject = field(default_factory=dict)
    warm_entrypoint: str | None = None
    preload: tuple[str, ...] = ()
    project_root: str | None = None
    environment_root: str | None = None
    """The uv project whose lock governs the worker's environment; None for Studio's own runtime, which has none."""


@dataclass(frozen=True, slots=True)
class Edge:
    job_id: str
    publication: str | None = None
    authenticated_completion: bool = False


@dataclass(frozen=True, slots=True)
class Job:
    id: str
    project: str
    request: str
    launch: Launch
    slot: Slot = "compute"
    continues: str | None = None
    edges: tuple[Edge, ...] = ()
    data: JsonObject = field(default_factory=dict)


class HostCursor(TypedDict):
    """A place in one Host database's event stream: ``instance`` is the database's stream id, ``position`` an event
    cursor in it (`feedbax.feeds.Cursor` on the wire)."""

    instance: str
    position: int


class ReadAgainPage(TypedDict):
    """The Host cannot say what changed since the asked cursor: it is of another database, or ahead of the head."""

    read_again: Literal[True]
    cursor: HostCursor


class Event(TypedDict):
    cursor: int
    """The event's position in its database's stream."""
    job_id: str
    project: str
    request: str
    kind: str
    data: JsonObject
    time: float


class JobEventPage(TypedDict):
    events: list[Event]
    more: bool


class EventPage(TypedDict):
    cursor: HostCursor
    events: list[Event]
    head: HostCursor
