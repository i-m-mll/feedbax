"""Local Host wire vocabulary available to the isolated worker bootstrap."""

from collections.abc import Mapping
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
type Session = Literal["none", "controller", "open"]
"""What a Host operation asks of its caller's session: nothing, being the venue's current controller, or that and an
open session."""


@dataclass(frozen=True, slots=True)
class Operation:
    """How the Host answers one operation a client sends."""

    session: Session = "open"
    writes: bool = False
    """Run on the Host's writer thread, one after another. `ping` reports the write running there; a client waits for
    the answer for as long as the Host answers and is writing, and does not ask again when the Host closed it."""
    venue: bool = False
    """Acts on the session the Host owns, and is refused by a Host that owns none."""
    keyed: bool = False
    """Returns rows by id or cursor, deriving nothing from a Store, so it has reader threads of its own."""
    waits: bool = False
    """May wait for what it returns, so its time is not reported as slow."""


_READ = Operation(session="controller")
_KEYED = Operation(session="controller", keyed=True)
_WRITE = Operation(writes=True)

# Every operation a client sends to the Host. A write that the Host does not answer itself (`feedbax.host.daemon`) runs
# the Store method of its name, and so does a read it does not answer itself.
OPERATIONS: dict[str, Operation] = {
    "ping": _READ,
    "events": Operation(session="controller", waits=True),
    "shutdown": Operation(waits=True),
    "session_status": Operation(session="controller", venue=True),
    "session_epoch": Operation(session="none", writes=True, venue=True),
    "adopt_session": Operation(session="none", writes=True, venue=True),
    "recover_session_close": Operation(session="none", writes=True, venue=True),
    "claim_session_close": Operation(session="controller", writes=True, venue=True),
    "acknowledge_collection": Operation(writes=True, venue=True),
    "retire_runtime": _WRITE,
    "admit": _WRITE,
    "warm": _WRITE,
    "policy": _WRITE,
    "memory": _WRITE,
    "stop": _WRITE,
    "mark_satisfied": _WRITE,
    "record_put": _WRITE,
    "see": _WRITE,
    "see_all": _WRITE,
    "hold_output": _WRITE,
    "keep_success": _WRITE,
    "forget": _WRITE,
    "jobs_snapshot": _READ,
    "jobs": _READ,
    "submissions": _READ,
    "output_facts": _READ,
    "held_totals": _READ,
    "stopped_checkpoint": _READ,
    "checkpoint_for_export": _READ,
    "continuation": _READ,
    "job_frame": _READ,
    "job_log": Operation(session="controller", waits=True),
    "touched_requests": _KEYED,
    "address_requests": _KEYED,
    "record_get": _KEYED,
    "record_get_many": _KEYED,
    "activity": _KEYED,
    "bindings": Operation(),
    "ended_attempts": Operation(),
    "live_projects": Operation(),
    "job_events": Operation(),
}
WRITES = frozenset(op for op, operation in OPERATIONS.items() if operation.writes)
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
    """What a job waits for: the request ``request`` of the job ``job_id`` answered, or published as ``publication``.
    ``request`` may be left out when that job answers one request. ``items`` are the outputs of ``request`` the job
    reads, by item name; None for all of them, or when the job does not say."""

    job_id: str
    publication: str | None = None
    authenticated_completion: bool = False
    request: str | None = None
    items: tuple[str, ...] | None = None


type Custody = Literal["kept", "held", "drawn"]
"""How a job keeps the outputs of one request it answers: in the Store under a receipt, held by the Host without one,
or drawn for a view and not kept."""


@dataclass(frozen=True, slots=True)
class Job:
    id: str
    project: str
    requests: Mapping[str, Custody]
    """The requests the job answers, each with its custody."""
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
    requests: list[str]
    """The requests the event's job answers."""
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
