"""The only writer of the local job store."""

import asyncio
import contextlib
import fcntl
import hashlib
import inspect
import json
import logging
import os
import secrets
import shutil
import socket
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import get_args
from weakref import WeakValueDictionary

from feedbax._secure_fs import directory_operation
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts import job_inputs
from feedbax.contracts.execution_target import HostRuntime
from feedbax.contracts.jobs import (
    InputDamaged, ServiceStopped, WorkerLaunchFailed, WorkerLost, WorkerSpawnFailed, host_defect, job_failed,
)
from feedbax.contracts.refusal import (
    AcceleratorUnavailable, CheckoutRemoved, Place, CollectionDiffers, MessageTooLarge, ProtocolVersionDiffers, Refused, RootHeld, RunRecordDiskFull,
    RuntimeOwnedElsewhere, RuntimeStopping, VenueBusy, VenueExpired, VenueFenceUnreadable, VenueUninitialized,
)
from feedbax.host.errors import defect_reply, refused_reply
from feedbax.host.job_requests import sole_request
from feedbax.host import conversions, frames, jax_cache, live_evaluate, logs, memory
from feedbax.persistence.checkpoint_selection import CheckpointSelection
from feedbax.persistence.outputs import launch_checkpoint
from feedbax.persistence.completion import CompletionFileError, refused_error
from feedbax.persistence.store_damage import Unreadable
from feedbax.host.io import OWNER_ENV, encode, private_directory, socket_path, write_json
from feedbax.host.executor import Executor, ProcessExecutor
from feedbax.host.platform import FileChanges, ProcessExit, local_filesystem
from feedbax.host.protocol import (
    HANG_SECONDS, LIGHT_ENTRYPOINT, LIVE_STATES, MAX_RPC_BYTES, OPERATIONS, STORE_KINDS, VERSION, JsonObject, MalformedCall,
    TERMINAL_STATES, SessionCloseClaim, SessionStatus, store_roots,
)
from feedbax.host.session import SessionFence
from feedbax.host.source import host_source
from feedbax.host.store import TERMINAL, Store
from feedbax.process_state import IDLE_SECONDS, Use

_log = logging.getLogger("feedbax.host")

EVENT_LINE_LIMIT = 2 * 1024 * 1024
POLL_SECONDS = 0.20
TERM_GRACE = 2
SHUTDOWN_MODES = ("defer", "checkpoint", "force", "interrupt")
RESERVE_BYTES = 2 * 1024 * 1024
SLOW_OPERATION_SECONDS = 1.0
# Threads that answer reads, each with its own read-only connection: those of rows by id or cursor have threads of
# their own, so that none waits behind reads that derive what they return from a Store or from many jobs.
READERS = 4
KEYED_READERS = 2


@cache
def _store_parameters(op: str) -> tuple[tuple[str, object], ...]:
    """Each parameter of the Host's operation ``op`` that names Stores, with the type by which it names them."""
    target = getattr(Store, op, None) if op in OPERATIONS else None
    if not callable(target):
        return ()
    found = []
    for name, parameter in inspect.signature(target).parameters.items():
        hint = parameter.annotation
        if kinds := [kind for kind in (hint, *get_args(hint)) if kind in STORE_KINDS]:
            found.append((name, kinds[0]))
    return tuple(found)


def _named_roots(op: str, message: dict) -> set[str]:
    """The paths of the Stores a call's arguments name, by the types of its operation's parameters."""
    return {root for name, kind in _store_parameters(op) for root in store_roots(kind, message.get(name))}


def _is_keyed(op: str, message: dict) -> bool:
    """Whether a read returns rows by id or cursor, deriving nothing from a Store."""
    return OPERATIONS[op].keyed or (
        op in {"jobs", "jobs_snapshot"} and bool(message.get("job_ids") or message.get("job_id"))
        and not _named_roots(op, message)
    )


@dataclass(slots=True)
class Worker:
    pid: int
    token: str
    control: socket.socket
    profile_key: str
    profile_dir: Path
    runtime_owner: str | None
    ready: bool = False
    served: int = 0
    project: str | None = None
    retiring_since: float | None = None
    job_id: str | None = None
    data: bytes = b""
    connected: bool = True


def _missing_checkout(profile: dict) -> str | None:
    """The working directory or interpreter of a worker profile that no longer exists, the directory first."""
    cwd, interpreter = profile["cwd"], profile["interpreter"]
    if cwd is not None and not os.path.isdir(cwd):
        return cwd
    return interpreter if shutil.which(interpreter) is None else None


def _log_failure(future: Future) -> None:
    """Log the failure of work that no request awaits."""
    if not future.cancelled() and (error := future.exception()) is not None:
        _log.error("Host writer work failed.", exc_info=error)


def _runtime_inventory() -> HostRuntime:
    import jax

    try:
        backend = jax.default_backend()
        return HostRuntime(backend=backend, devices=tuple(device.device_kind for device in jax.devices(backend)))
    except RuntimeError as error:
        raise Refused(AcceleratorUnavailable(detail=str(error))) from error


@dataclass(slots=True)
class _Timing:
    """One request's operation and the sizes of its arguments, and where its time went: waiting for its thread, and
    running on it."""

    op: str = "request"
    arguments: dict[str, int] = field(default_factory=dict)
    queued: float = 0.0
    running: float = 0.0

    def report(self, request: bytes, reply: dict, encoded: bytes, seconds: float) -> str:
        """The log line of a request that took ``seconds`` from its line's arrival to its encoded reply."""
        sizes = ", ".join(f"{name} {size}" for name, size in self.arguments.items())
        value = reply.get("value")
        rows = value if isinstance(value, list) else value.get("jobs") if isinstance(value, dict) else None
        answer = (
            _failure(reply["error"]) if "error" in reply
            else f"returned {len(rows)} rows" if isinstance(rows, list) else "returned"
        )
        return (
            f"Host operation {self.op} ({sizes + '; ' if sizes else ''}{len(request)} bytes) waited "
            f"{self.queued:.2f} s for its thread, ran {self.running:.2f} s and {answer} in {len(encoded)} bytes; "
            f"{seconds:.2f} s in all."
        )


def _failure(error: dict) -> str:
    if "defect" in error:
        return f"failed with defect {error['defect']}"
    return "was refused with " + ", ".join(refusal["code"] for refusal in error["refusals"])


def _size(value) -> int:
    """The number of scalar values in an argument."""
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        return 1
    return sum(_size(item) for item in value)


_timing: ContextVar[_Timing | None] = ContextVar("feedbax_host_timing", default=None)


def _identity(path: Path) -> tuple[int, int] | None:
    """Which file or folder is at `path`, if any is."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino


def _remove(folder: Path) -> None:
    """Remove a folder the Host is done with; what is already gone, as when the Host's root is being deleted, is
    removed."""
    def failed(function, path, error: BaseException) -> None:
        if not isinstance(error, FileNotFoundError):
            raise error

    shutil.rmtree(folder, onexc=failed)


CUSTODY_SETTLED = "host/custody_settled"
"""The record of when the Host last deleted the worker files of every job that had ended: as it started, or as it
closed after its last tick. A job that ended before it has none."""


def delete_worker_files(deliveries: Path, job_id: str) -> None:
    """Delete everything in a terminal job's deliveries but their logs: what the Host wrote for its workers and what
    they wrote for the Host or for themselves."""
    job = deliveries / job_id
    # A live Evaluate's points run in its producer's deliveries, so it may have none of its own.
    if not job.exists():
        return
    for delivery in job.iterdir():
        for entry in delivery.iterdir():
            if entry.name == logs.FILE:
                continue
            if entry.is_dir() and not entry.is_symlink():
                _remove(entry)
            else:
                entry.unlink()
        if not any(delivery.iterdir()):
            delivery.rmdir()
    if not any(job.iterdir()):
        job.rmdir()


def settle_custody(store: Store, deliveries: Path) -> None:
    """At start: delete the worker files of each job that ended since the Host last settled them (`CUSTODY_SETTLED`),
    and make the held outputs equal to their records. A job the Host forgets takes its deliveries with it."""
    settled = store.record_get(CUSTODY_SETTLED)
    now = int(time.time() * 1000)
    for (job,) in store.db.execute(
        "SELECT id FROM jobs INDEXED BY jobs_by_end WHERE ended_at_ms >= ?", (0 if settled is None else settled["ended_at_ms"],),
    ).fetchall():
        delete_worker_files(deliveries, job)
    store.record_put(CUSTODY_SETTLED, {"ended_at_ms": now})
    store.held.reconcile()


class _Listener(socket.socket):
    """The Host's listening socket, which holds each connection from its accept until the Host has it. The event loop
    accepts a connection in one turn and hands it over in a later one; a server closed between the two neither serves
    nor closes it, and its client would wait on a Host that never heard of it."""

    def __init__(self, address: Path) -> None:
        super().__init__(socket.AF_UNIX, socket.SOCK_STREAM)
        self.accepted: WeakValueDictionary[int, socket.socket] = WeakValueDictionary()
        """By descriptor, the connections accepted and not handed over."""
        try:
            self.bind(str(address))
        except BaseException:
            self.close()
            raise

    def accept(self) -> tuple[socket.socket, object]:
        connection, address = super().accept()
        self.accepted[connection.fileno()] = connection
        return connection, address

    def handed(self, writer: asyncio.StreamWriter) -> None:
        self.accepted.pop(writer.get_extra_info("socket").fileno(), None)


class Host:
    """The Host's state and its threads.

    The event loop's thread does transport only: it accepts connections, answers `ping` from memory, waits in
    `events`, and passes work on. It holds no database connection and opens no file under a project Store. Reads run
    on `READERS` threads, and those of rows by id or cursor on `KEYED_READERS` others, each in one read transaction of
    its own read-only connection. Writes and the scheduler's tick run in arrival order on one writer thread, which owns
    the read-write connection and the Host's in-memory state (workers, profiles, retirement).
    """

    def __init__(
        self,
        root: Path,
        *,
        required_expiry_ms: int | None = None,
        idle_exit_seconds: float = IDLE_SECONDS,
        executor: Executor | None = None,
        lock: int | None = None,
    ):
        """`lock` is a descriptor of `host.lock` that the process starting this Host took for it; without one the
        Host takes the lock itself."""
        self.root = private_directory(root)
        self.root_identity = _identity(root)
        if not local_filesystem(root):
            raise OSError(f"Host state root must be on a local filesystem: {root}")
        self.lock = (root / "host.lock").open("a") if lock is None else os.fdopen(lock, "a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise Refused(RootHeld()) from None
        self.source = host_source()
        self.session = SessionFence.load(root)
        if required_expiry_ms is not None:
            if self.session is None or self.session.state.expires_at != required_expiry_ms / 1000:
                self.lock.close()
                raise Refused(VenueFenceUnreadable())
            if self.session.expired:
                self.lock.close()
                raise Refused(VenueExpired())
        self.address = socket_path(root)
        self.deliveries = private_directory(root / logs.DELIVERIES)
        self.frames = private_directory(root / frames.DIRECTORY)
        # A worker takes deliveries only from the Host that started it, so an earlier Host's workers need no files.
        if (root / "workers").exists():
            shutil.rmtree(root / "workers")
        self.worker_root = private_directory(root / "workers")
        self.cache = jax_cache.directory_for_host(root)
        self.executor = executor if executor is not None else ProcessExecutor(self.cache)
        self.database = root / "host.sqlite"
        self.writer = ThreadPoolExecutor(1, thread_name_prefix="feedbax-host-writer")
        self.unreadable_stores: set[str] = set()
        try:
            self.store = self.writer.submit(self._open_store).result()
            self.database_identity = _identity(self.database)
        except BaseException:
            self.writer.shutdown()
            self.lock.close()
            raise
        self.readers = ThreadPoolExecutor(READERS, thread_name_prefix="feedbax-host-reader")
        self.keyed_readers = ThreadPoolExecutor(KEYED_READERS, thread_name_prefix="feedbax-host-keyed-reader")
        self.reader = threading.local()
        # The write running on the writer thread, and when it started, for `ping`.
        self.writing: tuple[str, float] | None = None
        self.head = self.store.event_head
        self.reserve = root / "emergency.reserve"
        if not self.reserve.exists():
            with self.reserve.open("xb") as stream:
                stream.write(bytes(RESERVE_BYTES))
                stream.flush()
                os.fsync(stream.fileno())
        self.loop = asyncio.get_running_loop()
        self.changed = asyncio.Condition()
        # The size of each active job's current log, as the tick last saw it; a change wakes the log waits.
        self.log_sizes: dict[str, int] = {}
        self.logs_changed = asyncio.Condition()
        self.wake = asyncio.Event()
        self.file_changes = FileChanges(self.loop, self.wake.set)
        self.workers: dict[int, Worker] = {}
        self.requests: set[asyncio.Task] = set()
        self.connections: set[asyncio.StreamWriter] = set()
        # The open connections that hold the Host: each has made a request not marked `background`.
        self.using: set[asyncio.StreamWriter] = set()
        # False once an idle exit has closed the address: the Host then answers only the requests it accepted, and its
        # waits for events and log growth answer at once.
        self.accepting = True
        self.closing = False
        self.profiles: dict[str, dict] = {}
        self.release_owner = os.environ.get("FEEDBAX_DESKTOP_RELEASE_ROOT")
        self.interpreter = os.path.realpath(sys.executable)
        self.retiring: set[str] = set()
        self.retiring_groups: dict[str | None, dict[int, str]] = {}
        self.exiting = False
        self.shutdown_acknowledged = False
        owner = os.environ.get(OWNER_ENV)
        self.owner = None if owner is None else int(owner)
        self.owner_exit: ProcessExit | None = None
        self.owner_exited = False
        self.force_started: dict[str, float] = {}
        # The jobs delivered in this run whose worker files are not yet deleted: each is deleted once its job ends.
        self.delivered: set[str] = set()
        self.identity_errors: set[str] = set()
        self.last_clock_delta = time.time() - time.monotonic()
        self.use = Use(idle_exit_seconds)

    def _open_store(self) -> Store:
        """Open the database on the writer thread, which alone uses this connection."""
        store = Store(self.database, scratch=lambda row: self._paths(row)["scratch"])
        try:
            if ended := store.settle_place(self.root):
                _log.warning("Host database was made at another place: ended %d jobs that might still run there.", ended)
            # The record of each converted Store's conversion the Host has settled, by the Store's key.
            self.conversions = conversions.settled(store.db)
            self._settle_reached(store.db, conversions.unfinished_roots(store.db))
            self.queued_stores = conversions.QueuedStores(store.db)
            settle_custody(store, self.deliveries)
            if self.session is not None:
                self._bind_session_stream(store, self.session.state.session_id)
            elif store.db.execute("SELECT session_id FROM session_stream").fetchone()[0] is not None:
                raise Refused(VenueFenceUnreadable())
        except BaseException:
            store.db.close()
            raise
        return store

    def _reader(self) -> Store:
        """This reader thread's connection, opened by its first read. An open that fails fails that read alone, and the
        thread's next read opens again."""
        if not hasattr(self.reader, "store"):
            self.reader.store = Store.reader(self.database)
        return self.reader.store

    def _notify(self) -> None:
        """Wake the scheduler, from any thread."""
        self.loop.call_soon_threadsafe(self.wake.set)

    async def _read(self, operation, *, keyed: bool = False):
        """Run `operation(store)` on a reader thread, one of those for reads by id or cursor if `keyed`, in one read
        transaction."""
        def run():
            store = self._reader()
            with directory_operation(), store.reading():
                return operation(store)

        return await self._on(self.keyed_readers if keyed else self.readers, run)

    async def _write(self, name: str, operation, /, *args, **kwargs):
        """Run `operation` on the writer thread after the writes before it, then announce any new events."""
        def run():
            self.writing = (name, time.monotonic())
            try:
                with directory_operation():
                    result = operation(*args, **kwargs)
                # Some writes (offsets, logs) leave their transaction open; readers see only what is committed.
                if self.store.db.in_transaction:
                    self.store.db.commit()
                return result, self.store.head()
            finally:
                self.writing = None

        result, head = await self._on(self.writer, run)
        await self._advance(head)
        return result

    async def _on(self, executor: ThreadPoolExecutor, run):
        submitted = time.monotonic()
        started: list[float] = []

        def timed():
            started.append(time.monotonic())
            return run()

        try:
            return await asyncio.wrap_future(executor.submit(timed))
        finally:
            if (timing := _timing.get()) is not None and started:
                timing.queued += started[0] - submitted
                timing.running += time.monotonic() - started[0]

    @staticmethod
    def _bind_session_stream(store: Store, session_id: str) -> None:
        """Bind the database's event stream to the venue session it serves."""
        with store.db:
            store.db.execute("UPDATE session_stream SET session_id=? WHERE session_id IS NULL", (session_id,))
            if store.db.execute("SELECT session_id FROM session_stream").fetchone()[0] != session_id:
                raise ValueError("Venue Host event stream belongs to a different session.")

    def _paths(self, row: sqlite3.Row, *, delivery: int | None = None) -> dict[str, Path]:
        attempt = row["delivery"] if delivery is None else delivery
        directory = self.deliveries / row["id"] / str(attempt)
        return {
            "directory": directory,
            "event_log": directory / "events.jsonl",
            "input": directory / "input.json",
            "log": directory / logs.FILE,
            "frame": frames.path(self.frames, row["id"]),
            "scratch": directory / "scratch",
            "stop_file": directory / "stop",
        }

    def _delete_ended_worker_files(self) -> None:
        """Delete the worker files of each job delivered in this run that has ended since, on the writer thread."""
        for job in tuple(self.delivered):
            row = self.store.get(job)
            if row is None or row["state"] in TERMINAL_STATES:
                self.delivered.discard(job)
                delete_worker_files(self.deliveries, job)

    def _close_custody(self) -> None:
        """As the Host closes, on the writer thread: delete the worker files of the jobs ended since the last tick, and
        record that none is left (`CUSTODY_SETTLED`)."""
        now = int(time.time() * 1000)
        self._delete_ended_worker_files()
        if not self.delivered:
            self.store.record_put(CUSTODY_SETTLED, {"ended_at_ms": now})

    def _forget(self, store_id: str, attempts: list[str], aged: tuple[str, ...] | list[str] = ()) -> dict:
        """Forget the jobs whose results left the Store, or that made none and are past the keep period
        (`Store.forget`), and delete their deliveries and frames."""
        result = self.store.forget(store_id, attempts, aged)
        self._remove_files(result["forgotten"])
        self._notify()
        return result

    def _remove_files(self, jobs: list[str]) -> None:
        """Delete the deliveries and frames of the jobs the Host forgot."""
        for job in jobs:
            _remove(self.deliveries / job)
            frames.path(self.frames, job).unlink(missing_ok=True)

    def _see(self, job_ids: list[str]) -> list[str]:
        """Mark the jobs seen (`Store.see`), and delete the files of those the Host forgot as it did."""
        return self._seeing(lambda: self.store.see(job_ids))

    def _see_all(self, project: str | None) -> list[str]:
        """Mark every ended job of ``project`` seen (`Store.see_all`), and delete the files of those the Host forgot as
        it did."""
        return self._seeing(lambda: self.store.see_all(project))

    def _seeing(self, see: Callable[[], list[str]]) -> list[str]:
        """Run a Dismiss, and delete the files of the jobs naming no Store that it removed (`Store._remove_unstored`)."""
        unstored = {job for (job,) in self.store.db.execute(
            "SELECT id FROM jobs INDEXED BY jobs_unstored_seen WHERE store_id IS NULL AND seen_at_ms IS NOT NULL"
        )}
        marked = see()
        self._remove_files([job for job in unstored if self.store.get(job) is None])
        self._notify()
        return marked

    def _profile(self, launch: dict, slot: str, runtime_owner: str | None = None) -> tuple[str, dict]:
        interpreter = launch["argv"][0] if launch["warm_entrypoint"] else sys.executable
        profile = {
            "interpreter": interpreter,
            "cwd": launch["cwd"],
            "env": launch["env"],
            "preload": launch["preload"],
            "warm_entrypoint": launch["warm_entrypoint"],
            "slot": slot,
            "runtime_owner": runtime_owner,
        }
        if slot == "light" and launch["warm_entrypoint"] == LIGHT_ENTRYPOINT:
            payload = launch["payload"]
            profile["light_affinity"] = [payload["project_id"], payload["manifest_root"]]
        return hashlib.sha256(encode(profile)).hexdigest(), profile

    def _spawn(self, key: str, profile: dict) -> Worker:
        token = secrets.token_hex(16)
        profile_dir = private_directory(self.worker_root / token)
        ours, theirs = socket.socketpair()
        try:
            pid = self.executor.start(profile, profile_dir, token, theirs)
        except BaseException:
            ours.close()
            _remove(profile_dir)
            raise
        worker = Worker(pid, token, ours, key, profile_dir, profile["runtime_owner"])
        self.workers[pid] = worker
        self.loop.call_soon_threadsafe(self._listen, worker)
        return worker

    def _listen(self, worker: Worker) -> None:
        """On the loop: pass the worker's control reports to the writer thread until its control closes."""
        if worker.connected:
            self.loop.add_reader(worker.control.fileno(), self._worker_ready, worker)

    def _worker_ready(self, worker: Worker) -> None:
        try:
            data = worker.control.recv(4096)
        except OSError:
            data = b""
        if not data:
            self.loop.remove_reader(worker.control.fileno())
        self.writer.submit(self._worker_report, worker, data).add_done_callback(_log_failure)

    def _worker_report(self, worker: Worker, data: bytes) -> None:
        if not data:
            self._close_control(worker)
        else:
            worker.data += data
            *lines, worker.data = worker.data.split(b"\n")
            for line in lines:
                report = json.loads(line)
                # A ready report sent before the Host's last delivery reached the worker is stale.
                if report["kind"] == "ready" and report["served"] == worker.served:
                    worker.ready, worker.project = True, report["project"]
        self._notify()

    def _close_control(self, worker: Worker) -> None:
        """On the writer thread: stop using the worker's control; the loop closes it."""
        if worker.connected:
            worker.connected = False
            self.loop.call_soon_threadsafe(self._release_control, worker.control)

    def _release_control(self, control: socket.socket) -> None:
        if control.fileno() >= 0:
            self.loop.remove_reader(control.fileno())
            control.close()

    def warm(self, launch: dict, runtime_owner: str | None = None) -> None:
        if runtime_owner is not None and (
            not isinstance(runtime_owner, str) or runtime_owner != os.path.realpath(launch["argv"][0])
        ):
            raise MalformedCall("Warm runtime owner differs from its interpreter.")
        if runtime_owner in self.retiring or self.exiting:
            raise Refused(RuntimeStopping())
        if launch["warm_entrypoint"]:
            key, profile = self._profile(launch, "compute", runtime_owner)
            self.profiles.pop(key, None)
            self.profiles[key] = profile
        self._notify()

    def _trim_pool(self) -> None:
        """After assigning: keep, for each profile, a worker for each of its running jobs and each ready job a free
        slot could take, or one when it has none, and close the other idle workers.

        A worker between the end of its delivery and its ready report is busy: it is counted and never closed. The
        idle workers kept are those any project may use, then those that have served most.
        """
        running: dict[str, int] = {}
        idle: dict[str, tuple[list[Worker], list[Worker]]] = {}
        for worker in self.workers.values():
            if not worker.connected:
                continue
            if worker.job_id is not None:
                running[worker.profile_key] = running.get(worker.profile_key, 0) + 1
            else:
                busy, free = idle.setdefault(worker.profile_key, ([], []))
                (busy if worker.served and not worker.ready else free).append(worker)
        # Ready jobs can only raise what a profile keeps: read them only when an idle worker would otherwise close.
        if not any(len(free) > max(1 - running.get(key, 0) - len(busy), 0) for key, (busy, free) in idle.items()):
            return
        waiting: dict[str, int] = {}
        for row in self.store.ready():
            key = self._profile(json.loads(row["launch"]), row["slot"], self._runtime(json.loads(row["data"])))[0]
            waiting[key] = waiting.get(key, 0) + 1
        for key, (busy, free) in idle.items():
            kept = max(max(running.get(key, 0) + waiting.get(key, 0), 1) - running.get(key, 0) - len(busy), 0)
            ordered = sorted(free, key=lambda worker: (worker.project is None, worker.served))
            for extra in ordered[: max(len(ordered) - kept, 0)]:
                self._close_control(extra)

    def _maintain_pool(self) -> None:
        pending = {worker.profile_key for worker in self.workers.values() if worker.connected}
        # Keep one imported worker per recently used environment. Drop unused profiles
        # before they can grow resident memory with the number of opened projects.
        while len(self.profiles) > 4:
            expired = next(iter(self.profiles))
            del self.profiles[expired]
            for worker in self.workers.values():
                if worker.profile_key == expired and worker.job_id is None:
                    self._close_control(worker)
        for key, profile in self.profiles.items():
            if key not in pending:
                try:
                    self._spawn(key, profile)
                except OSError as error:
                    _log.warning("Could not prewarm a worker with %s: %s", profile["interpreter"], error)
                    self.profiles.pop(key)
                    break

    def _retire_runtime(self, runtime: str, release: str, mode: str) -> dict:
        if not Path(release).is_absolute() or not Path(runtime).is_relative_to(release) or mode not in SHUTDOWN_MODES:
            raise MalformedCall("Invalid installed runtime retirement.")
        owned = self.release_owner == release and self.interpreter == runtime
        if self.interpreter == runtime and self.release_owner is not None and not owned:
            raise Refused(RuntimeOwnedElsewhere())
        result = self._retire(runtime, mode, owned=owned)
        self._notify()
        return result

    async def _shutdown(self, mode: str) -> dict:
        """End the whole Host's jobs and workers, then reply; the Host exits once the reply is delivered."""
        if mode not in SHUTDOWN_MODES:
            raise MalformedCall(f"Unknown shutdown mode: {mode}")
        jobs = None
        while (result := await self._write("shutdown", self._retire, None, mode, owned=True))["status"] == "settling":
            jobs = jobs or result["jobs"]
            self._notify()
            await asyncio.sleep(POLL_SECONDS)
        if result["status"] == "deferred":
            return result
        return result | {"jobs": jobs or [], "pid": os.getpid()}

    def _retire(self, runtime: str | None, mode: str, *, owned: bool) -> dict:
        """Take one step toward ending the jobs and workers of `runtime`, or of the whole Host when it is None.

        The Host exits once the whole Host is retired: when `runtime` is None, or when it owns `runtime` and no
        other runtime has live jobs.
        """
        rows = self.store.db.execute(
            """SELECT id, state, data, worker_pid, worker_token FROM jobs
               WHERE state IN (?, ?, ?, ?) OR worker_pid IS NOT NULL""",
            LIVE_STATES,
        )
        matching, jobs = set(), []
        foreign = False
        for row in rows:
            if runtime is None or self._runtime(json.loads(row["data"])) == runtime:
                matching.add(row["id"])
                if row["state"] in LIVE_STATES:
                    jobs.append(row["id"])
                    if row["worker_pid"] is not None:
                        self.retiring_groups.setdefault(runtime, {})[row["worker_pid"]] = row["worker_token"]
            elif row["state"] in LIVE_STATES:
                foreign = owned
        if (mode == "defer" and jobs) or (foreign and mode != "interrupt"):
            return {"status": "deferred", "jobs": jobs, "foreign": foreign}
        whole_host = runtime is None or (owned and not foreign)
        if runtime is None:
            self.exiting = True
        else:
            self.retiring.add(runtime)
        if jobs:
            self.store.stop(jobs, mode, service=True)
        for key, profile in tuple(self.profiles.items()):
            if whole_host or profile.get("runtime_owner") == runtime:
                del self.profiles[key]
        remaining = [
            worker for worker in self.workers.values()
            if whole_host or worker.job_id in matching
            or (worker.job_id is None and worker.runtime_owner == runtime)
        ]
        for worker in remaining:
            if worker.job_id is None:
                self._close_control(worker)
                now = time.monotonic()
                if worker.retiring_since is None or now - worker.retiring_since >= TERM_GRACE:
                    sent, _ = self.executor.signal(
                        worker.pid, worker.token, escalate=worker.retiring_since is not None,
                    )
                    if sent and worker.retiring_since is None:
                        worker.retiring_since = now
            elif worker.job_id not in jobs:
                self.executor.signal(worker.pid, worker.token, escalate=True)
        groups = self.retiring_groups.get(runtime, {})
        for pid, token in tuple(groups.items()):
            verdict, _ = self.executor.verify(pid, token)
            if verdict == "gone":
                del groups[pid]
            elif verdict == "verified" and not jobs:
                self.executor.signal(pid, token, escalate=True)
        if jobs or remaining or groups:
            return {"status": "settling", "jobs": jobs}
        self.retiring_groups.pop(runtime, None)
        if whole_host:
            self.exiting = True
        else:
            self.retiring.discard(runtime)
        return {"status": "exiting" if whole_host else "released", "jobs": []}

    def _abandonment(self) -> str | None:
        """Why no client will use this Host or its jobs again, if none will.

        Its root is gone from its path, so no client can reach it; or its database is, as when a deletion of the root
        was interrupted, so no later Host could take over its jobs; or the process that owns it has exited.
        """
        if _identity(self.root) != self.root_identity:
            return f"Host root {self.root} was removed"
        if _identity(self.database) != self.database_identity:
            return f"Host database {self.database} was removed"
        if self.owner_exited:
            return f"Host owner {self.owner} exited"
        return None

    def _working(self) -> bool:
        """On the writer thread: whether the Host has a job, a worker serving one, or a retirement settling."""
        return bool(
            self.retiring_groups
            or any(worker.job_id is not None for worker in self.workers.values())
            or self.store.db.execute(
                "SELECT 1 FROM jobs WHERE state IN (?, ?, ?, ?) LIMIT 1", LIVE_STATES,
            ).fetchone() is not None
        )

    def _idle(self, working: bool) -> bool:
        """Whether this Host has outlived its use, by the idle rule: it has had no work and no client for the idle
        period. A Host that decides so is stopping from then on.

        Only an ownerless Host outside a venue ends this way. An owned Host ends with its owner, and a venue's
        watchdog keeps its Host until the venue's cutoff.
        """
        if self.owner is not None or self.session is not None:
            return False
        if working:
            self.use.used()
            return False
        if self.use.idle_in() > 0:
            return False
        self.exiting = True
        return True

    def _watch_owner(self) -> None:
        if self.owner is None:
            return
        try:
            self.owner_exit = ProcessExit(self.owner)
        except ProcessLookupError:
            self.owner_exited = True
            return
        self.loop.add_reader(self.owner_exit.fileno(), self._owner_ended)

    def _owner_ended(self) -> None:
        assert self.owner_exit is not None
        self.loop.remove_reader(self.owner_exit.fileno())
        self.owner_exited = True
        self._notify()

    def _end_all_workers(self) -> None:
        groups = {worker.pid: worker.token for worker in self.workers.values()}
        groups.update((row["worker_pid"], row["worker_token"]) for row in self.store.active())
        for pid, token in groups.items():
            self.executor.signal(pid, token, escalate=True)

    @staticmethod
    def _runtime(data: dict) -> str | None:
        runtime = data.get("runtime")
        return os.path.realpath(runtime) if isinstance(runtime, str) else None

    def _light_busy(self, key: str) -> bool:
        if any(worker.profile_key == key and worker.job_id is not None for worker in self.workers.values()):
            return True
        # A worker recovered after daemon restart has no control socket here.
        for active in self.store.active():
            if active["slot"] != "light" or active["worker_pid"] in self.workers:
                continue
            launch = json.loads(active["launch"])
            if launch["warm_entrypoint"] == LIGHT_ENTRYPOINT and self._profile(
                launch, "light", self._runtime(json.loads(active["data"])),
            )[0] == key:
                return True
        return False

    def _assign(self, row: sqlite3.Row) -> None:
        if (
            self.exiting or (self.session is not None and not self.session.accepts_work)
            or self._runtime(json.loads(row["data"])) in self.retiring
        ):
            return
        launch = json.loads(row["launch"])
        key, profile = self._profile(launch, row["slot"], self._runtime(json.loads(row["data"])))
        if "light_affinity" in profile and self._light_busy(key):
            return
        delivered = ended = None
        try:
            inputs = self.store.inputs(row)
            if inputs.kind is not None:
                delivered = self.store.delivered(row, inputs)
                if inputs.kind == "light" and self.store.exclude_empty_light(row, delivered.origins):
                    return
                ended = self.store.ended_without(row, delivered.origins)
                self.store.verify_delivered(row, delivered)
        except CompletionFileError:
            with self.store.db:
                self.store.finished(row, job_failed(InputDamaged(), outcome="blocked"))
            return
        except Unreadable as unreadable:
            with self.store.db:
                self.store.finished(row, {"outcome": "blocked", "error": refused_error(unreadable)})
            return
        if ended is not None:
            with self.store.db:
                self.store.finished(row, job_failed(ended.within(Place(path="/inputs")), outcome="blocked"))
            return
        if self.session is not None and not self.session.accepts_work:
            return
        if launch["warm_entrypoint"]:
            self.profiles.pop(key, None)
            self.profiles[key] = profile
        project = launch.get("project_root")
        project = os.path.realpath(project) if project is not None else None
        candidates = [
            candidate for candidate in self.workers.values()
            if candidate.profile_key == key and candidate.job_id is None and candidate.connected
            and candidate.project in (None, project)
        ]
        # A worker that has served a delivery takes another only once it has reported ready since;
        # until then it may still retire. One that has served none may take its first while importing.
        worker = next((candidate for candidate in candidates if candidate.ready), None) or next(
            (candidate for candidate in candidates if candidate.served == 0), None,
        )
        if worker is None and candidates:
            return
        if worker is None:
            if (gone := _missing_checkout(profile)) is not None:
                with self.store.db:
                    self.store.finished(row, job_failed(CheckoutRemoved(path=gone)))
                return
            try:
                worker = self._spawn(key, profile)
            except OSError as error:
                with self.store.db:
                    _log.warning("The worker of job %s could not start: %s", row["id"], error)
                    self.store.finished(row, job_failed(WorkerSpawnFailed()))
                return
        delivery = row["delivery"] + 1
        paths = self._paths(row, delivery=delivery)
        # A crash before the assignment transaction can leave only unclaimed files.
        # No worker has received this delivery, so those bytes can be overwritten.
        paths["scratch"].mkdir(parents=True, exist_ok=True)
        paths["held"] = self.store.held.root
        write_json(paths["input"], launch["payload"])
        data = json.loads(row["data"])
        bound_inputs_sha256 = None
        if delivered is not None:
            paths["bound_inputs"] = paths["directory"] / "bound-inputs.json"
            bound_inputs = job_inputs.delivery(delivered)
            bound_inputs_sha256 = hashlib.sha256(encode(bound_inputs)).hexdigest()
            write_json(paths["bound_inputs"], bound_inputs)
        live_evaluate_sha256 = None
        owner = live_evaluate.choose_evaluation(self.store.db, row) if sole_request(row).startswith("train:") else None
        if owner is not None:
            evaluation_launch = json.loads(owner["launch"])
            reader = launch_checkpoint(sole_request(owner), evaluation_launch["payload"])
            selection = CheckpointSelection.of(reader[1]) if reader is not None else None
            assert selection is not None
            assignment = {
                "evaluation_job_id": owner["id"],
                "producer_job_id": row["id"],
                "producer_delivery": delivery,
                "launch": evaluation_launch["payload"],
                "updates": list(selection.coordinates),
                "stop_file": str(self._paths(owner, delivery=0)["stop_file"]),
                "placement": json.loads(owner["data"])["placement_detail"],
            }
            paths["live_evaluate"] = paths["directory"] / "live-evaluate.json"
            live_evaluate_sha256 = hashlib.sha256(encode(assignment)).hexdigest()
            write_json(paths["live_evaluate"], assignment)
        if self.session is not None and not self.session.accepts_work:
            return
        with self.store.db:
            if owner is not None:
                self.store.db.execute(
                    "INSERT INTO live_evaluations VALUES (?, ?, ?)", (owner["id"], row["id"], delivery),
                )
                self.store.append(owner, live_evaluate.DELEGATION_EVENT, {
                    "producer_job_id": row["id"], "producer_delivery": delivery,
                    "assignment_sha256": live_evaluate_sha256,
                })
            self.store.db.execute(
                """UPDATE jobs SET state='assigned', delivery=?, worker_pid=?, worker_token=?,
                   event_offset=0, bound_inputs_sha256=? WHERE id=?""",
                (delivery, worker.pid, worker.token, bound_inputs_sha256, row["id"]),
            )
            if not worker.ready:
                data = {"phase": "importing" if launch["warm_entrypoint"] else "starting"}
                self.store.ingest(row, "phase", data)
        worker.job_id = row["id"]
        worker.ready = False
        worker.served += 1
        self._notify()
        message = encode(
            {
                "job_id": row["id"],
                "paths": {name: str(path) for name, path in paths.items()},
                "argv": launch["argv"],
                "store_root": json.loads(row["data"]).get("manifest_root"),
                "project_root": launch.get("project_root"),
                "environment_root": launch.get("environment_root"),
                "entrypoint": launch["warm_entrypoint"],
                "requests": {
                    request: {"custody": answer["custody"], "attempt": answer["attempt"]}
                    for request, answer in self.store.requests(row["id"]).items()
                },
                "bound_inputs_sha256": bound_inputs_sha256,
                "live_evaluate_sha256": live_evaluate_sha256,
                "attempt": {name: data[name] for name in ("target", "predecessor") if data.get(name) is not None},
                "startup_log": str(worker.profile_dir / "startup.log"),
                "expires_at": self.session.state.expires_at if self.session is not None else None,
            }
        )
        try:
            worker.control.settimeout(0.05)
            worker.control.sendall(message)
        except OSError:
            self._close_control(worker)

    def _read_job_events(self, row: sqlite3.Row, paths: dict[str, Path]) -> bool:
        """Read complete worker events. Return true while more remain."""
        try:
            stream = paths["event_log"].open("rb")
        except FileNotFoundError:
            return False
        with stream:
            stream.seek(row["event_offset"])
            for _ in range(256):
                start = stream.tell()
                raw = stream.readline(EVENT_LINE_LIMIT + 1)
                if not raw:
                    break
                terminal = False
                if len(raw) > EVENT_LINE_LIMIT:
                    while raw and not raw.endswith(b"\n"):
                        raw = stream.readline(EVENT_LINE_LIMIT + 1)
                    if not raw:
                        break
                    self._event_error(row, ValueError("Worker event exceeds size limit."))
                elif not raw.endswith(b"\n"):
                    break
                else:
                    try:
                        event = json.loads(raw)
                        kind, data = event["kind"], event["data"]
                        if not isinstance(kind, str) or not isinstance(data, dict):
                            raise TypeError("Worker event must have a string kind and object data.")
                        if kind == "revoked":
                            break
                        if start == 0 and (
                            kind != "accepted" or data.get("token") != row["worker_token"]
                        ):
                            raise ValueError(
                                "Worker event log lacks the recorded acceptance token."
                            )
                        if kind == "publication" and (
                            not isinstance(data.get("key"), str) or not data["key"]
                        ):
                            raise ValueError("Publication event must name its key.")
                        if kind == "terminal":
                            if data.get("outcome") not in ("succeeded", "stopped", "failed", "interrupted"):
                                raise ValueError("Invalid terminal outcome.")
                            row = self.store.get(row["id"])
                        self.store.ingest(row, kind, data)
                        terminal = kind == "terminal"
                    except (KeyError, TypeError, ValueError) as error:
                        self._event_error(row, error)
                self.store.db.execute(
                    "UPDATE jobs SET event_offset=? WHERE id=?", (stream.tell(), row["id"])
                )
                if terminal:
                    break
            else:
                self._notify()
                return True
        return False

    def _event_error(self, row: sqlite3.Row, error: Exception) -> None:
        """Record that the worker of `row` wrote an event the Host cannot read, a defect, which fails a job that
        reports success."""
        failure = host_defect(error, f"reading an event of job {row['id']}")
        self.store.db.execute("UPDATE jobs SET event_error=? WHERE id=?", (json.dumps(failure), row["id"]))
        self._host_line(row, f"Defect {failure['defect']}: {error}")

    def _host_line(self, row: sqlite3.Row, line: str) -> None:
        """Append one of the Host's lines about a job to the log of its delivery."""
        logs.append(self._paths(row)["log"], line)

    def _deliver_stop(self, row: sqlite3.Row, paths: dict[str, Path]) -> None:
        if row["stop_mode"] == "checkpoint" and not paths["stop_file"].exists():
            write_json(paths["stop_file"], {"job_id": row["id"]})
        if row["stop_mode"] not in ("force", "interrupt"):
            return
        now = time.monotonic()
        job_id = row["id"]
        started = self.force_started.get(job_id)
        if started is not None and now - started < TERM_GRACE:
            return
        sent, error = self.executor.signal(row["worker_pid"], row["worker_token"], escalate=started is not None)
        if error is not None and job_id not in self.identity_errors:
            self.identity_errors.add(job_id)
            self._host_line(row, error)
        if sent:
            self.force_started[job_id] = now if started is None else started

    def _lost_worker(self, row: sqlite3.Row, paths: dict[str, Path], *, recovering: bool) -> None:
        log = paths["event_log"]
        revoked = write_json(log, {"kind": "revoked", "data": {}}, exclusive=True)
        if not revoked:
            with log.open("rb") as stream:
                revoked = json.loads(stream.readline())["kind"] == "revoked"
        if revoked:
            if row["stop_mode"] == "interrupt":
                self.store.finished(row, job_failed(ServiceStopped(), outcome="interrupted"))
            elif row["stop_mode"] is not None:
                self.store.finished(row, {"outcome": "stopped"})
            elif recovering or row["delivery"] < 2:
                self.store.db.execute(
                    "UPDATE jobs SET state='queued', worker_pid=NULL, worker_token=NULL, phase=NULL WHERE id=?",
                    (row["id"],),
                )
            else:
                self.store.finished(row, job_failed(WorkerLaunchFailed()))
            return
        # A launcher can append its last event between our first read and the process check.
        if self._read_job_events(row, paths):
            return
        current = self.store.get(row["id"])
        if current["outcome"] is None:
            outcome = (
                {"outcome": "stopped"}
                if row["stop_mode"] == "force"
                else job_failed(ServiceStopped(), outcome="interrupted")
                if row["stop_mode"] == "interrupt"
                else job_failed(WorkerLost(), outcome="interrupted")
            )
            self.store.finished(current, outcome)

    def _observe(self, row: sqlite3.Row, paths: dict[str, Path], *, recovering: bool) -> None:
        """Follow one active job. A delivery folder that is absent holds no worker's acceptance, so it is made again
        and the job read as a delivery no worker took."""
        if not paths["directory"].is_dir():
            paths["directory"].parent.mkdir(exist_ok=True)
            paths["directory"].mkdir(exist_ok=True)
        with self.store.db:
            if self._read_job_events(row, paths):
                return
            current = self.store.get(row["id"])
            if current["outcome"] is not None:
                return
            self._deliver_stop(current, paths)
            worker = self.workers.get(row["worker_pid"])
            if worker is not None and not self.executor.exited(worker.pid) and not recovering:
                return
            verdict, error = self.executor.verify(row["worker_pid"], row["worker_token"])
            if recovering and not paths["event_log"].exists():
                self._lost_worker(current, paths, recovering=True)
            elif verdict == "gone":
                self._lost_worker(current, paths, recovering=recovering)
            elif verdict == "unverifiable" and row["id"] not in self.identity_errors:
                self.identity_errors.add(row["id"])
                self._host_line(row, error)

    def _tick(self, *, recovering: bool = False) -> None:
        self._settle_reached(self.store.db, self.queued_stores.roots())
        for stopped in self.store.stopping_live_evaluations():
            stop = self._paths(stopped, delivery=0)["stop_file"]
            if not stop.exists():
                stop.parent.mkdir(parents=True, exist_ok=True)
                write_json(stop, {"job_id": stopped["id"]})
        for pid, worker in tuple(self.workers.items()):
            if self.executor.exited(pid):
                self._close_control(worker)
                if self.executor.verify(pid, worker.token)[0] != "gone":
                    continue
                self.workers.pop(pid)
                if worker.served == 0:
                    self.profiles.pop(worker.profile_key, None)
                _remove(worker.profile_dir)
                threading.Thread(target=jax_cache.at(self.cache).collect, name="jax-cache", daemon=True).start()
        active = self.store.active()
        for row in active:
            try:
                self._observe(row, self._paths(row), recovering=recovering)
            except sqlite3.Error:
                raise
            except Exception as error:
                if self._abandonment() is not None:
                    raise
                with self.store.db:
                    self.store.finished(
                        self.store.get(row["id"]), {"outcome": "failed", "error": host_defect(error, f"observing job {row['id']}")},
                    )
        self._answer_claims()
        live = {row["id"] for row in self.store.active()}
        self.delivered.update(row["id"] for row in active)
        self._delete_ended_worker_files()
        if self.store.held.due():
            self.store.held.release()
        for worker in self.workers.values():
            if worker.job_id is not None and worker.job_id not in live:
                state = self.store.get(worker.job_id)["state"]
                worker.job_id = None
                if state != "succeeded" or worker.profile_key not in self.profiles:
                    self._close_control(worker)
        self.store.resolve_completions()
        if self.session is None or self.session.accepts_work:
            self.store.deferred.settle()
        for row in self.store.ready():
            self._assign(row)
        self._trim_pool()
        running = self.store.active()
        if recovering:
            for row in running:
                launch = json.loads(row["launch"])
                if launch["warm_entrypoint"]:
                    key, profile = self._profile(launch, row["slot"], self._runtime(json.loads(row["data"])))
                    self.profiles[key] = profile
        if self.session is None or self.session.accepts_work:
            self._maintain_pool()
        self.file_changes.watch(
            {
                self._paths(row)[name]
                for row in running
                for name in ("directory", "event_log", "log")
            }
        )
        sizes = {}
        for row in running:
            with contextlib.suppress(FileNotFoundError):
                sizes[row["id"]] = self._paths(row)["log"].stat().st_size
        if sizes != self.log_sizes:
            asyncio.run_coroutine_threadsafe(self._logs_grew(sizes), self.loop)
        live_ids = {row["id"] for row in running}
        self.delivered |= live_ids
        self.force_started = {
            key: value for key, value in self.force_started.items() if key in live_ids
        }
        self.identity_errors.intersection_update(live_ids)
        self.executor.hold_awake(bool(running))
        delta = time.time() - time.monotonic()
        if delta - self.last_clock_delta > 2:
            with self.store.db:
                for row in running:
                    self.store.append(
                        row, "host_resumed", {"seconds": delta - self.last_clock_delta}
                    )
        self.last_clock_delta = delta

    def _answer_claims(self) -> None:
        """Answer the memory claims that can be answered now, in the order they were asked."""
        rows = self.store.memory_claims()
        claims = [
            memory.Claim(row["job"], row["need"], row["least"], row["granted"], row["device_limit"]) for row in rows
        ]
        answers = memory.decide(memory.pool(self.store.memory_limit(), claims), claims)
        for row in rows:
            if (answer := answers.get(row["job"])) is None:
                continue
            job = self.store.get(row["job"])
            reply: JsonObject = {"claim": row["claim"]}
            if isinstance(answer, memory.Refused):
                reply["refused"] = {"needed": answer.needed, "budget": answer.budget}
            else:
                reply["bytes"] = answer
            write_json(self._paths(job)["directory"] / memory.GRANT_FILE, reply)
            self.store.answer_claim(row["job"], None if isinstance(answer, memory.Refused) else answer)

    def _step(self, recovering: bool) -> bool:
        """On the writer thread: one tick of the scheduler, and whether the Host is still working."""
        self._tick(recovering=recovering)
        return self._working()

    async def _schedule(self) -> bool:
        """Run the scheduler until the Host ends, and whether it ended by the idle rule."""
        recovering = True
        while not self.shutdown_acknowledged:
            self.wake.clear()
            if (abandonment := self._abandonment()) is not None:
                _log.info("%s; exiting.", abandonment)
                return False
            try:
                working = await self._write("tick", self._step, recovering)
            except sqlite3.OperationalError as error:
                if error.sqlite_errorcode != sqlite3.SQLITE_FULL or not self.reserve.exists():
                    raise
                self.reserve.unlink()
                _log.warning("Released host emergency disk reserve after SQLite reported a full disk.")
                continue
            recovering = False
            if self._idle(working):
                _log.info("No job or client for %g s; exiting.", self.use.period)
                return True
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=POLL_SECONDS)
            except TimeoutError:
                pass
        return False

    async def _advance(self, head: int) -> None:
        """Wake the event waits once the writer has committed events past those already announced."""
        if head > self.head:
            self.head = head
            async with self.changed:
                self.changed.notify_all()

    async def _logs_grew(self, sizes: dict[str, int]) -> None:
        async with self.logs_changed:
            self.log_sizes = sizes
            self.logs_changed.notify_all()

    async def _job_log(self, job_id: str, start: int | None = None, limit: int = logs.LIMIT, wait: float = 0) -> dict:
        """At most `limit` bytes of a job's log (`logs.read`). With `start` and `wait`, waits up to `wait` seconds for
        the log to grow past `start` when it has not."""
        if not isinstance(job_id, str) or "/" in job_id or job_id in {"", ".", ".."}:
            raise MalformedCall("Invalid job ID.")
        if not 1 <= limit <= logs.LIMIT or not 0 <= wait <= 60 or (start is not None and start < 0):
            raise MalformedCall("Invalid log start, limit, or wait.")
        directory = self.deliveries / job_id
        deadline = self.loop.time() + wait
        while True:
            seen = self.log_sizes.get(job_id)
            page = await self._on(self.readers, lambda: logs.read(directory, start, limit))
            if start is None or page["end"] > start or not self.accepting or self.loop.time() >= deadline:
                return page
            async with self.logs_changed:
                try:
                    await asyncio.wait_for(
                        self.logs_changed.wait_for(
                            lambda seen=seen: self.log_sizes.get(job_id) != seen or not self.accepting,
                        ),
                        max(0, deadline - self.loop.time()),
                    )
                except TimeoutError:
                    return await self._on(self.readers, lambda: logs.read(directory, start, limit))

    async def _events(self, after: dict, projects: list[str], limit: int, wait: float) -> dict:
        if not 1 <= limit <= 1024 or not 0 <= wait <= 60 or len(projects) > 512:
            raise MalformedCall("Invalid event limit, wait, or project filter.")
        deadline = self.loop.time() + wait
        while True:
            page = await self._read(lambda store: store.events(after, projects, limit), keyed=True)
            if "read_again" in page or page["events"] or not self.accepting or self.loop.time() >= deadline:
                return page
            seen = page["head"]["position"]
            async with self.changed:
                try:
                    await asyncio.wait_for(
                        self.changed.wait_for(lambda seen=seen: self.head > seen or not self.accepting),
                        max(0, deadline - self.loop.time()),
                    )
                except TimeoutError:
                    return await self._read(lambda store: store.events(after, projects, limit), keyed=True)

    @staticmethod
    def _collection_receipts(store: Store, job_id: str | None = None) -> dict[str, str]:
        """Each terminal attempt's evidence: its success receipt, or else its Train entry."""
        query = f"""SELECT id, CASE WHEN state='succeeded' THEN (
                              SELECT json_extract(r.outcome, '$.receipt') FROM job_requests r WHERE r.job = jobs.id
                          ) ELSE train_entry END AS evidence
                   FROM jobs WHERE state IN {TERMINAL} AND evidence IS NOT NULL"""
        rows = (
            store.db.execute(query + " ORDER BY seq") if job_id is None
            else store.db.execute(query + " AND id=?", (job_id,))
        )
        return {row["id"]: ContentObjectRef.model_validate(json.loads(row["evidence"])).sha256 for row in rows}

    def _session_status(self, store: Store, fence: SessionFence) -> SessionStatus:
        state = fence.state
        live = [row["id"] for row in store.db.execute(
            "SELECT id FROM jobs WHERE state IN (?, ?, ?, ?) ORDER BY seq", LIVE_STATES,
        )]
        idle = store.db.execute("SELECT max(ended_at_ms) FROM jobs").fetchone()[0] if not live else None
        return {
            "session_id": state.session_id, "stream_id": self.store.instance,
            "operator": state.operator, "epoch": state.epoch,
            "expires_at": state.expires_at, "closing": state.closing, "expired": fence.expired,
            "live_jobs": live,
            "idle_since_ms": idle,
            "pending": {
                job: digest for job, digest in self._collection_receipts(store).items()
                if state.collections.get(job) != digest
            },
            "collections": state.collections.copy(),
        }

    def _acknowledge_collection(self, fence: SessionFence, job_id: str, sha256: str) -> None:
        if not isinstance(job_id, str):
            raise MalformedCall("Collection acknowledgement requires a job ID.")
        digest = self._collection_receipts(self.store, job_id).get(job_id)
        if digest is None or digest != sha256:
            raise Refused(CollectionDiffers())
        fence.acknowledge_collection(job_id, digest)

    def _claim_session_close(self, fence: SessionFence) -> SessionCloseClaim:
        if fence.expired:
            raise Refused(VenueExpired())
        if not fence.state.closing:
            status = self._session_status(self.store, fence)
            if status["live_jobs"] or status["pending"]:
                raise Refused(VenueBusy())
        return fence.claim_close()

    async def _call(self, message: dict):
        if message.pop("version") != VERSION:
            raise Refused(ProtocolVersionDiffers(expected=VERSION))
        op = message.pop("op")
        access = message.pop("session", None)
        fence = self.session
        permit = None
        if (operation := OPERATIONS.get(op)) is None:
            raise MalformedCall(f"Unknown host operation: {op}")
        if fence is None:
            if access is not None or operation.venue:
                raise Refused(VenueUninitialized())
        elif op == "ping" and access is None:
            return {"stopping": self.exiting}
        elif operation.session != "none":
            permit = partial(_permit, fence, access, op, message)
            permit()
            if op == "session_status":
                return await self._read(lambda store: self._session_status(store, fence))
        for root in _named_roots(op, message):
            await self._settle_conversion(root)
        if operation.writes:
            write = _WRITERS[op](self, message, fence) if op in _WRITERS else partial(self._store_write, op, message)

            def permitted():
                # An adoption or a close can run between the request's arrival and its turn on the writer.
                if permit is not None:
                    permit()
                return write()

            return await self._write(op, permitted)
        match op:
            case "job_frame":
                return await self._read(lambda store: frames.latest(store.db, self.frames, **message))
            case "job_log":
                return await self._job_log(**message)
            case "ping":
                identity: JsonObject = {"stream_id": self.store.instance}
                if message.get("include_runtime") is True:
                    runtime = await asyncio.to_thread(_runtime_inventory)
                    identity["runtime"] = runtime.model_dump(mode="json")
                if (writing := self.writing) is not None:
                    identity["writing"] = {"op": writing[0], "seconds": time.monotonic() - writing[1]}
                if self.exiting:
                    identity["stopping"] = True
                return {"version": VERSION, "pid": os.getpid(), "source": dict(self.source), **identity}
            case "events":
                return await self._events(**message)
            case "shutdown":
                return await self._shutdown(**message)
            case _:
                return await self._read(lambda store: getattr(store, op)(**message), keyed=_is_keyed(op, message))

    async def _settle_conversion(self, root: str) -> None:
        """Settle the conversion of the Store at ``root`` before a call reads or writes it, when its record is not the
        one the Host settled."""
        found = await asyncio.to_thread(conversions.recorded_conversion, root)
        if found is None or self.conversions.get(found[0]) == found[1]:
            return
        await self._write("settle_conversion", lambda: self._settle(self.store.db, root))

    def _settle(self, db: sqlite3.Connection, root: str) -> None:
        """Settle the conversion of the Store at ``root``, on the writer thread."""
        self._settled(db, root, conversions.settle_conversion(db, root))

    def _settle_reached(self, db: sqlite3.Connection, roots: list[str]) -> None:
        """Settle the Stores at ``roots``, which job rows name, without converting them, on the writer thread. A Store
        this release cannot read is logged once and its rows are left."""
        for root in roots:
            ended = conversions.settle_reached(db, root)
            if isinstance(ended, conversions.StoreUnreadable):
                if root not in self.unreadable_stores:
                    self.unreadable_stores.add(root)
                    _log.warning(
                        "Host database: left the jobs of the Store at %s, which is unreadable: %s",
                        root, ended.reason,
                    )
                continue
            self._settled(db, root, ended)

    def _settled(self, db: sqlite3.Connection, root: str, ended: int | None) -> None:
        if ended is None:
            return
        self.conversions = conversions.settled(db)
        if ended:
            _log.info("Host database: ended %d jobs from before the conversion of the Store at %s.", ended, root)

    def _admit(self, message: dict, **context) -> dict:
        if self.exiting or any(
            item.get("job") is not None and self._runtime(item["job"]["data"]) in self.retiring
            for item in message["items"]
        ):
            raise Refused(RuntimeStopping())
        result = self.store.admit(**message, **context)
        self._notify()
        return result

    def _store_write(self, op: str, message: dict):
        result = getattr(self.store, op)(**message)
        self._notify()
        return result

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # Registered at the accept itself: a shutdown or an idle exit that begins before the handler first runs still
        # finds it.
        self.listener.handed(writer)
        self.connections.add(writer)
        request = self.loop.create_task(self.serve(reader, writer))
        self.requests.add(request)
        request.add_done_callback(self.requests.discard)

    async def _answer(self, raw: bytes, writer: asyncio.StreamWriter, timing: _Timing) -> dict:
        """The reply to one request line: its value, or the error that ended it, which the Host logs unless the request
        itself was at fault. A request not marked `background` makes its connection count as use of the Host."""
        _timing.set(timing)
        try:
            message = json.loads(raw)
            if not (isinstance(message, dict) and message.pop("background", False) is True):
                if writer not in self.using:
                    self.using.add(writer)
                    self.use.hold()
            if isinstance(message, dict) and isinstance(message.get("op"), str):
                timing.op = message["op"]
                timing.arguments = {
                    name: _size(value) for name, value in message.items()
                    if name not in {"op", "version", "session"} and isinstance(value, (list, dict))
                }
            return {"value": await self._call(message)}
        except Refused as refused:
            return refused_reply(refused)
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_FULL:
                return refused_reply(Refused(RunRecordDiskFull()))
            return defect_reply(error, f"Host operation {timing.op}")
        except Exception as error:
            return defect_reply(error, f"Host operation {timing.op}")

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        exiting = False
        try:
            if self.closing:
                return
            try:
                raw = await asyncio.wait_for(reader.readline(), HANG_SECONDS)
            except (OSError, TimeoutError):
                return
            except ValueError:
                encoded = encode(refused_reply(Refused(MessageTooLarge())))
            else:
                if not raw.endswith(b"\n"):
                    return
                received = time.monotonic()
                reply = await self._answer(raw, writer, timing := _Timing())
                value = reply.get("value")
                exiting = isinstance(value, dict) and value.get("status") == "exiting" and self.exiting
                encoded = encode(reply)
                if (seconds := time.monotonic() - received) >= SLOW_OPERATION_SECONDS and (
                    not ((operation := OPERATIONS.get(timing.op)) and operation.waits)
                ):
                    _log.warning("%s", timing.report(raw, reply, encoded, seconds))
            with contextlib.suppress(OSError):
                writer.write(encoded)
        finally:
            # The request and its connection stay registered until the transport has closed, buffered reply
            # included, so a shutdown meanwhile cancels this handler and aborts the transport.
            try:
                if self.closing:
                    writer.transport.abort()
                else:
                    writer.close()
                    await asyncio.wait_for(writer.wait_closed(), HANG_SECONDS)
            except (OSError, TimeoutError):
                writer.transport.abort()
            finally:
                self.connections.discard(writer)
                if writer in self.using:
                    self.using.discard(writer)
                    self.use.release()
            if exiting:
                self.shutdown_acknowledged = True
                self._notify()

    async def run(self) -> None:
        self.address.unlink(missing_ok=True)
        self._watch_owner()
        self.listener = _Listener(self.address)
        server = await asyncio.start_unix_server(self._accept, sock=self.listener, limit=MAX_RPC_BYTES)
        try:
            async with server:
                try:
                    if await self._schedule():
                        await self._answer_accepted(server)
                finally:
                    # The server's exit waits for every open connection to close. End them instead of
                    # serving them out: cancel the requests still waiting, such as event long polls, and
                    # abort every transport, since closing one waits until a client reads its buffered reply.
                    self.closing = True
                    await self._stop_accepting(server)
                    for request in tuple(self.requests):
                        request.cancel()
                    for connection in tuple(self.connections):
                        connection.transport.abort()
        finally:
            # The loop waits for the writer here: the Host is ending, and the writer owns what remains to end.
            try:
                self.writer.submit(self._end_workers, self._abandonment() is not None).result()
                self.writer.submit(self._close_custody).result()
                self.file_changes.close()
                for worker in self.workers.values():
                    self._release_control(worker.control)
                if self.owner_exit is not None:
                    self.loop.remove_reader(self.owner_exit.fileno())
                    self.owner_exit.close()
                self.address.unlink(missing_ok=True)
            finally:
                # A failed shutdown step must not leave the root held against the next Host.
                for readers in (self.readers, self.keyed_readers):
                    readers.shutdown(wait=False, cancel_futures=True)
                try:
                    self.writer.submit(self.store.db.close).result()
                finally:
                    self.writer.shutdown()
                    self.lock.close()

    async def _stop_accepting(self, server: asyncio.Server) -> None:
        """Stop listening, once the Host has every connection accepted so far. One still waiting to be accepted is
        closed unanswered."""
        if server.is_serving():
            self.loop.remove_reader(self.listener)
            while self.listener.accepted:
                await asyncio.sleep(0)
            server.close()

    async def _answer_accepted(self, server: asyncio.Server) -> None:
        """End an idle Host's endpoint before its lock: remove the address, so that a client arriving now finds no
        Host and starts one, stop listening, and answer every request already accepted."""
        self.address.unlink(missing_ok=True)
        await self._stop_accepting(server)
        self.accepting = False
        for condition in (self.changed, self.logs_changed):
            async with condition:
                condition.notify_all()
        while self.requests:
            await asyncio.gather(*self.requests, return_exceptions=True)

    def _end_workers(self, abandoned: bool) -> None:
        """On the writer thread, as the Host ends: end the idle workers, and every worker if the Host is abandoned."""
        for worker in self.workers.values():
            worker.connected = False
            if worker.job_id is None:
                # An idle or still-importing pool worker holds no job; it would otherwise
                # outlive this Host until its import finished.
                self.executor.signal(worker.pid, worker.token, escalate=True)
        if abandoned:
            # Nothing will recover the jobs of an abandoned Host.
            self._end_all_workers()
        self.executor.hold_awake(False)


def _permit(fence: SessionFence, access: object, op: str, message: dict) -> None:
    """Refuse `op` unless `access` is the venue's current controller's and, for more than a read, the session is
    open."""
    fence.authenticate(access)
    policy_read = (op == "policy" and all(message.get(slot) is None for slot in ("compute", "light"))) or (
        op == "memory" and message.get("limit") is None and not message.get("default")
    )
    if OPERATIONS[op].session == "open" and not policy_read:
        fence.require_open()


def _fenced(fence: SessionFence | None) -> SessionFence:
    assert fence is not None, "a session operation reaches its writer only on a Host that owns a session"
    return fence


type _Writer = Callable[[Host, dict, SessionFence | None], Callable[[], object]]

# What each write the Host answers itself runs on the writer thread, given the Host, the request and the Host's session.
# Any other write runs the Store method of its name.
_WRITERS: dict[str, _Writer] = {
    "session_epoch": lambda host, message, fence: partial(_fenced(fence).epoch, **message),
    "adopt_session": lambda host, message, fence: partial(_fenced(fence).adopt, **message),
    "recover_session_close": lambda host, message, fence: partial(_fenced(fence).recover_close, **message),
    "claim_session_close": lambda host, message, fence: partial(host._claim_session_close, _fenced(fence)),
    "acknowledge_collection": lambda host, message, fence: partial(
        host._acknowledge_collection, _fenced(fence), **message,
    ),
    "retire_runtime": lambda host, message, fence: partial(host._retire_runtime, **message),
    "forget": lambda host, message, fence: partial(host._forget, **message),
    "see": lambda host, message, fence: partial(host._see, **message),
    "see_all": lambda host, message, fence: partial(host._see_all, **message),
    "warm": lambda host, message, fence: partial(host.warm, **message),
    "admit": lambda host, message, fence: partial(
        host._admit, message, session_id=fence.state.session_id if fence is not None else None,
    ),
}
