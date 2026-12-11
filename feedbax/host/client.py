"""Client for the machine's sole host daemon."""

import contextlib
import fcntl
import json
import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from feedbax.contracts.execution_target import HostRuntime
from feedbax.host import logs
from feedbax.host.io import OWNER_ENV, decode_line, encode, private_directory, socket_path
from feedbax.host.protocol import (
    HANG_SECONDS,
    MAX_RPC_BYTES,
    ROOT_HELD_EXIT,
    VERSION,
    WRITES,
    Edge,
    EventPage,
    HostCursor,
    JobEventPage,
    ReadAgainPage,
    ShutdownMode,
    Job,
    HostError,
    Json,
    JsonObject,
    Launch,
    SessionAccess,
    SessionCloseClaim,
    SessionStatus,
    StopMode,
)
from feedbax.host.python import python_argv
from feedbax.host.records import Admission, AdmissionItem, JobsSnapshot, TouchedRequests
from feedbax.host.source import HostSource
from feedbax.home import HOST_ROOT_VARIABLE, home_directory


def default_root() -> Path:
    """The Host root of this process's Studio home."""
    return home_directory(HOST_ROOT_VARIABLE)


def launch_host(
    root: Path, interpreter: Path, env: Mapping[str, str] | None = None, *, owner: int | None = None,
) -> subprocess.Popen:
    """Start a Host process at `root` under `interpreter`, in a session of its own, logging to its `host.log`.

    Every start by a client goes through here; `env` replaces the inherited environment. A Host started with an
    `owner` pid ends when that process exits.
    """
    if owner is not None:
        env = {**(os.environ if env is None else env), OWNER_ENV: str(owner)}
    private_directory(root)
    with (root / "host.log").open("ab") as log:
        process = subprocess.Popen(
            python_argv(str(interpreter), "-m", "feedbax.host", "--root", str(root)),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            env=None if env is None else dict(env),
        )
    threading.Thread(target=process.wait, daemon=True).start()
    return process


class Unanswered(HostError):
    """A request that may have reached the Host, whose answer did not arrive: a write in it may have committed."""

    def __init__(self, message: str):
        super().__init__("disconnected", message)


class HostSilent(Unanswered):
    """A write whose answer did not arrive from a Host that then stopped answering `ping`."""


_OUTCOME_UNKNOWN = (
    "The Host stopped answering during the admission, so whether it started the runs is unknown. "
    "Running the command again is safe."
)


@dataclass(frozen=True, slots=True)
class Wait:
    """How a call waits for its answer: in windows of `window` seconds, each after the first only if `longer()`."""

    window: float
    longer: Callable[[], bool]


def _impatient(timeout: float) -> Wait:
    return Wait(timeout, lambda: False)


class _WhileWriting:
    """Whether a write's wait goes on: while the Host answers `ping` and reports a write, or for `timeout` seconds.

    `timeout` bounds how long the Host may be silent, not how long a write may take: each window and each `ping` is
    half of it, so a Host that stops answering ends the wait within `timeout` seconds, raising `HostSilent`.
    """

    def __init__(self, ping: Callable[[float], JsonObject], timeout: float):
        self.window = timeout / 2
        self._ping = ping
        self._deadline = time.monotonic() + timeout

    def __call__(self) -> bool:
        try:
            reply = self._ping(self.window)
        except HostError as error:
            raise HostSilent("The Host stopped answering.") from error
        return "writing" in reply or time.monotonic() < self._deadline


class StdioAttachment:
    """Open an authenticated transport to the venue's stdio attachment command."""

    def __init__(self, command: Callable[[bool], Sequence[str]]):
        self.command = command

    def __call__(self, message: bytes, *, wait: Wait, start_host: bool) -> JsonObject:
        process = subprocess.Popen(
            self.command(start_host), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        sent: bytes | None = message
        while True:
            try:
                frame, _ = process.communicate(sent, timeout=wait.window)
                break
            except subprocess.TimeoutExpired as error:
                sent = None
                if not wait.longer():
                    process.kill()
                    process.communicate()
                    raise TimeoutError("Host attachment timed out.") from error
        if process.returncode:
            raise EOFError(f"Host attachment exited with status {process.returncode}.")
        if len(frame) > MAX_RPC_BYTES or not frame.endswith(b"\n") or frame.count(b"\n") != 1:
            raise EOFError("Host attachment did not return one complete frame within the size limit.")
        try:
            reply = json.loads(frame)
        except ValueError as error:
            raise EOFError("Host attachment returned an invalid JSON frame.") from error
        if not isinstance(reply, dict) or reply.keys() not in ({"value"}, {"error"}):
            raise EOFError("Host attachment returned an invalid reply.")
        if "error" in reply and (
            not isinstance(reply["error"], dict) or reply["error"].keys() != {"code", "message"}
            or any(not isinstance(value, str) for value in reply["error"].values())
        ):
            raise EOFError("Host attachment returned an invalid error reply.")
        return cast(JsonObject, reply)


def _receive(sock: socket.socket, wait: Wait) -> JsonObject:
    """The one-line answer on `sock`, whose timeout is `wait.window`."""
    received = bytearray()
    while b"\n" not in received and len(received) <= MAX_RPC_BYTES:
        try:
            chunk = sock.recv(1 << 16)
        except TimeoutError:
            if wait.longer():
                continue
            raise
        if not chunk:
            break
        received += chunk
    line, newline, _ = bytes(received).partition(b"\n")
    return decode_line(line + newline, MAX_RPC_BYTES)


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def require_matching_host(host: "HostClient", expected: HostSource) -> None:
    """Refuse the Host at `host`'s root, starting it if `host` may, unless it loaded the Feedbax source `expected`."""
    running = host.ping()
    source = running.get("source")
    if not isinstance(source, dict) or source.get("sha256") != expected["sha256"]:
        reported_path = source.get("package", "unreported") if isinstance(source, dict) else "unreported"
        reported_digest = source.get("sha256", "unreported") if isinstance(source, dict) else "unreported"
        raise HostError(
            "source_differs",
            f"Studio cannot use Host PID {running['pid']} at {host.root}. "
            f"The Host loaded {reported_path} ({reported_digest}); "
            f"this process uses {expected['package']} ({expected['sha256']}). "
            "Stop that Host when its jobs are safe to stop, then try again.",
        )


@contextlib.contextmanager
def owned_host(root: Path, interpreter: Path, *, mode: ShutdownMode = "interrupt") -> Iterator["HostClient"]:
    """Start the Host at the private `root` under `interpreter` and end it, with its jobs and workers, when the
    block exits.

    The creator of a private root owns its Host. The default root's Host belongs to no client: it outlives them while it
    has jobs, and exits once it has had neither jobs nor clients for a while.
    """
    client = HostClient(root, interpreter=interpreter)
    client.ping()
    try:
        yield client
    finally:
        client.shutdown(mode)
        client.close()


class HostClient:
    def __init__(
        self, root: Path | None = None, *, interpreter: Path | None,
        attachment: StdioAttachment | None = None, session: SessionAccess | None = None, owner: int | None = None,
    ):
        """Start a local Host with ``interpreter`` when none answers, or pass None to require an existing Host.

        A Host this client starts ends when the ``owner`` process exits, when one is given. An attachment controls
        startup at its own venue.
        """
        self.root = (root or default_root()).resolve()
        self.interpreter = interpreter
        self.owner = owner
        self.address = socket_path(self.root)
        self._attachment = attachment
        self._session = session
        self._start_lock = threading.Lock()
        self._start_allowed = True
        self._closed = False
        self._open: set[socket.socket] = set()

    def prohibit_start(self) -> None:
        with self._start_lock:
            self._start_allowed = False

    def close(self) -> None:
        """End this client's use of the Host: interrupt calls in flight and refuse every later call."""
        with self._start_lock:
            self._start_allowed = False
            self._closed = True
            open_sockets = tuple(self._open)
        for sock in open_sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def _connect(self, timeout: float) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(str(self.address))
        except BaseException:
            sock.close()
            raise
        return sock

    def _connect_or_start(self, timeout: float) -> socket.socket:
        try:
            return self._connect(timeout)
        except (FileNotFoundError, ConnectionRefusedError):
            pass
        with self._start_lock:
            try:
                return self._connect(timeout)
            except (FileNotFoundError, ConnectionRefusedError):
                if not self._start_allowed or self.interpreter is None:
                    raise
                process = launch_host(self.root, self.interpreter, owner=self.owner)
            deadline = time.monotonic() + HANG_SECONDS
            while True:
                try:
                    return self._connect(timeout)
                except (FileNotFoundError, ConnectionRefusedError) as error:
                    # The started process may lose the lock to another Host, which is then the one to wait for.
                    # That Host may be exiting, idle, and release the root unanswered; then start another.
                    held = self._host_lock_held()
                    if process.returncode == ROOT_HELD_EXIT and not held and time.monotonic() < deadline:
                        process = launch_host(self.root, self.interpreter, owner=self.owner)
                        continue
                    starting = process.returncode is None or held
                    if not starting or time.monotonic() >= deadline:
                        raise HostError(
                            "unavailable", f"Host did not start. See {self.root / 'host.log'}."
                        ) from error
                    time.sleep(0.02)

    def _host_lock_held(self) -> bool:
        if not self.root.is_dir():
            return False
        with (self.root / "host.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def _exchange(self, message: bytes, *, timeout: float, wait: Wait, start_host: bool) -> JsonObject:
        with self._start_lock:
            if self._closed:
                raise HostError("closed", "This Host client is closed.")
        """The answer to `message`. A failure once the message may have reached the Host raises `Unanswered`; one
        before raises the transport's own error."""
        if self._attachment is not None:
            with self._start_lock:
                start_host = start_host and self._start_allowed
            try:
                reply = self._attachment(message, wait=wait, start_host=start_host)
            except (OSError, EOFError) as error:
                raise Unanswered(str(error)) from error
            if cast(dict[str, str], reply.get("error", {})).get("code") == "unanswered":
                raise Unanswered(cast(dict[str, str], reply["error"])["message"])
            return reply
        connect = self._connect_or_start if start_host else self._connect
        with connect(timeout) as sock:
            with self._start_lock:
                if self._closed:
                    raise HostError("closed", "This Host client is closed.")
                self._open.add(sock)
            try:
                sock.sendall(message)
                sock.settimeout(wait.window)
                return _receive(sock, wait)
            except (OSError, EOFError) as error:
                raise Unanswered(str(error)) from error
            finally:
                with self._start_lock:
                    self._open.discard(sock)

    def _call(
        self, op: str, *, timeout: float | None = None, start_host: bool = True, background: bool = False,
        **request: Json,
    ) -> Json:
        """Send `op` and return its answer, waiting `timeout` seconds (by default `HANG_SECONDS`), or for a write
        as long as the Host is writing. A `background` read does not count as use of the Host, so it does not keep an
        idle Host from exiting."""
        if self._session is not None:
            request["session"] = asdict(self._session)
        if background:
            request["background"] = True
        message = encode({"version": VERSION, "op": op, **request})
        if len(message) > MAX_RPC_BYTES:
            raise HostError("message_too_large", "Host message exceeds size limit.")
        timeout = HANG_SECONDS if timeout is None else timeout
        try:
            reply = self._exchange(message, timeout=timeout, wait=self.wait(op, timeout), start_host=start_host)
        except (OSError, EOFError) as error:
            raise HostError("disconnected", str(error)) from error
        if "error" in reply:
            error = cast(dict[str, str], reply["error"])
            raise HostError(error["code"], error["message"])
        return reply["value"]

    def wait(self, op: str, timeout: float) -> Wait:
        """How a call of `op` waits: a write as long as this client's Host is writing, anything else `timeout`."""
        if op not in WRITES:
            return _impatient(timeout)
        longer = _WhileWriting(lambda window: self.ping(timeout=window, start_host=False), timeout)
        return Wait(longer.window, longer)

    def ping(self, *, timeout: float | None = None, start_host: bool = True) -> JsonObject:
        return cast(JsonObject, self._call("ping", timeout=timeout, start_host=start_host))

    def runtime_inventory(self) -> HostRuntime | None:
        reply = self._call_existing("ping", include_runtime=True)
        runtime = reply.get("runtime")
        return HostRuntime.model_validate(runtime) if runtime is not None else None

    def session_epoch(self, session_id: str, operator: str, adoption_token: str) -> int:
        return cast(int, self._call(
            "session_epoch", session_id=session_id, operator=operator, adoption_token=adoption_token,
        ))

    def adopt_session(
        self, session_id: str, operator: str, expected_epoch: int,
        adoption_token: str, controller_token: str,
    ) -> int:
        return cast(int, self._call(
            "adopt_session", session_id=session_id, operator=operator, expected_epoch=expected_epoch,
            adoption_token=adoption_token, controller_token=controller_token,
        ))

    def session_status(self) -> SessionStatus:
        return cast(SessionStatus, self._call("session_status"))

    @property
    def session_id(self) -> str | None:
        return self._session.session_id if self._session is not None else None

    def acknowledge_collection(self, job_id: str, sha256: str) -> None:
        self._call("acknowledge_collection", job_id=job_id, sha256=sha256)

    def claim_session_close(self) -> SessionCloseClaim:
        return cast(SessionCloseClaim, self._call("claim_session_close"))

    def recover_session_close(self, session_id: str, operator: str, adoption_token: str) -> SessionCloseClaim:
        return cast(SessionCloseClaim, self._call(
            "recover_session_close", session_id=session_id, operator=operator, adoption_token=adoption_token,
        ))

    def warm(self, launch: Launch, *, runtime_owner: str | None = None) -> None:
        owner = {"runtime_owner": runtime_owner} if runtime_owner is not None else {}
        self._call("warm", launch=asdict(launch), **owner)

    def admit(self, token: str, items: Sequence[AdmissionItem], *, record: JsonObject) -> Admission:
        def authenticated(job: Job) -> bool:
            if any(edge.authenticated_completion for edge in job.edges):
                return True
            request = job.launch.payload.get("canonical_request")
            return bool(job.launch.payload.get("checkpoints")) or (
                isinstance(request, dict) and (request.get("terminal") is not None or request.get("held") is not None)
            )

        requires_authentication = any(
            item.terminal_reuse is not None or (item.job is not None and authenticated(item.job))
            for item in items
        )
        try:
            return cast(
                Admission,
                self._call(
                    "admit_with_completion" if requires_authentication else "admit",
                    token=token,
                    items=[item.to_payload() for item in items],
                    record=record,
                ),
            )
        except HostSilent as error:
            raise HostError("outcome_unknown", _OUTCOME_UNKNOWN) from error
        except Unanswered as error:
            return self._admitted(token, error)

    def _admitted(self, token: str, lost: Unanswered) -> Admission:
        """The admission of `token`, whose answer was `lost`: the Host's submission row once it has one, or `lost`
        once the Host is not writing and has none."""
        try:
            while True:
                writing = "writing" in self.ping(start_host=False)
                if rows := self.submissions(token=token):
                    return rows[0]
                if not writing:
                    raise lost
                time.sleep(0.05)
        except HostError as error:
            if error is lost or error.code == "closed":
                raise
            raise HostError("outcome_unknown", _OUTCOME_UNKNOWN) from lost

    def jobs(
        self,
        *,
        project: str | None = None,
        request: str | None = None,
        job_id: str | None = None,
        include_launch: bool = False,
    ) -> list[JsonObject]:
        return cast(
            list[JsonObject],
            self._call(
                "jobs",
                project=project,
                request=request,
                job_id=job_id,
                include_launch=include_launch,
            ),
        )

    def jobs_snapshot(
        self,
        *,
        project: str | None = None,
        request: str | None = None,
        job_id: str | None = None,
        job_ids: Sequence[str] = (),
        include_launch: bool = False,
        start_host: bool = True,
        checkpoint_progress_root: str | None = None,
        checkpoint_objective_root: str | None = None,
        terminal_train: tuple[str, list[str]] | None = None,
        checkpoint_admission: tuple[str, list[str]] | None = None,
        attempt_addresses: tuple[str, list[str]] | None = None,
        live_store_id: str | None = None,
        held_store: str | None = None,
        requests: Sequence[str] | None = None,
        standing_root: str | None = None,
        states: Sequence[str] | None = None,
        launch_states: Sequence[str] | None = None,
        reading: Sequence[str] | None = None,
        background: bool = False,
    ) -> JobsSnapshot:
        """``held_store`` adds what the Host holds (`feedbax.host.held_outputs.held_state`) for that Store id. With
        ``requests`` and ``standing_root``, a request's jobs are its live jobs, its last job and the job of its current receipt in
        the Store at ``standing_root`` (`feedbax.host.store.Store.jobs_snapshot`)."""
        snapshot = cast(
            JobsSnapshot,
            self._call(
                "jobs_snapshot",
                start_host=start_host,
                background=background,
                project=project,
                request=request,
                job_id=job_id,
                job_ids=list(job_ids),
                include_launch=include_launch,
                **({"live_store_id": live_store_id} if live_store_id is not None else {}),
                **({"held_store": held_store} if held_store is not None else {}),
                **({"requests": list(requests)} if requests is not None else {}),
                **({"standing_root": standing_root} if standing_root is not None else {}),
                **({"states": list(states)} if states is not None else {}),
                **({"launch_states": list(launch_states)} if launch_states is not None else {}),
                **({"reading": list(reading)} if reading is not None else {}),
                **({"terminal_train": list(terminal_train)} if terminal_train is not None else {}),
                **({"checkpoint_admission": list(checkpoint_admission)} if checkpoint_admission is not None else {}),
                **({"attempt_addresses": list(attempt_addresses)} if attempt_addresses is not None else {}),
                **({"checkpoint_progress_root": checkpoint_progress_root} if checkpoint_progress_root is not None else {}),
                **(
                    {"checkpoint_objective_root": checkpoint_objective_root}
                    if checkpoint_objective_root is not None else {}
                ),
            ),
        )
        if subjects := snapshot.get("terminal_train_subjects"):
            from feedbax.contracts.effective_success import TerminalTrainSubject

            snapshot["terminal_train_subjects"] = {
                attempt: TerminalTrainSubject.model_validate(pin) for attempt, pin in subjects.items()
            }
        return snapshot

    def touched_requests(
        self, *, project: str, after: HostCursor, live_store_id: str | None = None, held_store: str | None = None,
    ) -> TouchedRequests | ReadAgainPage:
        """``held_store`` adds what the Host holds (`feedbax.host.held_outputs.held_state`) for that Store id."""
        return cast(TouchedRequests | ReadAgainPage, self._call(
            "touched_requests", start_host=False, project=project, after=after,
            **({"live_store_id": live_store_id} if live_store_id is not None else {}),
            **({"held_store": held_store} if held_store is not None else {}),
        ))

    def checkpoint_producer(self, *, project: str, manifest_root: str, request: str) -> str | None:
        return cast(str | None, self._call(
            "checkpoint_producer", project=project,
            manifest_root=manifest_root, request=request,
        ))

    def output_facts(self, *, project: str, manifest_root: str, requests: Sequence[str]) -> JsonObject:
        """What the Host says of each of ``requests`` (`feedbax.persistence.outputs.HostFacts`, as JSON): its live job
        and the updates it will save, and its newest attempt."""
        return cast(JsonObject, self._call(
            "output_facts", project=project, manifest_root=manifest_root, requests=list(requests),
        ))

    def stopped_checkpoint(self, job_id: str, *, project: str, manifest_root: str) -> int | None:
        return cast(int | None, self._call(
            "stopped_checkpoint", start_host=False, job_id=job_id, project=project, manifest_root=manifest_root,
        ))

    def job_frame(self, job_id: str) -> JsonObject | None:
        """The latest frame of a Train attempt or of the nearest attempt it continues: `job_id` (the attempt that made
        it), `completed_updates` and `trajectory`. None when none has one."""
        return cast(JsonObject | None, self._call("job_frame", job_id=job_id))

    def job_log(self, job_id: str, *, start: int | None = None, limit: int = logs.LIMIT, wait: float = 0) -> logs.LogPart:
        """At most `limit` bytes of a job's log over its deliveries, as `{text, start, end}` byte offsets: with no
        `start` its last lines, else from `start`, waiting up to `wait` seconds for it to grow past `start`."""
        return cast(logs.LogPart, self._call(
            "job_log", job_id=job_id, start=start, limit=limit, wait=wait, timeout=wait + HANG_SECONDS,
        ))

    def checkpoint_for_export(self, *, job_id: str, project: str, manifest_root: str, update: int) -> JsonObject | None:
        return cast(JsonObject | None, self._call(
            "checkpoint_for_export", start_host=False, job_id=job_id, project=project,
            manifest_root=manifest_root, update=update,
        ))

    def record_get(self, key: str) -> JsonObject | None:
        return cast(JsonObject | None, self._call("record_get", key=key))

    def record_get_many(self, keys: Sequence[str]) -> dict[str, JsonObject]:
        return cast(dict[str, JsonObject], self._call("record_get_many", keys=list(keys)))

    def address_requests(self, addresses: Sequence[tuple[str, str, str]]) -> dict[tuple[str, str, str], str]:
        """The current request of each `(project, root, address)` that has one: the request of the latest submission
        that named the address, whether it started or reused a run there."""
        rows = cast(list[list[str]], self._call("address_requests", addresses=[list(address) for address in addresses]))
        return {(project, root, address): request for project, root, address, request in rows}

    def record_put(self, key: str, value: JsonObject) -> None:
        self._call("record_put", key=key, value=value)

    def hold_output(self, store_id: str, request: str, *, start_host: bool = True) -> str | None:
        """Place or renew a viewer's hold on the output of ``request`` in the Store ``store_id``, which the Host then
        keeps for ten minutes, and while a job of the request is live, whether or not it is made yet. Returns the
        held object's path, or None when the Host holds none."""
        return cast(str | None, self._call("hold_output", start_host=start_host, store_id=store_id, request=request))

    def keep_success(self, job: str, receipt: Json) -> None:
        """Name ``receipt``, the kept receipt superseding the success job ``job`` published, as that job's success,
        and end the viewer hold on its output. Starts no Host."""
        self._call("keep_success", start_host=False, job=job, receipt=receipt)

    def mirror_collected_train(
        self, job: Job, *, state: str, receipt: Json, error: JsonObject | None, progress: JsonObject | None,
        delivery: int, submitted_at_ms: int, ended_at_ms: int,
    ) -> None:
        self._call(
            "mirror_collected_train", job=asdict(job), state=state,
            receipt=receipt, error=error, progress=progress, delivery=delivery,
            submitted_at_ms=submitted_at_ms, ended_at_ms=ended_at_ms,
        )

    def mirror_collected_evaluate(
        self, job: Job, *, receipt: Json,
        progress: Mapping[str, Any] | None, delivery: int,
        submitted_at_ms: int, ended_at_ms: int,
    ) -> None:
        self._call(
            "mirror_collected_evaluate", job=asdict(job), receipt=receipt,
            progress=None if progress is None else dict(progress), delivery=delivery,
            submitted_at_ms=submitted_at_ms, ended_at_ms=ended_at_ms,
        )

    def submissions(
        self,
        *,
        id: str | None = None,
        token: str | None = None,
    ) -> list[Admission]:
        return cast(list[Admission], self._call("submissions", id=id, token=token))

    def events(
        self,
        after: HostCursor | None,
        *,
        projects: Sequence[str] = (),
        limit: int = 256,
        wait: float = 0,
        start_host: bool = True,
        background: bool = False,
    ) -> EventPage | ReadAgainPage:
        """The events after ``after``, or ``read_again`` with the head when the Host cannot answer from it: it is
        None, of another Host database, or ahead of the head."""
        return cast(
            EventPage | ReadAgainPage,
            self._call(
                "events",
                start_host=start_host,
                background=background,
                after=after,
                projects=list(projects),
                limit=limit,
                wait=wait,
                timeout=wait + HANG_SECONDS,
            ),
        )

    def job_events(self, job: str, *, after: int = 0, limit: int = 4096) -> JobEventPage:
        """One job's events after position ``after``, in order; ``more`` says whether later ones remain."""
        return cast(JobEventPage, self._call("job_events", job=job, after=after, limit=limit))

    def stop(self, job_ids: Sequence[str], mode: StopMode) -> list[JsonObject]:
        return cast(list[JsonObject], self._call("stop", job_ids=list(job_ids), mode=mode))

    def retire_runtime(self, runtime: str, release: str, mode: ShutdownMode) -> JsonObject:
        """Take one step toward retiring the installed runtime on the existing Host, without launching one.

        Call it again until it returns `released`, or `absent` once no Host holds the root. `unanswered` is a Host
        that is starting or exiting.
        """
        return self._call_existing("retire_runtime", runtime=runtime, release=release, mode=mode)

    def shutdown(self, mode: ShutdownMode = "interrupt", *, timeout: float = HANG_SECONDS) -> JsonObject:
        """End the Host at this root, with its jobs and workers, and wait until no Host holds the root.

        Live jobs end by `mode`: `interrupt` records them as interrupted by the service, `force` and `checkpoint`
        as stopped, `checkpoint` once each has saved a checkpoint. With `defer` and a live job nothing ends and
        the result is `deferred`. Otherwise it is `exited`, or `absent` when no Host answered. A Host that was
        already exiting, on a signal or because its owner exited, closes the request unanswered and ends no job;
        the result is then `exited` with no jobs. This client starts no Host after it has ended one. A Host that
        does not answer, or that outlives `timeout` seconds, raises `HostError`.
        """
        deadline = time.monotonic() + timeout
        result = self._call_existing("shutdown", timeout=timeout, mode=mode)
        if result["status"] == "unanswered":
            result = {"status": "exited", "jobs": []}
        if result["status"] == "deferred":
            return result
        self.prohibit_start()
        pid = cast(int | None, result.get("pid"))
        while (pid is not None and _running(pid)) or self._host_lock_held():
            if time.monotonic() >= deadline:
                raise HostError("shutdown_timeout", f"The Host at {self.root} did not exit within {timeout} s.")
            time.sleep(0.02)
        return result if result["status"] == "absent" else {"status": "exited", "jobs": result["jobs"]}

    def _call_existing(self, op: str, *, timeout: float = HANG_SECONDS, **request: Json) -> JsonObject:
        """Call the Host at this root without starting one; a Host that gives no answer is judged by its lock.

        `absent` when the address refuses and no Host holds the root. `unanswered` when a Host is starting (it holds
        the root and has not bound its address) or exiting (it has closed its address, or closed this request
        unanswered); ask again.
        """
        try:
            return cast(JsonObject, self._call(op, timeout=timeout, start_host=False, **request))
        except HostError as error:
            cause = error.__cause__
            if self._attachment is not None or not isinstance(
                cause, (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, EOFError)
            ):
                raise
            # An exiting Host removes its address, then releases its lock; a listener that is not one does neither.
            # The lock is read first: once it is free, the address is already gone.
            if self._host_lock_held():
                return {"status": "unanswered"}
            if isinstance(cause, (FileNotFoundError, ConnectionRefusedError)):
                return {"status": "absent"}
            if not self.address.exists():
                return {"status": "unanswered"}
            raise

    def mark_satisfied(self, job_id: str, edge: Edge) -> None:
        self._call("mark_satisfied", job_id=job_id, edge=asdict(edge))

    def policy(self, *, compute: int | None = None, light: int | None = None) -> dict[str, int]:
        return cast(dict[str, int], self._call("policy", compute=compute, light=light))

    def memory(self, *, limit: int | None = None, default: bool = False) -> dict[str, int]:
        """The bytes runs may use (`limit`), its `default` and the machine's `total`, after setting the limit to
        `limit` bytes or, with `default`, back to the default."""
        return cast(dict[str, int], self._call("memory", limit=limit, default=default))
