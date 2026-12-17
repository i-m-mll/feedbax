"""Client for the machine's sole host daemon."""

import contextlib
import json
import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from feedbax.host import cache
from feedbax.contracts.execution_target import HostRuntime
from feedbax.contracts.refusal import (
    HostClientClosed, HostDidNotStart, HostDisconnected, HostSourceDiffers, HostUnanswered,
    MessageTooLarge, OutcomeUnknown, Refused, RuntimeStopping,
)
from feedbax.host import logs
from feedbax.host.errors import failure
from feedbax.host.io import OWNER_ENV, decode_line, encode, private_directory, socket_path
from feedbax.host.protocol import (
    HANG_SECONDS,
    MAX_RPC_BYTES,
    VERSION,
    WRITES,
    Edge,
    EventPage,
    HostCursor,
    JobEventPage,
    ReadAgainPage,
    ShutdownMode,
    Json,
    JsonObject,
    Launch,
    SessionAccess,
    SessionCloseClaim,
    SessionStatus,
    StopMode,
)
from feedbax.host.python import python_argv
from feedbax.host.source import HostSource
from feedbax.host.records import Admission, AdmissionItem, HeldTotals, JobsSnapshot, TouchedRequests
from feedbax.home import HOST_ROOT_VARIABLE, home_directory
from feedbax.phases import waiting
from feedbax.process_state import (
    WAIT_NOTICE_SECONDS, Absent, Answer, Failed, Kind, Launched, Mismatch, Ready, Start, Work, reach,
)

if TYPE_CHECKING:
    from feedbax.contracts.job_bindings import JobBinding


def default_root() -> Path:
    """The Host root of this process's Studio home."""
    return home_directory(HOST_ROOT_VARIABLE)


def launch_host(
    root: Path, interpreter: Path, env: Mapping[str, str] | None = None, *, owner: int | None = None, lock: int,
) -> subprocess.Popen:
    """Start a Host process at the private `root` under `interpreter`, in a session of its own, logging to its
    `host.log`, which is rotated once at `feedbax.host.cache.LOG_CAP`.

    Every start by a client goes through here, holding `lock`, a descriptor of the root's `host.lock` that the Host
    keeps. `env` replaces the inherited environment. A Host started with an `owner` pid ends when that process exits.
    """
    if owner is not None:
        env = {**(os.environ if env is None else env), OWNER_ENV: str(owner)}
    with cache.open_log(root / "host.log") as log:
        process = subprocess.Popen(
            python_argv(str(interpreter), "-m", "feedbax.host", "--root", str(root), "--lock-fd", str(lock)),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            pass_fds=(lock,),
            env=None if env is None else dict(env),
        )
    threading.Thread(target=process.wait, daemon=True).start()
    return process


class Unanswered(Refused):
    """A request that may have reached the Host, whose answer did not arrive: a write in it may have committed. The
    transport's error is its cause."""

    def __init__(self) -> None:
        super().__init__(HostUnanswered())


class HostSilent(Unanswered):
    """A write whose answer did not arrive from a Host that then stopped answering `ping`."""


@dataclass(frozen=True, slots=True)
class Wait:
    """How a call waits for its answer: in windows of `window` seconds, each after the first only if `longer()`."""

    window: float
    longer: Callable[[], bool]


def _impatient(timeout: float) -> Wait:
    return Wait(timeout, lambda: False)


class _WhileWorking:
    """Whether a write's or a shutdown's wait goes on: while the Host answers `ping` and reports a write or that it
    is stopping, or for `timeout` seconds.

    `timeout` bounds how long the Host may be silent, not how long its work may take: each window and each `ping` is
    half of it, so a Host that stops answering ends the wait within `timeout` seconds, raising `HostSilent`.
    """

    def __init__(self, ping: Callable[[float], JsonObject], timeout: float):
        self.window = timeout / 2
        self._ping = ping
        self._deadline = time.monotonic() + timeout

    def __call__(self) -> bool:
        try:
            reply = self._ping(self.window)
        except Refused as error:
            raise HostSilent() from error
        return "writing" in reply or reply.get("stopping") is True or time.monotonic() < self._deadline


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
            not isinstance(error := reply["error"], dict)
            or not (error.keys() == {"defect"} and isinstance(error["defect"], str))
            and not (error.keys() == {"refusals"} and isinstance(error["refusals"], list) and error["refusals"])
        ):
            raise EOFError("Host attachment returned an invalid error reply.")
        return cast(JsonObject, reply)


def _stopping(reply: JsonObject) -> bool:
    """Whether `reply` refuses its request because the Host is stopping."""
    if "error" not in reply:
        return False
    failed = failure(cast(JsonObject, reply["error"]))
    return isinstance(failed, Refused) and isinstance(failed.refusals[0], RuntimeStopping)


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


def require_matching_host(host: "HostClient", expected: HostSource) -> None:
    """Refuse the Host at `host`'s root, starting it if `host` may, unless it loaded the Feedbax source `expected`."""
    identity = host.ping()
    loaded = identity.get("source")
    loaded = loaded if isinstance(loaded, dict) else {}
    if loaded.get("sha256") != expected["sha256"]:
        raise Refused(HostSourceDiffers(
            pid=identity["pid"], loaded=loaded.get("package", "unreported"),
            loaded_sha256=loaded.get("sha256", "unreported"), package=expected["package"], sha256=expected["sha256"],
        ))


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
        self.log = self.root / "host.log"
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
        """A connection to the Host, reaching it (`reach`) whenever the address refuses: waiting for one that is
        starting or stopping, and starting one when none runs and this client may."""
        while True:
            try:
                return self._connect(timeout)
            except (FileNotFoundError, ConnectionRefusedError):
                if isinstance(self._reach(lambda: None), Absent):
                    raise

    def kind(self) -> Kind[JsonObject]:
        """The Host at this root as a process kind: its identity is its answer to a `ping` without a session, which at
        a venue says only whether it is stopping."""

        def answer(on_wait: Callable[[], None]) -> Answer[JsonObject] | None:
            if (reply := self.answer(on_wait)) is None:
                return None
            if "error" in reply:
                raise failure(cast(JsonObject, reply["error"]))
            identity = cast(JsonObject, reply["value"])
            writing = cast(JsonObject | None, identity.get("writing"))
            work = None if writing is None else Work(cast(str, writing["op"]), cast(float, writing["seconds"]))
            return Answer(identity, work, stopping=identity.get("stopping") is True)

        return Kind("Host", self.root / "host.lock", answer, lambda identity: True)

    def answer(self, on_wait: Callable[[], None]) -> JsonObject | None:
        """The Host's reply to a `ping` without a session, a value or an error, or None when nothing listens at the address or the Host
        closed the request unanswered. A Host that has accepted the request is waited for, and `on_wait` runs once
        after `WAIT_NOTICE_SECONDS`; one that has not answered it within `HANG_SECONDS` is silent, refused as
        unanswered. The Host answers `ping` on its loop, which serves from the moment it listens, and does no work to
        answer it, so a busy Host is never read as silent."""
        silent_at = time.monotonic() + HANG_SECONDS

        def longer() -> bool:
            on_wait()
            return time.monotonic() < silent_at

        try:
            return self._exchange(
                self._message("ping", {}, authenticated=False), timeout=HANG_SECONDS, wait=Wait(WAIT_NOTICE_SECONDS, longer),
                start_host=False,
            )
        except Unanswered as error:
            if isinstance(error.__cause__, TimeoutError):
                raise Unanswered() from error.__cause__
            return None
        except (OSError, EOFError):
            return None

    def _reach(self, on_wait: Callable[[], None]) -> Ready[JsonObject] | Absent:
        """The Host at this root once it answers (`feedbax.process_state.reach`), started by this client when none
        runs and it may start one. Refused as not started when the Host it started exited unanswered."""
        with self._start_lock:
            start: Start | None = self._start if self._start_allowed and self.interpreter is not None else None
        if start is not None:
            private_directory(self.root)
        match reach(self.kind(), start=start, on_wait=on_wait):
            case Ready() | Absent() as reached:
                return reached
            case Mismatch():
                raise AssertionError("the Host kind accepts every identity")
            case Failed(status=status, log=log):
                raise Refused(HostDidNotStart()) from ChildProcessError(
                    f"The Host exited with status {status} before it answered; see {log}."
                )

    def _start(self, lock: int) -> Launched:
        assert self.interpreter is not None
        process = launch_host(self.root, self.interpreter, owner=self.owner, lock=lock)
        return Launched(process.poll, self.log)

    def _exchange(self, message: bytes, *, timeout: float, wait: Wait, start_host: bool) -> JsonObject:
        with self._start_lock:
            if self._closed:
                raise Refused(HostClientClosed())
        """The answer to `message`. A failure once the message may have reached the Host raises `Unanswered`; one
        before raises the transport's own error."""
        if self._attachment is not None:
            with self._start_lock:
                start_host = start_host and self._start_allowed
            try:
                reply = self._attachment(message, wait=wait, start_host=start_host)
            except (OSError, EOFError) as error:
                raise Unanswered() from error
            if "error" in reply:
                failed = failure(cast(JsonObject, reply["error"]))
                if isinstance(failed, Refused) and isinstance(failed.refusals[0], HostUnanswered):
                    raise Unanswered() from failed
            return reply
        connect = self._connect_or_start if start_host else self._connect
        with connect(timeout) as sock:
            with self._start_lock:
                if self._closed:
                    raise Refused(HostClientClosed())
                self._open.add(sock)
            try:
                sock.sendall(message)
                sock.settimeout(wait.window)
                return _receive(sock, wait)
            except (OSError, EOFError) as error:
                raise Unanswered() from error
            finally:
                with self._start_lock:
                    self._open.discard(sock)

    def _call(
        self, op: str, *, timeout: float | None = None, start_host: bool = True, background: bool = False,
        **request: Json,
    ) -> Json:
        """Send `op` and return its answer (`send`), waiting `timeout` seconds (by default `HANG_SECONDS`), or for a
        write as long as the Host is writing. A `background` read does not count as use of the Host, so it does not keep
        an idle Host from exiting."""
        if background:
            request["background"] = True
        reply = self.send(op, self._message(op, request), timeout=HANG_SECONDS if timeout is None else timeout,
                          start_host=start_host)
        if "error" in reply:
            raise failure(cast(JsonObject, reply["error"]))
        return reply["value"]

    def send(self, op: str, message: bytes, *, timeout: float, start_host: bool) -> JsonObject:
        """The reply to `message`, an encoded call of `op`, a value or an error.

        A Host closes a request unanswered only as it ends, as when an idle Host closes its address with a connection
        not yet accepted. A read it closed is asked again, once, of the Host that follows it, once it has ended. A write
        is never sent twice: it is refused as unanswered. A request refused because the Host is stopping committed
        nothing, so it is sent once more, once that Host has ended, to the Host that follows it. An attachment's venue
        applies these rules to its own Host.
        """
        with waiting("the Host"):
            return self._sent(op, message, timeout=timeout, start_host=start_host)

    def _sent(self, op: str, message: bytes, *, timeout: float, start_host: bool) -> JsonObject:
        try:
            try:
                reply = self._exchange(message, timeout=timeout, wait=self.wait(op, timeout), start_host=start_host)
            except Unanswered as unanswered:
                if not self._ask_again(op, unanswered):
                    raise
                reply = self._exchange(message, timeout=timeout, wait=self.wait(op, timeout), start_host=start_host)
            if self._attachment is None and _stopping(reply):
                self._existing()
                reply = self._exchange(message, timeout=timeout, wait=self.wait(op, timeout), start_host=start_host)
        except (OSError, EOFError) as error:
            raise Refused(HostDisconnected()) from error
        return reply

    def _ask_again(self, op: str, unanswered: Unanswered) -> bool:
        """Whether `op`, which `unanswered` ended, is asked again: a read that the Host closed rather than one this
        client stopped waiting for, once that Host has ended."""
        if op in WRITES or op == "shutdown" or self._attachment is not None:
            return False
        if isinstance(unanswered.__cause__, TimeoutError):
            return False
        self._existing()
        return True

    def _message(self, op: str, request: dict[str, Json], *, authenticated: bool = True) -> bytes:
        if authenticated and self._session is not None:
            request["session"] = asdict(self._session)
        message = encode({"version": VERSION, "op": op, **request})
        if len(message) > MAX_RPC_BYTES:
            raise Refused(MessageTooLarge())
        return message

    def wait(self, op: str, timeout: float) -> Wait:
        """How a call of `op` waits: a write or a shutdown as long as this client's Host is working on it, anything else
        `timeout`."""
        if op not in WRITES and op != "shutdown":
            return _impatient(timeout)
        longer = _WhileWorking(lambda window: self.ping(timeout=window, start_host=False), timeout)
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
        try:
            return cast(
                Admission,
                self._call(
                    "admit",
                    token=token,
                    items=[item.to_payload() for item in items],
                    record=record,
                ),
            )
        except HostSilent as error:
            raise Refused(OutcomeUnknown()) from error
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
        except Refused as error:
            if error is lost or isinstance(error.refusals[0], HostClientClosed):
                raise
            raise Refused(OutcomeUnknown()) from lost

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
        """With ``requests``, the jobs of those requests; with ``standing_root`` as well, of each only its live jobs,
        its last job and the job of its current receipt in that Store; with ``held_store``, what the Host holds of them
        for that Store id (`feedbax.host.store.Store.jobs_snapshot`)."""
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
                **({"checkpoint_admission": list(checkpoint_admission)} if checkpoint_admission is not None else {}),
                **({"attempt_addresses": list(attempt_addresses)} if attempt_addresses is not None else {}),
                **({"checkpoint_progress_root": checkpoint_progress_root} if checkpoint_progress_root is not None else {}),
                **(
                    {"checkpoint_objective_root": checkpoint_objective_root}
                    if checkpoint_objective_root is not None else {}
                ),
            ),
        )
        return snapshot

    def live_projects(self) -> list[str]:
        """The projects with a job that may still run. Asking neither starts the Host nor counts as its use."""
        return cast(list[str], self._call("live_projects", start_host=False, background=True))

    def held_totals(self, *, start_host: bool = True) -> HeldTotals:
        """What the Host holds over every Store (`feedbax.host.held_outputs.held_totals`)."""
        return cast(HeldTotals, self._call("held_totals", start_host=start_host))

    def touched_requests(
        self, *, project: str, after: HostCursor, live_store_id: str | None = None,
    ) -> TouchedRequests | ReadAgainPage:
        """The requests an event after ``after`` touched (`feedbax.host.store.Store.touched_requests`)."""
        return cast(TouchedRequests | ReadAgainPage, self._call(
            "touched_requests", start_host=False, project=project, after=after,
            **({"live_store_id": live_store_id} if live_store_id is not None else {}),
        ))

    def output_facts(
        self, *, project: str, manifest_root: str, requests: Sequence[str], start_host: bool = True,
    ) -> JsonObject:
        """What the Host says of each of ``requests`` (`feedbax.persistence.outputs.HostFacts`, as JSON): its live job
        and the updates it will save, its newest attempt, and the digests of the not-kept outputs it holds for the
        Store."""
        return cast(JsonObject, self._call(
            "output_facts", start_host=start_host, project=project, manifest_root=manifest_root,
            requests=list(requests),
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

    def continuation(self, attempt: str) -> str | None:
        """The Studio job that continues ``attempt``, or None while it can still be continued."""
        return cast(str | None, self._call("continuation", attempt=attempt))

    def record_get(self, key: str) -> JsonObject | None:
        return cast(JsonObject | None, self._call("record_get", key=key))

    def record_get_many(self, keys: Sequence[str]) -> dict[str, JsonObject]:
        return cast(dict[str, JsonObject], self._call("record_get_many", keys=list(keys)))

    def address_requests(self, addresses: Sequence[tuple[str, str, str]]) -> dict[tuple[str, str, str], str]:
        """The current request of each `(project, root, address)` that has one: the request of the latest submission
        that named the address, whether it started or reused a run there."""
        rows = cast(list[list[str]], self._call("address_requests", addresses=[list(address) for address in addresses]))
        return {(project, root, address): request for project, root, address, request in rows}

    def bindings(self, store_id: str, root: str) -> "list[JobBinding]":
        """What each job of the Store ``store_id`` at ``root`` that may still run names in it (`feedbax.host.bindings`).
        The Host settles the Store's conversion first."""
        from feedbax.contracts.job_bindings import JobBinding

        return [
            JobBinding.model_validate(item)
            for item in cast(list[JsonObject], self._call("bindings", store_id=store_id, root=root))
        ]

    def ended_attempts(self, store_id: str) -> list[tuple[str, int, list[tuple[str, bool]]]]:
        """Each ended, seen job of the Store ``store_id``: its id, when it ended, and each of its attempts with whether
        it made a result (`Store.ended_attempts`)."""
        rows = cast(list[list], self._call("ended_attempts", store_id=store_id))
        return [(job, ended, [(attempt, made) for attempt, made in attempts]) for job, ended, attempts in rows]

    def forget(self, store_id: str, attempts: Sequence[str], aged: Sequence[str] = ()) -> JsonObject:
        """Forget the jobs of ``attempts``, whose results left the Store ``store_id``, and of ``aged``, which made none
        and are past the keep period (`Store.forget`)."""
        return cast(JsonObject, self._call("forget", store_id=store_id, attempts=list(attempts), aged=list(aged)))

    def record_put(self, key: str, value: JsonObject) -> None:
        self._call("record_put", key=key, value=value)

    def activity(self, *, project: str | None, after: tuple[int, int] | None = None, limit: int) -> JsonObject:
        """What Activity lists of ``project``, or of every project: the jobs not ended, unless ``after`` is given, and
        the newest ``limit`` ended ones not seen, ended before ``after`` when it is (`Store.activity`)."""
        return cast(JsonObject, self._call(
            "activity", project=project, after=list(after) if after is not None else None, limit=limit,
        ))

    def see(self, job_ids: Sequence[str]) -> list[str]:
        """Mark seen each of the ended jobs ``job_ids`` not seen yet; the jobs marked."""
        return cast(list[str], self._call("see", job_ids=list(job_ids)))

    def see_all(self, project: str | None) -> list[str]:
        """Mark seen every ended job of ``project``, or of every project, that is not seen yet; the jobs marked."""
        return cast(list[str], self._call("see_all", project=project))

    def hold_output(
        self, store_id: str, root: str, request: str, *, start_host: bool = True,
    ) -> dict[str, dict[str, str]]:
        """Place or renew a viewer's hold on the outputs of ``request`` in the Store ``store_id`` at ``root``, which the Host then
        keeps for ten minutes, and while a job of the request is live, whether or not they are made yet. Returns the
        path of each output the Host holds, by role and name."""
        return cast(
            dict[str, dict[str, str]],
            self._call("hold_output", start_host=start_host, store_id=store_id, root=root, request=request),
        )

    def keep_success(self, job: str, receipt: Json) -> None:
        """Name ``receipt``, the kept receipt superseding the success job ``job`` published, as that job's success,
        and end the viewer hold on its output. Starts no Host."""
        self._call("keep_success", start_host=False, job=job, receipt=receipt)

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

        Call it again until it returns `released`, or `absent` once no Host runs at the root.
        """
        return self._call_existing("retire_runtime", runtime=runtime, release=release, mode=mode)

    def shutdown(self, mode: ShutdownMode = "interrupt") -> JsonObject:
        """End the Host at this root, with its jobs and workers, and wait until no Host runs at the root.

        Live jobs end by `mode`: `interrupt` records them as interrupted by the service, `force` and `checkpoint`
        as stopped, `checkpoint` once each has saved a checkpoint. With `defer` and a live job nothing ends and
        the result is `deferred`. Otherwise it is `exited`, or `absent` when no Host runs. A Host that was
        already stopping, on a signal or because its owner exited, closes the request unanswered and ends no job;
        the result is then `exited` with no jobs. This client starts no Host after it has ended one. The wait is on
        the Host's state, without a limit; a Host that still runs, not stopping, after it closed the request
        unanswered is refused as unanswered.
        """
        if self._attachment is not None:
            return cast(JsonObject, self._call("shutdown", start_host=False, mode=mode))
        if isinstance(self._existing(), Absent):
            return {"status": "absent"}
        try:
            result = cast(JsonObject, self._call("shutdown", start_host=False, mode=mode))
        except Refused as error:
            if not isinstance(error.refusals[0], (HostDisconnected, HostUnanswered)):
                raise
            result = {"status": "exited", "jobs": []}
        if result["status"] == "deferred":
            return result
        self.prohibit_start()
        if not isinstance(self._existing(), Absent):
            raise Refused(HostUnanswered())
        return {"status": "exited", "jobs": result["jobs"]}

    def _existing(self) -> Ready[JsonObject] | Absent:
        """The Host at this root once it answers, waiting while one is starting or stopping, without starting one."""
        reached = reach(self.kind(), start=None)
        assert isinstance(reached, (Ready, Absent)), "a reach that starts nothing accepts every Host or finds none"
        return reached

    def _call_existing(self, op: str, **request: Json) -> JsonObject:
        """`op`'s answer from the Host at this root, which this client does not start: once a starting or stopping
        Host has answered or ended. `absent` when no Host runs, or when the Host ends before it answers."""
        if self._attachment is not None:
            return cast(JsonObject, self._call(op, start_host=False, **request))
        if isinstance(self._existing(), Absent):
            return {"status": "absent"}
        try:
            return cast(JsonObject, self._call(op, start_host=False, **request))
        except Refused as error:
            if isinstance(error.refusals[0], (HostDisconnected, HostUnanswered)) and isinstance(
                self._existing(), Absent,
            ):
                return {"status": "absent"}
            raise

    def mark_satisfied(self, job_id: str, edge: Edge) -> None:
        self._call("mark_satisfied", job_id=job_id, edge=asdict(edge))

    def policy(self, *, compute: int | None = None, light: int | None = None) -> dict[str, int]:
        return cast(dict[str, int], self._call("policy", compute=compute, light=light))

    def memory(self, *, limit: int | None = None, default: bool = False) -> dict[str, int]:
        """The bytes runs may use (`limit`), its `default` and the machine's `total`, after setting the limit to
        `limit` bytes or, with `default`, back to the default."""
        return cast(dict[str, int], self._call("memory", limit=limit, default=default))
