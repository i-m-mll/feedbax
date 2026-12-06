"""A Host that runs in the test process, with workers that run their deliveries in it.

`InlineHost` is the product's `Host` on an event loop in a thread of its own, listening at its root like any
Host, so a `HostClient`, `JobService` or Studio reaches it unchanged. Its executor, `InlineExecutor` unless it is
given another, starts each worker as a thread that runs the product's worker loop (`feedbax.host.worker.serve`) on
its control socket, so nothing it does starts a process. Given `executor=None` it runs its workers as the product
does, each a process group of its own: the Host's protocol, admission and recovery run in this process, and its
workers are real.

Deliveries run one at a time in the process, each in its worker's thread. A delivery reads its delivery from its
context, records only the source its own thread runs, and leaves the process's environment and stdio alone: what
it prints reaches the test's own output, not the job's log. A worker runs only a warm entrypoint, in this
interpreter, working directory and JAX configuration; any other profile is refused at start, which fails the job.
A delivery cannot be signalled: a stopped job ends when its delivery returns.
"""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
import itertools
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time

from feedbax.host import HostClient, HostError
from feedbax.host.daemon import Host
from feedbax.host.delivery import Delivery, delivering
from feedbax.host.executor import Executor
from feedbax.host.launcher import record_terminal
from feedbax.host.protocol import MANAGED_ENTRYPOINTS, VALIDITY_CHECK_ENTRYPOINT
from feedbax.host.source_roster import SourceRoster
from feedbax.host.worker import serve
from tests.support.hang import HANG_SECONDS

_deliveries = threading.Lock()
_ids = itertools.count(1)


class _Recording:
    """The process's one recorder of managed deliveries, which observes each delivery's thread while it runs."""

    def __init__(self) -> None:
        from feedbax.validity.recording import WorkerRecorder

        self.entered = SourceRoster(3, "Feedbax executed source")
        self.recorder = WorkerRecorder(self.entered, boot_ns=time.time_ns())

    @contextmanager
    def observing(self) -> Iterator[None]:
        with self.entered:
            self.entered.enable()
            with self.recorder.monitor(only_this_thread=True):
                yield


_recording: _Recording | None = None


def _shared_recording() -> _Recording:
    global _recording
    if _recording is None:
        _recording = _Recording()
    return _recording


class _Site:
    def __init__(self, token: str, recording: _Recording | None):
        self.token = token
        self.recording = recording
        self.scope: AbstractContextManager[Delivery] | None = None

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        with _deliveries:
            if self.recording is None:
                yield
            else:
                with self.recording.observing():
                    yield

    def accepted(self, log: Path, *, final: bool) -> None:
        assert not final

    def enter(self, delivery: Delivery, startup_log: Path) -> None:
        self.scope = delivering(delivery)
        self.scope.__enter__()

    def leave(self) -> None:
        if self.scope is not None:
            self.scope.__exit__(None, None, None)
            self.scope = None

    def finished(self, log: Path, status: int) -> None:
        record_terminal(log, status, require_result=True, token=self.token)

    def retirement(self, threads: set[threading.Thread], served: int) -> str | None:
        return None


def _unmet(profile: dict) -> str | None:
    """Why this process cannot run `profile`'s deliveries as its own worker would, if it cannot."""
    import jax

    if not profile["warm_entrypoint"]:
        return "an inline worker runs only a warm entrypoint"
    if os.path.realpath(profile["interpreter"]) != os.path.realpath(sys.executable):
        return f"the worker's interpreter is {profile['interpreter']}"
    if os.path.realpath(profile["cwd"]) != os.path.realpath(os.getcwd()):
        return f"the worker's working directory is {profile['cwd']}"
    for key, value in profile["env"].items():
        if key == "JAX_PLATFORMS":
            met = jax.default_backend() in value.split(",")
        elif key == "JAX_ENABLE_X64":
            met = (value.lower() in ("1", "true")) == bool(jax.config.jax_enable_x64)
        else:
            met = os.environ.get(key) == value
        if not met:
            return f"the worker's environment sets {key}={value}"
    return None


class InlineExecutor:
    """Start each worker as a thread of this process."""

    def __init__(self) -> None:
        self.threads: dict[int, tuple[threading.Thread, str]] = {}

    def start(self, profile: dict, directory: Path, token: str, control: socket.socket) -> int:
        if (reason := _unmet(profile)) is not None:
            control.close()
            raise OSError(f"This test process cannot run the job inline: {reason}.")
        managed = profile["warm_entrypoint"] in MANAGED_ENTRYPOINTS | {VALIDITY_CHECK_ENTRYPOINT}
        site = _Site(token, _shared_recording() if managed else None)
        worker = next(_ids)
        thread = threading.Thread(
            target=serve, args=(profile, control, site, site.recording and site.recording.recorder),
            name=f"inline-worker-{worker}", daemon=True,
        )
        thread.start()
        self.threads[worker] = thread, token
        return worker

    def exited(self, worker: int) -> bool:
        entry = self.threads.get(worker)
        if entry is None or not entry[0].is_alive():
            self.threads.pop(worker, None)
            return True
        return False

    def verify(self, worker: int, token: str) -> tuple[str, str | None]:
        entry = self.threads.get(worker)
        if entry is None or not entry[0].is_alive():
            return "gone", None
        if entry[1] != token:
            return "unverifiable", f"inline worker {worker} does not hold the recorded token"
        return "verified", None

    def signal(self, worker: int, token: str, *, escalate: bool) -> tuple[bool, str | None]:
        return False, None

    def hold_awake(self, active: bool) -> None:
        pass


class InlineHost:
    """The product's Host at `root`, served on an event loop in a thread of this process until `stop`."""

    def __init__(self, root: Path, *, executor: Callable[[], Executor] | None = InlineExecutor):
        self.root = root
        self._executor = executor
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._started = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=asyncio.run, args=(self._run(),), name="inline-host", daemon=True)
        self._thread.start()
        self._started.wait()
        if self._error is not None:
            raise self._error
        client = HostClient(root, interpreter=None)
        client.prohibit_start()
        deadline = time.monotonic() + HANG_SECONDS
        while True:
            try:
                client.ping()
                return
            except HostError as error:
                if error.code != "disconnected":
                    return
                if not self.running() or time.monotonic() >= deadline:
                    raise
            time.sleep(0.005)

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        try:
            executor = self._executor() if self._executor is not None else None
            host = Host(self.root, idle_exit_seconds=math.inf, executor=executor)
        except BaseException as error:
            self._error = error
            raise
        finally:
            self._started.set()
        try:
            await host.run()
        except asyncio.CancelledError:
            pass

    def running(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> None:
        """End the Host as a signal ends one: its idle workers end, and a running delivery finishes in its thread."""
        if self._loop is not None and self._task is not None and self.running():
            self._loop.call_soon_threadsafe(self._task.cancel)
        self._thread.join()


_local: dict[Path, InlineHost] = {}


@contextmanager
def serving_locally(root: Path) -> Iterator[HostClient]:
    """A client of a Host served at `root` in this process, with process workers, until the block exits.

    Its live jobs are stopped when the block exits, unless it serves a venue session, whose controller ends its own.
    `restart_local` ends it and serves the root with a new one.
    """
    from tests.support.host import job_row, wait_until

    client = HostClient(root, interpreter=None)
    client.prohibit_start()
    _local[client.root] = InlineHost(client.root, executor=None)
    try:
        yield client
    finally:
        served = _local.pop(client.root)
        if served.running():
            try:
                rows = client.jobs()
            except HostError as error:
                if error.code not in ("session_fenced", "session_closing"):
                    raise
                rows = []
            live = [job["id"] for job in rows if job["outcome"] is None]
            if live:
                client.stop(live, "force")
                wait_until(lambda: all(job_row(client, job_id)["outcome"] is not None for job_id in live))
        served.stop()
        client.close()


def served_locally(root: Path) -> InlineHost | None:
    """The Host `serving_locally` serves at `root`, if it serves one there."""
    return _local.get(root)


def restart_local(root: Path) -> None:
    """End the Host served locally at `root` as a signal ends one, and serve the root with a new one."""
    _local[root].stop()
    _local[root] = InlineHost(root, executor=None)
