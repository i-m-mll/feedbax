"""A Host that runs in the test process, with workers that run their deliveries in it.

`InlineHost` is the product's `Host` on an event loop in a thread of its own, listening at its root like any
Host, so a `HostClient`, `JobService` or Studio reaches it unchanged. Its executor, `InlineExecutor` unless it is
given another, starts each worker as a thread that runs the product's worker loop (`feedbax.host.worker.serve`) on
its control socket, so nothing it does starts a process. Given `executor=None` it runs its workers as the product
does, each a process group of its own: the Host's protocol, admission and recovery run in this process, and its
workers are real. `inline_host_at` serves one for a block; `serving_at` finds the one serving a root, and its
`restart` ends it and serves the root with a new one, as a signal ends a Host process and a client starts another.

Deliveries run one at a time in the process, each in its worker's thread. A delivery reads its delivery from its
context, records only the source its own thread runs, and leaves the process's environment and stdio alone: what
it prints reaches the test's own output, not the job's log. A worker runs only a warm entrypoint, in this
interpreter, working directory and JAX backend, with the JAX precision its environment sets held for its own thread;
any other profile is refused at start, which fails the job. Once the process's recorder holds a project's code or
sees a loaded source change, the next worker records with a new recorder, as a new worker process would.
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

from feedbax.contracts.refusal import Refused
from feedbax.host import HostClient
from feedbax.host.daemon import Host
from feedbax.host.delivery import Delivery, current_delivery, delivering
from feedbax.host.executor import Executor
from feedbax.host.io import append
from feedbax.host.launcher import record_terminal
from feedbax.host.protocol import MANAGED_ENTRYPOINTS
from feedbax.host.source_roster import SourceRoster
from feedbax.host.worker import serve
from tests.support.reach import reached

_deliveries = threading.Lock()
_hosts: dict[Path, "InlineHost"] = {}
_ids = itertools.count(1)


@contextmanager
def deliveries_held() -> Iterator[None]:
    """Keep every inline delivery from starting until the block ends; a job given one stays assigned."""
    with _deliveries:
        yield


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
    """The process's recorder, replaced as a new worker process's would be once it holds a project or a source it
    loaded has changed."""
    global _recording
    if _recording is None or _recording.recorder.held_project is not None or _recording.recorder.changed():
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
            continue
        else:
            met = os.environ.get(key) == value
        if not met:
            return f"the worker's environment sets {key}={value}"
    return None


def _compose_registries() -> None:
    """Compose the registries a worker process composes once at its start, from the plugins installed now."""
    from feedbax.host import light_worker, training_worker

    light_worker.operation_application.cache_clear()
    light_worker.operation_application()
    training_worker.prewarm()


def _start_worker(profile: dict, control: socket.socket, site: _Site, managed: bool) -> int:
    """Start as a new worker process would, then serve as `serve` does with the JAX precision the worker's
    environment sets, which is local to this thread.

    The worker reads the installed plugins, takes the process's recorder and composes its registries while no delivery
    runs.
    """
    import jax

    from feedbax.validity.source import plugin_packages

    with _deliveries:
        plugin_packages.cache_clear()
        site.recording = _shared_recording() if managed else None
    with site.exclusive():
        _compose_registries()
    recorder = site.recording and site.recording.recorder
    if (setting := profile["env"].get("JAX_ENABLE_X64")) is None:
        return serve(profile, control, site, recorder)
    with jax.enable_x64(setting.lower() in ("1", "true")):
        return serve(profile, control, site, recorder)


class InlineExecutor:
    """Start each worker as a thread of this process."""

    def __init__(self) -> None:
        self.threads: dict[int, tuple[threading.Thread, str]] = {}

    def start(self, profile: dict, directory: Path, token: str, control: socket.socket) -> int:
        if (reason := _unmet(profile)) is not None:
            control.close()
            raise OSError(f"This test process cannot run the job inline: {reason}.")
        managed = profile["warm_entrypoint"] in MANAGED_ENTRYPOINTS
        site = _Site(token, None)
        worker = next(_ids)
        thread = threading.Thread(
            target=_start_worker, args=(profile, control, site, managed), name=f"inline-worker-{worker}", daemon=True,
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


def serving_at(root: Path) -> "InlineHost | None":
    """The `InlineHost` of this process serving at `root`, if there is one."""
    return _hosts.get(Path(root).resolve())


class InlineHost:
    """The product's Host at `root`, served on an event loop in a thread of this process until `stop`.

    `executor` makes the Host's executor; `None` gives the product's, whose workers are processes.
    """

    def __init__(
        self, root: Path, *, executor: Callable[[], Executor] | None = InlineExecutor, lock: int | None = None,
    ):
        """`lock` is a descriptor of the root's `host.lock` taken for the first Host, as a client that starts one
        takes it."""
        self.root = root
        self._executor = executor
        self._lock = lock
        self._start()
        _hosts[Path(root).resolve()] = self

    def _start(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._started = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=asyncio.run, args=(self._run(),), name="inline-host", daemon=True)
        self._thread.start()
        self._started.wait()
        if self._error is not None:
            raise self._error
        reached(HostClient(self.root, interpreter=None).kind(), start=None)

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        try:
            executor = self._executor() if self._executor is not None else None
            lock, self._lock = self._lock, None
            host = Host(self.root, idle_exit_seconds=math.inf, executor=executor, lock=lock)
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

    def _end(self) -> None:
        if self._loop is not None and self._task is not None and self.running():
            self._loop.call_soon_threadsafe(self._task.cancel)
        self._thread.join()

    def stop(self) -> None:
        """End the Host as a signal ends one: its idle workers end, and a running delivery finishes in its thread."""
        self._end()
        if _hosts.get(Path(self.root).resolve()) is self:
            del _hosts[Path(self.root).resolve()]

    def restart(self, while_down: Callable[[], object] = lambda: None) -> None:
        """End the Host as `stop` does, call `while_down`, and serve a new one at the same root, which reads only what
        the first stored."""
        self._end()
        while_down()
        self._start()


@contextmanager
def inline_host_at(root: Path, *, executor: Callable[[], Executor] | None = InlineExecutor) -> Iterator[HostClient]:
    """A client of an `InlineHost` of the test's own at `root`, which is stopped when the block exits.

    Its live jobs are stopped when the block exits, unless it serves a venue session, whose controller ends its own.
    """
    from tests.support.host import job_row, wait_until

    client = HostClient(root, interpreter=None)
    client.prohibit_start()
    served = InlineHost(client.root, executor=executor)
    try:
        yield client
    finally:
        if served.running():
            try:
                rows = client.jobs()
            except Refused as error:
                if error.refusals[0].code not in ("session_fenced", "session_closing"):
                    raise
                rows = []
            live = [job["id"] for job in rows if job["outcome"] is None]
            if live:
                client.stop(live, "force")
                wait_until(lambda: all(job_row(client, job_id)["outcome"] is not None for job_id in live))
        served.stop()
        client.close()


def run_source(argv: list[str]) -> int:
    """The warm entrypoint of `inline_job`: run the job's source, then report success."""
    exec(compile(argv[0], "<inline job>", "exec"), {})
    append(current_delivery().event_log, "result", {"outcome": "succeeded"}, sync=True)
    return 0
