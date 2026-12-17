"""Host fixtures, job helpers and the event-driven wait of the Host tests.

`host` is one Host per pytest process, shared by the tests that use it one after another. Its inputs are
fixed: it is started with the environment captured at session start, each test's keys are namespaced
(`run_job`, `token`), every job still live when a test ends is stopped, and the policy read at session start
is restored. A test that finds a different Host answering, or none, fails and the Host is replaced. Every Host a test starts,
directly or through a child process, has its pytest process as owner and exits when that process exits.

In-process tests start no Host process. A test that takes a Host fixture (`HOST_FIXTURES`) and is not marked
`real_process` or `timed` is refused at collection, as is one marked both. A start by a `HostClient` in this process,
and the `host` fixture, fail a test that is not marked `real_process` or `timed` at the call. Starts by a child process of the test are not seen here; `make test-record` fails an in-process test that spawned a Host or a
Studio server. `private_hosts` is where a test starts Hosts of its own, and it ends them afterwards;
`private_host` is a started Host there. The session-end sweep fails the run if a Host is left. The default
Host root (`FEEDBAX_HOST_ROOT`) is a file for the whole session, so nothing reads or writes `~/.feedbax/host`.

`inline_host` is a Host in the pytest process whose jobs run in it too (`tests/support/inline_host.py`); it starts
no process and is shared and cleaned up like `host`; `private_inline_host` is one of the test's own. `local_host` is a
Host of the test's own in the pytest process whose workers are real processes, so it is a Host fixture too.

A job that holds its slot until released or stopped is `held_until_released` or `HELD_UNTIL_STOPPED`.

Loaded as a plugin by `tests/conftest.py`, which also brings the follower-thread check, the session-end
sweep of leaked processes and the `real_process` marker's rule.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from functools import cache
import asyncio
import gc
import itertools
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from typing import TYPE_CHECKING, TypeVar

import pytest

from feedbax.contracts.refusal import Refused
from feedbax.host import AdmissionItem, HostClient, Job, Launch
from feedbax.host import client as _client_module
from feedbax.desktop.release import AppPaths
from feedbax.file_feed import process_files as _process_files
from feedbax.home import HOME_VARIABLE
from feedbax.host.io import OWNER_ENV, private_directory
from feedbax.host.protocol import HostCursor
from scripts.full_suite import PROCESS_MARKS
from feedbax.process_state import Launched
from tests.support.hang import HANG_SECONDS
from tests.support.reach import reached
from tests.support.thread_failures import raise_if_thread_died


def no_guards(_project: str, _step: str) -> tuple:
    """A Resume's step guards when its step has none."""
    return ()


def resume(jobs, plan, job_id: str, token: str, *, guards=no_guards, remote=None, **options):
    """Resume attempt ``job_id`` as the page does: naming the saved row of ``plan`` whose request it ran, with
    the guards ``guards`` reads for its step; through ``remote``'s machines when given."""
    from feedbax.jobs import resumed_run
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.train_job import read_named_train_job

    rows = [row for row in jobs.host.jobs(job_id=job_id) if row["project"] == plan.project_id]
    if rows:
        request = rows[0]["request"]
    else:
        held = read_named_train_job(ImmutableArtifactBlobProvider(plan.store_path), job_id)
        assert held is not None, f"neither the Host nor the Store holds {job_id}"
        request = held.request.id
    (key,) = [run.key for run in plan.plan.runs if run.request_id == request]
    run = resumed_run(plan, key)
    step = tuple(guards(run.project, key.step))
    if remote is not None:
        return remote.resume(jobs, run, job_id, token, guards=step, **options)
    return jobs.resume(run, job_id, token, guards=step, **options)

if TYPE_CHECKING:
    from tests.support.inline_host import InlineHost

T = TypeVar("T")

FOLLOWER_THREAD = "studio-job-activity"
READER_THREADS = frozenset({"compile-session"})
"""Threads that hold a project's reader and end by themselves, without its being closed."""
HOST_FIXTURES = frozenset({"host", "private_host", "private_hosts", "local_host"})
_STEP_SECONDS = 0.02
_LISTEN_SECONDS = 0.2


@dataclass
class _Started:
    """A Host this module started, with the environment every start of it uses."""

    root: Path
    env: Mapping[str, str]
    pid: int


_started: dict[Path, _Started] = {}
_launch_host = _client_module.launch_host
_client_starts: list[Path] = []
_running: pytest.Item | None = None
_listening: HostClient | None = None
_namespace = ""
_tests = itertools.count()


def _client(root: Path) -> HostClient:
    client = HostClient(root, interpreter=None)
    client.prohibit_start()
    return client


def _answering(root: Path) -> int | None:
    try:
        return _client(root).ping()["pid"]
    except Refused as error:
        if error.refusals[0].code not in ("host_disconnected", "host_unanswered"):
            raise
        return None


_NOT_ROUND = (
    "{nodeid} starts a Host and is not marked `real_process`. In-process tests start no Host process: run it in process,"
    " or mark it `real_process` with one sentence saying what must really happen."
)


def _starts_processes(item: pytest.Item) -> bool:
    return any(item.get_closest_marker(name) is not None for name in PROCESS_MARKS)


def _require_round(item: pytest.Item | None) -> None:
    if item is None or not _starts_processes(item):
        pytest.fail(_NOT_ROUND.format(nodeid=item.nodeid if item is not None else "A fixture outside any test"))


def _recorded_launch(
    root: Path, interpreter: Path, env: Mapping[str, str] | None = None, *, owner: int | None = None, lock: int,
) -> subprocess.Popen:
    _require_round(_running)
    _client_starts.append(root.resolve())
    return _launch_host(root, interpreter, env, owner=owner, lock=lock)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    global _running
    _running = item
    try:
        return (yield)
    finally:
        _running = None


def pytest_configure(config: pytest.Config) -> None:
    os.environ[OWNER_ENV] = str(os.getpid())
    _client_module.launch_host = _recorded_launch


def _launch(root: Path, env: Mapping[str, str]) -> _Started:
    log = private_directory(root) / "host.log"

    def start(lock: int) -> Launched:
        return Launched(_launch_host(root, Path(sys.executable), env, lock=lock).poll, log)

    pid = reached(_client(root).kind(), start=start, log=log)["pid"]
    started = _Started(root.resolve(), env, pid)
    _started[started.root] = started
    return started


def _stop_live(client: HostClient) -> None:
    live = [job["id"] for job in client.jobs() if job["outcome"] is None]
    if live:
        client.stop(live, "force")
        wait_until(lambda: all(job_row(client, job_id)["outcome"] is not None for job_id in live))


@cache
def _registries():
    from tests.support.application_registry import new_application_registry_bundle

    return new_application_registry_bundle()


def warm_training(host: HostClient) -> None:
    """Have the Host keep the Train worker that `JobService` launches from this process imported."""
    from feedbax.jobs import JobService

    JobService(host, _registries()).warm()


def worker_environment(service, env: Mapping[str, str]) -> None:
    """Add `env` to every worker launch of a `JobService`, so it reaches workers without the Host's environment."""
    for name in ("_training_worker", "_evaluation_worker", "_light_worker"):
        launch = getattr(service, name)
        setattr(service, name, replace(launch, env=launch.env | dict(env)))


def restart(host: HostClient) -> None:
    """Kill the Host at `host.root` and wait until a new Host answers there.

    A Host served in this process (`inline_host`, `local_host`) is ended and served again here; a delivery running
    in an inline worker finishes in its thread.
    A Host started by `host` comes back with its fixed environment and its Train worker warmed again; a
    `private_host` comes back through the client, with the environment of the moment.
    """
    from tests.support.inline_host import serving_at

    if (inline := serving_at(host.root)) is not None:
        inline.restart()
        return
    before = host.ping()["pid"]
    started = _started.get(host.root)
    os.kill(before, signal.SIGKILL)
    if started is None:
        def new_pid():
            try:
                pid = host.ping()["pid"]
            except Refused as error:
                if error.refusals[0].code not in ("host_disconnected", "host_unanswered"):
                    raise
                return None
            return pid if pid != before else None

        wait_until(new_pid)
        return
    wait_until(lambda: _answering(host.root) is None)
    _launch(host.root, started.env)
    warm_training(host)


def wait_until(read: Callable[[], T]) -> T:
    """Return the first truthy value of `read`, evaluating it again whenever the current test's Host records a change.

    Between evaluations it long-polls the Host's events, so it waits at most `_LISTEN_SECONDS` for a change
    the Host does not record (a file a worker writes); without a Host it evaluates every `_STEP_SECONDS`.
    It fails after `HANG_SECONDS` with the states of the Host's live jobs, and at once, with the traceback, when a
    thread of the process dies (`tests/support/thread_failures.py`).
    """
    listening = _listening
    deadline = time.monotonic() + HANG_SECONDS
    cursor = None
    while True:
        if listening is not None and cursor is None:
            cursor = _head(listening)
        raise_if_thread_died()
        value = read()
        if value:
            return value
        raise_if_thread_died()
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"The expected state did not arrive within {HANG_SECONDS} s. {_live_jobs(listening)}"
            )
        if listening is not None and cursor is not None:
            try:
                page = listening.events(cursor, limit=1, wait=_LISTEN_SECONDS, start_host=False)
                cursor = page["head"] if "head" in page else page["cursor"]
                continue
            except Refused as error:
                if error.refusals[0].code not in ("host_disconnected", "host_unanswered"):
                    raise
                cursor = None
        time.sleep(_STEP_SECONDS)


async def wait_until_async(read: Callable[[], T]) -> T:
    """Return the first truthy value of `read` within a running event loop, evaluating it every `_STEP_SECONDS`.

    It fails after `HANG_SECONDS`.
    """
    deadline = time.monotonic() + HANG_SECONDS
    while not (value := read()):
        raise_if_thread_died()
        if time.monotonic() >= deadline:
            raise AssertionError(f"The expected state did not arrive within {HANG_SECONDS} s.")
        await asyncio.sleep(_STEP_SECONDS)
    return value


def until_exists(*paths: str, indent: str = "") -> str:
    """Source of a statement that waits until a file exists at one of `paths`, each a Python expression.

    It goes into the source of a job or a worker module a test writes; `indent` prefixes each of its lines.
    """
    source = (
        "import pathlib as _pathlib, time as _time\n"
        f"while not any(_pathlib.Path(_path).exists() for _path in ({', '.join(paths)},)):\n"
        f"    _time.sleep({_STEP_SECONDS / 2})\n"
    )
    return "".join(f"{indent}{line}\n" for line in source.splitlines())


def held_until_released(release: Path) -> str:
    """Source of a job that holds its slot until a file exists at `release`."""
    return until_exists(repr(str(release)))


HELD_UNTIL_STOPPED = "import threading\nthreading.Event().wait()\n"
"""Source of a job that holds its slot until it is stopped."""


def stream_start(host: HostClient) -> HostCursor:
    """The cursor before the first event of the Host's current database."""
    return {"instance": host.ping()["stream_id"], "position": 0}


def _head(client: HostClient) -> HostCursor | None:
    try:
        return client.events(None, start_host=False)["cursor"]
    except Refused as error:
        if error.refusals[0].code not in ("host_disconnected", "host_unanswered"):
            raise
        return None


def _live_jobs(client: HostClient | None) -> str:
    if client is None:
        return "No Host was being followed."
    try:
        live = [f"{job['id']}: {job['state']}" for job in client.jobs() if job["outcome"] is None]
    except Refused as error:
        return f"The Host did not answer: {error}."
    return f"Live jobs: {', '.join(live) or 'none'}."


def host_home(host: HostClient) -> Path:
    """The Studio home whose Host is ``host``, which a command addresses to reach it."""
    home = host.root.parents[1]
    assert AppPaths.resolve(instance_root=home).host == host.root, f"The Host at {host.root} belongs to no home."
    return home


def vm_steps(db: sqlite3.Connection, operation: Callable[[], T]) -> tuple[int, T]:
    """The SQLite virtual-machine steps `operation` takes on `db`, and what it returned; the measure of the Host's
    count tests."""
    steps = 0

    def step() -> int:
        nonlocal steps
        steps += 1
        return 0

    db.set_progress_handler(step, 1)
    try:
        value = operation()
    finally:
        db.set_progress_handler(None, 0)
    return steps, value


def token(name: str) -> str:
    """A submission token of the current test, distinct from every other test's on a shared Host."""
    return f"{_namespace}{name}"


def run_job(name, source, *, project=None, request=None, edges=(), slot="compute"):
    return Job(
        f"{_namespace}{name}",
        project or f"{_namespace}project",
        {request or name: "kept"},
        Launch((sys.executable, "-c", source)),
        edges=edges,
        slot=slot,
    )


INLINE_SOURCE = "tests.support.inline_host:run_source"


def inline_job(name, source, **kwargs):
    """`run_job` for an `inline_host`, whose worker runs `source` in this process and then succeeds.

    The job cannot be stopped while `source` runs; a held job must be released.
    """
    job = run_job(name, source, **kwargs)
    return replace(job, launch=Launch((sys.executable, source), cwd=os.getcwd(), warm_entrypoint=INLINE_SOURCE))


def host_identity(ping: dict) -> dict:
    """A Host's `ping` reply without the write it names, which changes from one ping to the next."""
    return {key: value for key, value in ping.items() if key != "writing"}


def admit(host, token, *jobs):
    return host.admit(token, [AdmissionItem(job.id, job) for job in jobs], record={})


def job_row(host, name, state=None):
    rows = host.jobs(job_id=name)
    return rows[0] if rows and (state is None or rows[0]["state"] == state) else None


def evaluation_points(host, job_id: str) -> list[dict]:
    """The points the live Evaluate `job_id` accepted, in the order accepted, each with the cursor of the checkpoint
    publication it scores."""
    with closing(sqlite3.connect(host.root / "host.sqlite")) as db:
        rows = db.execute(
            "SELECT publication_cursor, data FROM evaluation_points WHERE evaluation=? ORDER BY rowid", (job_id,)
        ).fetchall()
    return [json.loads(data) | {"publication_cursor": cursor} for cursor, data in rows]


def ended(host, job_id) -> dict:
    """Wait for the job ``job_id`` to end and return its row."""
    return wait_until(lambda: row if (row := job_row(host, job_id)) and row["outcome"] is not None else None)


def run_rows(jobs, folders, plan, keys, *, name: str | None = None, again=()) -> list[dict]:
    """Admit the runs ``keys`` of the saved ``plan`` through ``jobs`` and wait for each job to end; each job's row, in
    admission order. Every run must be admitted and must succeed."""
    keys = tuple(keys)
    items = jobs.admit_plan(folders, plan, run_keys=keys, token=token(name or keys[0].step), again=tuple(again)).items
    rows = []
    for item in items:
        assert item.disposition == "admitted", item
        row = ended(jobs.host, item.job_id)
        assert row["state"] == "succeeded", row["outcome"]
        rows.append(row)
    return rows


@contextmanager
def _following(root: Path, namespace: str) -> Iterator[None]:
    global _listening, _namespace
    _listening, _namespace = _client(root), namespace
    try:
        yield
    finally:
        _listening, _namespace = None, ""


@dataclass
class _Served:
    """A Host that `host` serves, replaced by a clean one under a new root when it is found changed."""

    base: Path
    env: Mapping[str, str]
    roots: Iterator[int]
    started: _Started | None = None
    policy: dict[str, int] | None = None

    def start(self) -> _Started:
        self.started = _launch(AppPaths.resolve(instance_root=self.base / f"home-{next(self.roots)}").host, self.env)
        if self.policy is None:
            self.policy = _client(self.started.root).policy()
        return self.started

    def answering(self) -> str | None:
        """Why the Host answering at the root is not the one this process started there, if it is not."""
        assert self.started is not None
        expected = _started[self.started.root].pid
        pid = _answering(self.started.root)
        if pid == expected:
            return None
        return f"Host {expected} was expected at {self.started.root}, and {pid or 'no Host'} answered"

    def replace(self) -> None:
        assert self.started is not None
        root = self.started.root
        for pid in {_started[root].pid, _answering(root)} - {None}:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        wait_until(lambda: _answering(root) is None)
        self.start()

    def stop(self) -> None:
        if self.started is not None:
            _client(self.started.root).shutdown()


@pytest.fixture(scope="session", autouse=True)
def _default_root_is_a_file(tmp_path_factory) -> Iterator[None]:
    """Make the default Host root and the default home files, so that a Host no fixture gave a root, or a command
    given no home, fails at once, here or in a child."""
    root = tmp_path_factory.getbasetemp() / "default-host-root"
    root.touch()
    home = tmp_path_factory.getbasetemp() / "default-home"
    home.touch()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FEEDBAX_HOST_ROOT", str(root))
        patch.setenv(HOME_VARIABLE, str(home))
        yield


@pytest.fixture(scope="session")
def _host_environment() -> dict[str, str]:
    return dict(os.environ)


@pytest.fixture(scope="session")
def _shared_host(_host_environment) -> Iterator[_Served]:
    # Under /tmp, so that the sockets of a Service at the home fit in a socket address.
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as base:
        shared = _Served(Path(base).resolve(), _host_environment, itertools.count())
        shared.start()
        try:
            yield shared
        finally:
            shared.stop()


@pytest.fixture
def host(request) -> Iterator[HostClient]:
    """The pytest process's shared Host."""
    _require_round(request.node)
    yield from _serve(request.getfixturevalue("_shared_host"), f"t{next(_tests)}-")


def _serve(served: _Served, namespace: str) -> Iterator[HostClient]:
    if (changed := served.answering()) is not None:
        served.replace()
        pytest.fail(f"The Host changed before this test: {changed}. It was replaced.")
    root = served.started.root
    with _following(root, namespace):
        yield _client(root)
        if (changed := served.answering()) is not None:
            served.replace()
            pytest.fail(f"This test changed the Host: {changed}. It was replaced.")
        admin = _client(root)
        _stop_live(admin)
        admin.policy(**served.policy)


@pytest.fixture(scope="session")
def _shared_inline_host(tmp_path_factory) -> Iterator["InlineHost"]:
    from tests.support.inline_host import InlineHost

    inline = InlineHost(AppPaths.resolve(instance_root=tmp_path_factory.mktemp("inline-home")).host)
    try:
        yield inline
    finally:
        inline.stop()


@pytest.fixture
def inline_host(_shared_inline_host) -> Iterator[HostClient]:
    """The pytest process's Host that runs in this process and runs its jobs' deliveries here; see `inline_host`.

    It is shared like `host`: each test's keys are namespaced, its live jobs are stopped when it ends, and the
    policy is restored.
    """
    inline = _shared_inline_host
    if not inline.running():
        pytest.fail(f"The inline Host at {inline.root} has stopped.")
    admin = _client(inline.root)
    policy = admin.policy()
    with _following(inline.root, f"t{next(_tests)}-"):
        yield _client(inline.root)
        _stop_live(admin)
        admin.policy(**policy)


@pytest.fixture(scope="module")
def module_inline_host(request, _shared_inline_host) -> Iterator[HostClient]:
    """`inline_host` for a module-scoped fixture whose jobs run once for the module's tests.

    Its keys are namespaced by each setup, since a worker that runs the module's tests apart sets it up again on the
    same Host; the jobs it admits must have ended when the fixture's setup returns.
    """
    inline = _shared_inline_host
    if not inline.running():
        pytest.fail(f"The inline Host at {inline.root} has stopped.")
    with _following(inline.root, f"{request.module.__name__}-{next(_tests)}-"):
        yield _client(inline.root)


@pytest.fixture
def local_host(tmp_path) -> Iterator[HostClient]:
    """A Host of the test's own, served in this process, whose workers are real processes; see `inline_host_at`.

    `restart` ends it and serves its root with a new one, as a signal ends a Host process and a client starts another.
    """
    from tests.support.inline_host import inline_host_at

    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "local-home").host, executor=None) as client, _following(client.root, ""):
        yield client


@pytest.fixture
def private_inline_host(tmp_path) -> Iterator[HostClient]:
    """A Host of the test's own, served in this process, whose jobs run in this process too; see `inline_host_at`.

    It is for a test that needs a root of its own; `inline_host` is the shared one.
    """
    from tests.support.inline_host import inline_host_at

    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "inline-home").host) as client, _following(client.root, ""):
        yield client


@pytest.fixture
def private_hosts(tmp_path) -> Iterator[Path]:
    """The directory under which this test starts Hosts of its own; each is ended when the test ends."""
    directory = (tmp_path / "hosts").resolve()
    directory.mkdir()
    yield directory
    for root in dict.fromkeys(_client_starts):
        if root.is_relative_to(directory):
            _client(root).shutdown()
    _client_starts.clear()


@pytest.fixture
def private_host(private_hosts) -> Iterator[HostClient]:
    """A Host of the test's own under `private_hosts`, started with the environment of the moment."""
    client = HostClient(AppPaths.resolve(instance_root=private_hosts / "home").host, interpreter=Path(sys.executable))
    client.ping()
    with _following(client.root, ""):
        yield client


@pytest.fixture(autouse=True)
def _no_follower_left() -> Iterator[None]:
    """Fail a test that leaves a Studio job-activity follower running."""
    before = set(threading.enumerate())
    yield
    left = [thread for thread in threading.enumerate() if thread.name == FOLLOWER_THREAD and thread not in before]
    if left:
        pytest.fail(f"The test left {len(left)} {FOLLOWER_THREAD} thread(s) running; close each JobActivity.")


_watched_before: pytest.StashKey[frozenset[str]] = pytest.StashKey()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Iterator[None]:
    try:
        return (yield)
    finally:
        item.stash[_watched_before] = _watched()


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> Iterator[None]:
    """Fail a test that leaves the process's file source watching what it read: what a reader watched leaves with it.
    What a wider fixture holds was watched when the test's setup ended. Outermost, so that the captured log records,
    whose tracebacks hold the frames of a refused request, are let go first."""
    result = yield
    watched = item.stash.get(_watched_before, frozenset())
    if _watched() - watched:
        # The test's fixture values are let go here, as pytest does after this hook, and readers in reference cycles
        # release their handles when collected.
        if isinstance(item, pytest.Function):
            item.funcargs.clear()
        let_go()
        if watches := _watched() - watched:
            pytest.fail(f"The test left the process's file source watching {sorted(watches)}; close each reader.")
    return result


def let_go() -> None:
    """Collect the readers nothing holds, once the threads that hold one only until they finish have finished: a
    compile's, which works on after it has answered its last request, and the file source's follower, in a call to a
    reader. Each is waited on by its state."""
    for thread in threading.enumerate():
        if thread.name in READER_THREADS:
            thread.join(HANG_SECONDS)
    files, follower = _process_files()
    follower.delivered(files.journal.cursor, HANG_SECONDS)
    _collect()


def _collect() -> None:
    """Collect every generation. While another thread is in a collection, which can yield to this one in a finalizer or
    a callback, `gc.collect` returns at once and collects nothing; that collection's end is waited for."""
    collected = False
    ended = threading.Event()
    here = threading.get_ident()

    def seen(phase: str, info: Mapping[str, int]) -> None:
        nonlocal collected
        if phase == "stop":
            ended.set()
        elif threading.get_ident() == here and info["generation"] == 2:
            collected = True

    gc.callbacks.append(seen)
    try:
        while True:
            gc.collect()
            if collected:
                return
            if not ended.wait(HANG_SECONDS):
                pytest.fail(f"Another thread has been collecting garbage for {HANG_SECONDS} s.")
    finally:
        gc.callbacks.remove(seen)


def _watched() -> frozenset[str]:
    """What the process's file source watches, without starting it."""
    return _process_files()[0].watches() if _process_files.cache_info().currsize else frozenset()


_LEAK_GRACE_SECONDS = 1.0
_interrupted: pytest.StashKey[list[str]] = pytest.StashKey()


def _processes() -> dict[int, tuple[int, str]]:
    listing = subprocess.run(
        ["ps", "-axww", "-o", "pid=,ppid=,command="], capture_output=True, text=True, check=True,
        timeout=HANG_SECONDS,
    ).stdout
    processes = {}
    for line in listing.splitlines():
        pid, ppid, *command = line.split(None, 2)
        processes[int(pid)] = (int(ppid), command[0] if command else "")
    return processes


def _running_under(roots: list[Path]) -> dict[int, tuple[Path, str]]:
    """Python processes other than this one and its ancestors whose command line names a path under `roots`.

    That is every Host, relay, venue watchdog, launcher and worker a test started there, whatever its role.
    """
    processes = _processes()
    ancestors, pid = set(), os.getpid()
    while pid in processes and pid not in ancestors:
        ancestors.add(pid)
        pid = processes[pid][0]
    names = {root.name for root in roots}
    found = {}
    for pid, (_, command) in processes.items():
        if pid in ancestors or not Path(command.partition(" ")[0]).name.lower().startswith("python"):
            continue
        for token in command.replace("=", " ").split():
            if not token.startswith("/") or not any(name in token for name in names):
                continue
            path = Path(token).resolve()
            if root := next((root for root in roots if path.is_relative_to(root)), None):
                found[pid] = (root, command)
                break
    return found


def _end_all_under(roots: list[Path]) -> dict[int, tuple[Path, str]]:
    """End every process under `roots` until none is left, and return those that were found running.

    A process still running after a short grace is ended; a watchdog may restart a Host in the meantime,
    so the scan repeats until it finds nothing.
    """
    deadline = time.monotonic() + _LEAK_GRACE_SECONDS
    while (running := _running_under(roots)) and time.monotonic() < deadline:
        time.sleep(_STEP_SECONDS)
    ended = dict(running)
    deadline = time.monotonic() + HANG_SECONDS
    while running:
        if time.monotonic() >= deadline:
            raise AssertionError(f"Processes under {roots} could not be ended: {sorted(running)}")
        for pid in running:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(_STEP_SECONDS)
        running = _running_under(roots)
        ended.update(running)
    return ended


def _owned(root: Path) -> bool:
    """Whether the pytest process that made the numbered temporary root `root` is still running."""
    try:
        pid = int((root / ".lock").read_text())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def _listing(ended: dict[int, tuple[Path, str]]) -> list[str]:
    return [f"  {pid}: {command[:300]}" for pid, (_, command) in sorted(ended.items())]


def _report(session: pytest.Session, title: str, lines: list[str]) -> None:
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_sep("=", title, red=True)
        for line in lines:
            reporter.write_line(line)
    else:
        print("\n".join([title, *lines]), file=sys.stderr)


def pytest_sessionstart(session: pytest.Session) -> None:
    """In the controller, end what an earlier run that is no longer running left under its temporary root.

    A run that is killed never reaches its own sweep; its numbered root keeps a `.lock` naming a dead pid.
    """
    if hasattr(session.config, "workerinput") or session.config.option.basetemp:
        return
    parent = session.config._tmp_path_factory.getbasetemp().resolve().parent
    orphans = [root.resolve() for root in parent.glob("pytest-*")
               if root.is_dir() and not root.is_symlink() and not _owned(root)]
    ended = _end_all_under(orphans) if orphans else {}
    if ended:
        roots = sorted({str(root) for root, _ in ended.values()})
        session.config.stash[_interrupted] = [
            f"Processes left by an earlier test run that is no longer running, under {', '.join(roots)},"
            " were still running and were ended:",
            *_listing(ended),
        ]


def pytest_sessionfinish(session: pytest.Session) -> None:
    """In the controller, end every process still running under the invocation's temporary root and fail the run."""
    if hasattr(session.config, "workerinput"):
        return
    root = session.config._tmp_path_factory.getbasetemp().resolve()
    lines = session.config.stash.get(_interrupted, [])
    if ended := _end_all_under([root]):
        lines = [*lines, "Processes were still running at the end of the session and were ended:", *_listing(ended)]
    if lines:
        _report(session, "leaked processes", lines)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def takes_host(item: pytest.Item) -> bool:
    """Whether `item` can reach a Host fixture of this module.

    It can when a definition it runs is one, or when one is in its module's namespace, from which a test can take
    it through `request.getfixturevalue` without the closure showing it. A Host fixture overridden by one that does
    not request it (a module's `host` that returns `inline_host`) is not reached.
    """
    fixtures = [globals()[name] for name in HOST_FIXTURES]
    module = getattr(item, "module", None)
    return any(
        definition.func.__module__ == __name__ and definition.func.__name__ in HOST_FIXTURES
        for definition in _reached(item)
    ) or (module is not None and any(value is fixture for value in vars(module).values() for fixture in fixtures))


def _reached(item: pytest.Item) -> Iterator:
    """The fixture definitions `item` runs: the closest of each name, and each one it overrides and requests."""
    for name, chain in getattr(item, "_fixtureinfo").name2fixturedefs.items():
        for definition in reversed(chain):
            yield definition
            if name not in definition.argnames:
                break


def _refusal(item: pytest.Item) -> str | None:
    """Why `item`'s marks refuse it, if they do."""
    if all(item.get_closest_marker(name) is not None for name in PROCESS_MARKS):
        return f"{item.nodeid} is marked both `real_process` and `timed`; a timed test is marked `timed` alone."
    if not _starts_processes(item) and takes_host(item):
        return (
            f"{item.nodeid} takes a Host fixture and is not marked `real_process`. In-process tests start no Host"
            " process: run it in process, or mark it `real_process` with one sentence saying what must really happen."
        )
    for name in (*PROCESS_MARKS, "distribution"):
        for mark in item.iter_markers(name):
            if mark.kwargs or len(mark.args) != 1 or not isinstance(mark.args[0], str) or not mark.args[0].strip():
                return f"{item.nodeid}: `{name}` takes one sentence saying what must really happen."
    return None


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Iterator[pytest.CollectReport]:
    """Fail the collection of a test whose marks `_refusal` refuses.

    A refused test does not run, and the session fails.
    """
    report = yield
    if report.passed:
        refusals = [refusal for item in report.result if isinstance(item, pytest.Item) if (refusal := _refusal(item))]
        if refusals:
            report.outcome = "failed"
            report.longrepr = "\n".join(refusals)
    return report


def request_of(job: Job) -> str:
    """The one request ``job`` answers."""
    (request,) = job.requests
    return request
