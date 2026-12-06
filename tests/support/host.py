"""Host fixtures, job helpers and the event-driven wait of the Host tests.

`host` is one Host per pytest process, shared by the tests that use it one after another. Its inputs are
fixed: it is started with the environment captured at session start, each test's keys are namespaced
(`run_job`, `token`), every job still live when a test ends is stopped, and the policy read at session start
is restored. A test that finds a different Host answering, or none, fails and the Host is replaced.
`FEEDBAX_TEST_PRIVATE_HOSTS=1` gives every test its own Host through the same fixture. Every Host a test starts,
directly or through a child process, has its pytest process as owner and exits when that process exits.

The fast tier starts no Host process. A test that takes a Host fixture (`HOST_FIXTURES`) and is not marked
`round` is refused at collection, unless `PENDING` lists it, which gives it the `round` mark. A start by a
`HostClient` in this process, and the `host` fixture, fail a test that is not marked `round` at the call. Starts by a
child process of the test are not seen here; `make test-record` fails a fast-tier test that spawned a Host or a
Studio server. `private_hosts` is where a test starts Hosts of its own, and it ends them afterwards;
`private_host` is a started Host there. The session-end sweep fails the run if a Host is left.

`inline_host` is a Host in the pytest process whose jobs run in it too (`tests/support/inline_host.py`); it starts
no process and is shared and cleaned up like `host`.

A job that holds its slot until released or stopped is `held_until_released` or `HELD_UNTIL_STOPPED`.

Loaded as a plugin by `tests/conftest.py`, which also brings the follower-thread check, the session-end
sweep of leaked processes and the `round` marker's rule.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
import asyncio
import itertools
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, TypeVar

import pytest

from feedbax.host import AdmissionItem, HostClient, HostError, Job, Launch
from feedbax.host import client as _client_module
from feedbax.host.io import OWNER_ENV
from tests.support.hang import HANG_SECONDS

if TYPE_CHECKING:
    from tests.support.inline_host import InlineHost

T = TypeVar("T")

PRIVATE_HOSTS_ENV = "FEEDBAX_TEST_PRIVATE_HOSTS"
FRESH_WORKERS_ENV = "FEEDBAX_HOST_FRESH_WORKERS"
FOLLOWER_THREAD = "studio-job-activity"
HOST_FIXTURES = frozenset({"host", "private_host", "private_hosts", "reusing_host"})
PENDING_SENTENCE = "Awaits its in-process form."
PENDING = (
    "tests/test_analyze_choices.py",
    "tests/test_analyze_objective.py",
    "tests/test_approved_session_recovery.py",
    "tests/test_blocked_inputs.py",
    "tests/test_canonical_evaluate_admission.py",
    "tests/test_checkpoint_placement.py",
    "tests/test_desktop_background_activity.py",
    "tests/test_desktop_environment_open.py::test_a_backends_second_start_compiles_no_unchanged_module_and_runs_an_edited_ones_new_code",
    "tests/test_desktop_environment_open.py::test_project_backend_parent_starts_workers_without_importing_their_applications",
    "tests/test_document_evaluate_variations.py",
    "tests/test_document_train_pair.py",
    "tests/test_effective_model_sweeps.py",
    "tests/test_evaluate_computation.py",
    "tests/test_evaluate_condition_coordinates.py",
    "tests/test_evaluate_field_port.py",
    "tests/test_evaluate_observations.py",
    "tests/test_evaluate_own_sweeps.py",
    "tests/test_external_model_owner.py",
    "tests/test_host_load_limits.py",
    "tests/test_host_session_attachment.py::test_real_attachments_share_host_and_adoption_fences_old_controller",
    "tests/test_list_inputs.py",
    "tests/test_list_subsets.py",
    "tests/test_listed_set_noise.py",
    "tests/test_live_evaluate.py",
    "tests/test_live_evaluate_qualification.py",
    "tests/test_loaded_model_execution.py",
    "tests/test_local_job_host.py",
    "tests/test_managed_derivative_operations.py",
    "tests/test_managed_evaluate_store.py",
    "tests/test_managed_project_cli_contract.py",
    "tests/test_map_dims.py::test_mapped_and_listed_outputs_stack_by_their_labels_when_run",
    "tests/test_model_archive.py",
    "tests/test_model_document_plan.py",
    "tests/test_plan_jobs_read.py",
    "tests/test_portable_loaded_model.py",
    "tests/test_progressive_plan.py::test_a_windows_first_plan_requests_join_the_early_read",
    "tests/test_progressive_plan.py::test_the_early_read_reads_the_results_and_writes_nothing",
    "tests/test_progressive_plan.py::test_the_structure_is_answered_while_the_results_are_read_and_cannot_state_one",
    "tests/test_project_analyze_plan.py",
    "tests/test_project_environment.py",
    "tests/test_project_environment.py::test_a_stale_lock_stops_the_launch_with_uvs_reason",
    "tests/test_project_parsimony.py",
    "tests/test_replay_response.py",
    "tests/test_saved_evaluate_variants.py",
    "tests/test_saved_finite_evaluate.py",
    "tests/test_saved_metric_condition.py",
    "tests/test_select_operation.py",
    "tests/test_session_rehearsal.py",
    "tests/test_shipped_linear_controller.py",
    "tests/test_stability_operations.py",
    "tests/test_studio_costs.py::test_a_field_edit_reads_the_saved_plan_once",
    "tests/test_studio_costs.py::test_a_repeated_plan_read_compiles_nothing_and_opens_no_object",
    "tests/test_studio_costs.py::test_the_first_figure_read_opens_only_that_figures_result_at_either_size",
    "tests/test_studio_costs.py::test_the_first_read_of_a_step_compiles_at_most_that_step_at_either_size",
    "tests/test_studio_folder_launcher.py::test_a_backend_killed_by_a_signal_is_started_again_on_the_same_socket",
    "tests/test_studio_folder_launcher.py::test_a_backend_that_exits_by_itself_ends_the_launcher_with_its_code",
    "tests/test_studio_job_activity.py",
    "tests/test_studio_launcher.py",
    "tests/test_studio_launcher.py::test_a_test_launcher_and_its_host_exit_with_the_test_runner",
    "tests/test_studio_trial_authoring.py",
    "tests/test_synthesis_runtime.py",
    "tests/test_target_profiles.py",
    "tests/test_text_project_status_cli.py",
    "tests/test_trial_gain.py",
    "tests/test_venue_watchdog.py::test_detached_watchdog_restarts_a_killed_host_before_cutoff",
    "tests/test_worker_reuse.py",
)
"""Tests in the round tier until they are converted to run in process.

A file stands for its tests that take a Host fixture; a test id (without parameters) for that test, which
starts a Host or a Studio server some other way.
"""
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
    except HostError as error:
        if error.code != "disconnected":
            raise
        return None


_NOT_ROUND = (
    "{nodeid} starts a Host and is not marked `round`. The fast tier starts no Host process: run it in process,"
    " or mark it `round` with one sentence saying what must really happen."
)


def _require_round(item: pytest.Item | None) -> None:
    if item is None or item.get_closest_marker("round") is None:
        pytest.fail(_NOT_ROUND.format(nodeid=item.nodeid if item is not None else "A fixture outside any test"))


def _recorded_launch(root: Path, interpreter: Path, env: Mapping[str, str] | None = None) -> subprocess.Popen:
    _require_round(_running)
    _client_starts.append(root.resolve())
    return _launch_host(root, interpreter, env)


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
    process = _launch_host(root, Path(sys.executable), env)
    log_path = root / "host.log"
    deadline = time.monotonic() + HANG_SECONDS
    while (pid := _answering(root)) is None:
        if process.poll() is not None:
            raise AssertionError(f"The Host exited at start with status {process.returncode}; see {log_path}.")
        if time.monotonic() >= deadline:
            raise AssertionError(f"The Host did not answer within {HANG_SECONDS} s; see {log_path}.")
        time.sleep(_STEP_SECONDS)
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
    from feedbax.application.bundle import new_application_registry_bundle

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

    An `inline_host` is ended and served again in this process; a delivery running in it finishes in its thread.
    A Host started by `host` comes back with its fixed environment and its Train worker warmed again; a
    `private_host` comes back through the client, with the environment of the moment.
    """
    before = host.ping()["pid"]
    if before == os.getpid():
        from tests.support.inline_host import inline_host_at

        inline = inline_host_at(host.root)
        assert inline is not None, f"No Host of this process serves at {host.root}."
        inline.restart()
        return
    started = _started.get(host.root)
    os.kill(before, signal.SIGKILL)
    if started is None:
        def new_pid():
            try:
                pid = host.ping()["pid"]
            except HostError as error:
                if error.code != "disconnected":
                    raise
                return None
            return pid if pid != before else None

        wait_until(new_pid)
        return
    wait_until(lambda: _answering(host.root) is None)
    _launch(host.root, started.env)
    warm_training(host)


def wait_until(read: Callable[[], T]) -> T:
    """Return the first truthy value of `read`, evaluating it again whenever the current test's Host changes.

    Between evaluations it long-polls the Host's events, so it waits at most `_LISTEN_SECONDS` for a change
    the Host does not record (a file a worker writes); without a Host it evaluates every `_STEP_SECONDS`.
    It fails after `HANG_SECONDS` with the states of the Host's live jobs.
    """
    listening = _listening
    deadline = time.monotonic() + HANG_SECONDS
    cursor = None
    while True:
        if listening is not None and cursor is None:
            cursor = _head(listening)
        value = read()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"The expected state did not arrive within {HANG_SECONDS} s. {_live_jobs(listening)}"
            )
        began = time.monotonic()
        if listening is not None and cursor is not None:
            try:
                cursor = listening.events(cursor, limit=1, wait=_LISTEN_SECONDS, start_host=False)["head"]
            except HostError as error:
                if error.code != "disconnected":
                    raise
                cursor = None
        time.sleep(max(0.0, _STEP_SECONDS - (time.monotonic() - began)))


async def wait_until_async(read: Callable[[], T]) -> T:
    """Return the first truthy value of `read` within a running event loop, evaluating it every `_STEP_SECONDS`.

    It fails after `HANG_SECONDS`.
    """
    deadline = time.monotonic() + HANG_SECONDS
    while not (value := read()):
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


def _head(client: HostClient) -> int | None:
    try:
        return client.events(0, limit=1, start_host=False)["head"]
    except HostError as error:
        if error.code != "disconnected":
            raise
        return None


def _live_jobs(client: HostClient | None) -> str:
    if client is None:
        return "No Host was being followed."
    try:
        live = [f"{job['id']}: {job['state']}" for job in client.jobs() if job["outcome"] is None]
    except HostError as error:
        return f"The Host did not answer: {error}."
    return f"Live jobs: {', '.join(live) or 'none'}."


def token(name: str) -> str:
    """A submission token of the current test, distinct from every other test's on a shared Host."""
    return f"{_namespace}{name}"


def run_job(name, source, *, project=None, request=None, edges=(), slot="compute"):
    return Job(
        f"{_namespace}{name}",
        project or f"{_namespace}project",
        request or name,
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


def admit(host, token, *jobs):
    return host.admit(token, [AdmissionItem(job.id, job) for job in jobs], record={})


def job_row(host, name, state=None):
    rows = host.jobs(job_id=name)
    return rows[0] if rows and (state is None or rows[0]["state"] == state) else None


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
        self.started = _launch(self.base / f"host-{next(self.roots)}", self.env)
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


@pytest.fixture(scope="session")
def _host_environment() -> dict[str, str]:
    return dict(os.environ)


@pytest.fixture(scope="session")
def _shared_host(tmp_path_factory, _host_environment) -> Iterator[_Served]:
    shared = _Served(tmp_path_factory.mktemp("shared-host"), _host_environment, itertools.count())
    shared.start()
    try:
        yield shared
    finally:
        shared.stop()


@pytest.fixture
def host(request, tmp_path, _host_environment) -> Iterator[HostClient]:
    """The pytest process's shared Host, or with `FEEDBAX_TEST_PRIVATE_HOSTS=1` one Host per test."""
    _require_round(request.node)
    namespace = f"t{next(_tests)}-"
    if os.environ.get(PRIVATE_HOSTS_ENV) != "1":
        yield from _serve(request.getfixturevalue("_shared_host"), namespace)
        return
    private = _Served(tmp_path, _host_environment, itertools.count())
    private.start()
    try:
        yield from _serve(private, namespace)
    finally:
        private.stop()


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

    inline = InlineHost(tmp_path_factory.mktemp("inline-host"))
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
    client = HostClient(private_hosts / "host", interpreter=Path(sys.executable))
    client.ping()
    with _following(client.root, ""):
        yield client


@pytest.fixture
def reusing_host(monkeypatch, request) -> HostClient:
    """A `private_host` whose workers serve deliveries one after another in every run of `make test-round`."""
    monkeypatch.delenv(FRESH_WORKERS_ENV, raising=False)
    return request.getfixturevalue("private_host")


@pytest.fixture(autouse=True)
def _no_follower_left() -> Iterator[None]:
    """Fail a test that leaves a Studio job-activity follower running."""
    before = set(threading.enumerate())
    yield
    left = [thread for thread in threading.enumerate() if thread.name == FOLLOWER_THREAD and thread not in before]
    if left:
        pytest.fail(f"The test left {len(left)} {FOLLOWER_THREAD} thread(s) running; close each JobActivity.")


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

    It can when the fixture is in its fixture closure, or in its module's namespace, from which a test can take it
    through `request.getfixturevalue` without the closure showing it.
    """
    fixtures = [globals()[name] for name in HOST_FIXTURES]
    module = getattr(item, "module", None)
    return any(
        definition.func.__module__ == __name__ and definition.func.__name__ in HOST_FIXTURES
        for definition in _active_definitions(item)
    ) or (module is not None and any(value is fixture for value in vars(module).values() for fixture in fixtures))


def _active_definitions(item: pytest.Item) -> Iterator:
    """The fixture definitions `item` runs: the closest of each name, and each one it overrides and requests."""
    for name, chain in getattr(item, "_fixtureinfo").name2fixturedefs.items():
        for definition in reversed(chain):
            yield definition
            if name not in definition.argnames:
                break


def _refusal(item: pytest.Item) -> str | None:
    """Mark `item` `round` if it is pending; otherwise why its marks refuse it, if they do."""
    if item.get_closest_marker("round") is None:
        file, _, test = item.nodeid.partition("::")
        host = takes_host(item)
        if f"{file}::{test.split('[', 1)[0]}" in PENDING or (host and file in PENDING):
            item.add_marker(pytest.mark.round(PENDING_SENTENCE))
        elif host:
            return (
                f"{item.nodeid} takes a Host fixture and is not marked `round`. The fast tier starts no Host"
                " process: run it in process, or mark it `round` with one sentence saying what must really happen."
            )
    for mark in item.iter_markers("round"):
        if mark.kwargs or len(mark.args) != 1 or not isinstance(mark.args[0], str) or not mark.args[0].strip():
            return f"{item.nodeid}: `round` takes one sentence saying what must really happen."
    return None


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Iterator[pytest.CollectReport]:
    """Mark the tests of `PENDING` `round`, and fail the collection of a test whose marks `_refusal` refuses.

    A refused test does not run, and the session fails.
    """
    report = yield
    if report.passed:
        refusals = [refusal for item in report.result if isinstance(item, pytest.Item) if (refusal := _refusal(item))]
        if refusals:
            report.outcome = "failed"
            report.longrepr = "\n".join(refusals)
    return report
