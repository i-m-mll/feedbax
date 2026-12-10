"""What Studio answers before a project's plan is read, and the plan read that starts with the backend."""

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import gc
import json
from pathlib import Path
import threading
from threading import Barrier, BrokenBarrierError, Event, Thread, current_thread
from urllib.parse import urlencode

from fastapi.testclient import TestClient
import pytest

from feedbax import project_folder
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.effective_success import INDEX_REF, decode_success_index
from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStructure
from feedbax.host import HostClient, HostError
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.planner import collection
from feedbax.planner.collection import collect_less_often
from feedbax.jobs import JobService
from feedbax.home import WEB_DATA_VARIABLE
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.result_accounts import ResultView
from feedbax.web.api import projects as project_routes
from feedbax.web.app import create_app
from feedbax.web.services.project_plan import ProjectPlanService
from tests.support.event_stream import frames_until
from tests.support.checked_runs import requested_train_runs, sent_event, with_step_event
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.support.managed_train_fixture import managed_train_project
from tests.support.populated_project import SMALL, saved_project
from tests.test_studio_costs import _absent_host, _opened  # noqa: F401  (the fixture applies here too)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


class _Gate:
    """Holds the calls it is asked to until it opens."""

    def __init__(self) -> None:
        self.reached, self.opened = Event(), Event()
        self.held: list[Thread] = []

    def wait(self) -> None:
        self.held.append(current_thread())
        self.reached.set()
        assert self.opened.wait(HANG_SECONDS)


@pytest.fixture
def gate():
    """A gate, opened when the test ends; a read ahead that it held is then waited for, so that it ends in its test."""
    gate = _Gate()
    yield gate
    gate.opened.set()
    for thread in gate.held:
        if thread.name == "plan-read-ahead":
            thread.join(HANG_SECONDS)
            assert not thread.is_alive()


def _hold(monkeypatch, gate: _Gate, owner, name: str) -> None:
    """Hold each call of ``owner.name`` at the gate."""
    original = getattr(owner, name)

    def held(*args, **kwargs):
        gate.wait()
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, held)


def _open_in_place(tmp_path: Path, folder: Path):
    return create_app(
        projects_dir=tmp_path / "projects", opened_folders=((folder, None),), automatic_run="off",
    )


def _project_id(client: TestClient) -> str:
    (location,) = client.app.state.project_folders._known_locations.values()
    return location.project_id


def _project_url(client: TestClient) -> str:
    return f"/api/projects/{_project_id(client)}"


def _answered(response):
    assert response.status_code == 200, response.text
    return response.json()


def _continued_train(folder: Path) -> None:
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["steps"]["continued"] = {
        "label": "Continued", "kind": "train", "base": {"step": "train"},
        "inputs": {"checkpoint": {"step": "train", "checkpoint": "last"}},
        "deltas": [{"layer_id": "initialize", "patches": [
            {"path": "checkpoint_initialization", "op": "add", "value": "initialize_from"},
        ]}],
    }
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project=folder.name, store="results"),
    ).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)


def test_what_the_author_wrote_is_answered_while_the_plan_compiles(tmp_path, monkeypatch, gate):
    """Caught: the project, the catalog or a Train's fields wait for the plan; or an edit waits for the early read to
    end."""
    folder = tmp_path / "authored"
    _continued_train(folder)
    _hold(monkeypatch, gate, project_folder, "open_compiler")
    # A test client returns from a request once its background work has ended, and this compile is held.
    monkeypatch.setattr(project_routes, "_compile_saved_revision", lambda *_: None)
    workers = ThreadPoolExecutor()

    def ask(send, *args, **kwargs):
        return _answered(workers.submit(send, *args, **kwargs).result(HANG_SECONDS / 2))

    with TestClient(_open_in_place(tmp_path, folder)) as client:
        assert gate.reached.wait(HANG_SECONDS)
        url = _project_url(client)
        revision = ask(client.get, url)["revision"]
        assert ask(client.get, "/api/projects/authoring/catalog")["registries"]
        for step in ("train", "continued"):
            read = ask(client.post, f"{url}/authoring/train/{step}", json={"revision": revision})
            assert read["fields"], step
            assert ask(client.post, f"{url}/authoring/train/{step}/fields", json={"revision": revision})["fields"], step
        edited = ask(client.patch, url, json={"revision": revision, "files": [{
            "address": {"kind": "step", "id": "train"},
            "patches": [{"op": "replace", "path": "/label", "value": "Renamed"}],
        }]})
        assert edited["project"]["steps"]["train"]["label"] == "Renamed"
        assert not gate.opened.is_set()
        gate.opened.set()


def test_closing_the_application_ends_its_compile_and_check_threads(tmp_path, monkeypatch):
    """Caught: a compile or a check that goes on after its application has closed, reading a closed Host client."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)
    started: list[Thread] = []
    start = Thread.start

    def recorded(thread: Thread) -> None:
        started.append(thread)
        start(thread)

    monkeypatch.setattr(Thread, "start", recorded)
    with TestClient(_open_in_place(tmp_path, folder)) as client:
        revision = _answered(client.get(_project_url(client)))["revision"]
        arrived = Event()
        with client.app.state.project_folders.step_events.subscribed([_project_id(client)], arrived.set) as events:
            _answered(client.get(f"{_project_url(client)}/train-runs", params={"revision": revision}))
            # A check thread starts once a step compiles; the application closes while it may still be checking.
            while not any(isinstance(event, StudioPlanStepChecked) for event in events()):
                assert arrived.wait(HANG_SECONDS)
                arrived.clear()
    sessions = [thread for thread in started if thread.name in {"compile-session", "plan-check"}]
    assert {thread.name for thread in sessions} == {"compile-session", "plan-check"}
    assert not [thread.name for thread in sessions if thread.is_alive()]


def test_a_check_waiting_on_the_host_does_not_hold_the_application_open(tmp_path, monkeypatch):
    """Caught: closing the application waits on a check whose Host call only the closing of the Host client ends, as a
    quit or a backend restart would; or that check reports a failure the closing caused."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)
    waiting, closed = Event(), Event()
    read, close = JobService.read_plan_attempts, HostClient.close

    def answered_on_close(self, *args, **kwargs):
        if current_thread().name != "plan-check":
            return read(self, *args, **kwargs)
        waiting.set()
        assert closed.wait(HANG_SECONDS)
        raise HostError("disconnected", "The Host client closed.")

    def closing(self) -> None:
        closed.set()
        close(self)

    monkeypatch.setattr(JobService, "read_plan_attempts", answered_on_close)
    monkeypatch.setattr(HostClient, "close", closing)
    client = TestClient(_open_in_place(tmp_path, folder)).__enter__()
    project = _project_id(client)
    with client.app.state.project_folders.step_events.subscribed([project]) as events:
        revision = _answered(client.get(_project_url(client)))["revision"]
        _answered(client.get(f"{_project_url(client)}/train-runs", params={"revision": revision}))
        assert waiting.wait(HANG_SECONDS)
        ThreadPoolExecutor().submit(client.__exit__, None, None, None).result(HANG_SECONDS / 2)
        assert not [event for event in events() if isinstance(event, StudioPlanCheckFailed)]


def test_a_failed_check_names_its_steps_and_the_next_request_checks_them_again(tmp_path, monkeypatch):
    """Caught: a check that fails leaves its steps pending for good, says nothing on the event connection, or keeps
    them failed when the Host answers again."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)
    check = ProjectPlanService._check_steps

    def unavailable(*_args, **_kwargs):
        raise HostError("unavailable", "The Host is not running.")

    monkeypatch.setattr(ProjectPlanService, "_check_steps", unavailable)
    with TestClient(_open_in_place(tmp_path, folder)) as client:
        project, url = _project_id(client), _project_url(client)
        revision = _answered(client.get(url))["revision"]
        arrived = Event()
        with client.app.state.project_folders.step_events.subscribed([project], arrived.set) as events:
            runs = _answered(client.get(f"{url}/train-runs", params={"revision": revision}))
            failed: dict[tuple[str, str], str] = {}
            while len(failed) < SMALL:
                assert arrived.wait(HANG_SECONDS)
                arrived.clear()
                for event in events():
                    assert not isinstance(event, StudioPlanStepChecked)
                    if isinstance(event, StudioPlanCheckFailed):
                        failed |= {(step.variant, step.step_id): event.code for step in event.steps}
        assert set(failed.values()) == {"unavailable"} and "step_checks" not in runs
        monkeypatch.setattr(ProjectPlanService, "_check_steps", check)
        with client.app.state.project_folders.step_events.subscribed([project], arrived.set) as events:
            again = _answered(client.get(f"{url}/train-runs", params={"revision": revision}))
            checked = again
            while checked.get("failed"):
                assert arrived.wait(HANG_SECONDS)
                arrived.clear()
                for event in events():
                    if isinstance(event, StudioPlanStepChecked | StudioPlanCheckFailed):
                        checked = with_step_event(checked, sent_event(event))
    assert {(item["variant"], item["step_id"]): item["code"] for item in again["failed"]} == failed
    assert "pending" not in again and "step_checks" not in again
    assert "pending" not in checked
    assert {(item["variant"], item["step_id"]) for item in checked["step_checks"]} == failed.keys()


def test_a_windows_first_plan_requests_join_the_early_read(tmp_path, monkeypatch):
    """Caught: the page's first requests repeat the compile or open again receipts that the early read is opening."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)
    store = folder / "results"
    attempts = decode_success_index(ImmutableArtifactBlobProvider(store).read_ref(INDEX_REF)).attempts
    receipts = {ref.sha256 for ref in attempts.values()}

    compiled, early, asked = Counter(), Event(), Event()
    open_compiler, account, read_attempts = (
        project_folder.open_compiler, ResultView.account, JobService.read_plan_attempts,
    )

    def counted(*args, **kwargs):
        compiled["plan"] += 1
        return open_compiler(*args, **kwargs)

    def overlapped(*args, **kwargs):
        if current_thread().name == "plan-read-ahead" and not early.is_set():
            early.set()
            assert asked.wait(HANG_SECONDS)
        return account(*args, **kwargs)

    def entered(*args, **kwargs):
        if current_thread().name != "plan-read-ahead":
            asked.set()
        return read_attempts(*args, **kwargs)

    monkeypatch.setattr(project_folder, "open_compiler", counted)
    monkeypatch.setattr(ResultView, "account", overlapped)
    monkeypatch.setattr(JobService, "read_plan_attempts", entered)
    with _opened(store, monkeypatch) as opened, TestClient(_open_in_place(tmp_path, folder)) as client:
        url = _project_url(client)
        assert early.wait(HANG_SECONDS)
        revision = _answered(client.get(url))["revision"]
        _answered(client.get(f"{url}/plan-structure", params={"revision": revision}))
        plan = requested_train_runs(client, _project_id(client), revision)
    assert compiled["plan"] == 1
    assert {digest: opened[digest] for digest in receipts} == dict.fromkeys(receipts, 1)
    assert {row["result"]["validity"]["state"] for row in plan["window_map"]["evaluations"]} == {"current"}


@pytest.mark.real_process("A request that creates a project's plan memo waits 0.5 s for a second one to create another.")
def test_a_windows_two_plan_requests_share_one_compile_without_an_early_read(tmp_path, monkeypatch):
    """Caught: a project opened after the backend started is compiled twice at once, and its map takes twice as long."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)
    compiled = Counter()
    open_compiler, memo = project_folder.open_compiler, project_folder.SavedPlanMemo
    together = Barrier(2)

    def counted(*args, **kwargs):
        compiled["plan"] += 1
        return open_compiler(*args, **kwargs)

    def created(*args):
        # Two requests that each create a memo meet here. One alone has to give up waiting for the other.
        with suppress(BrokenBarrierError):
            together.wait(0.5)  # real clock: the one request that creates a memo waits this long for another
        return memo(*args)

    monkeypatch.setattr(project_folder, "open_compiler", counted)
    monkeypatch.setattr(project_folder, "SavedPlanMemo", created)
    monkeypatch.setattr(ProjectPlanService, "read_ahead", lambda *_: None)
    with TestClient(_open_in_place(tmp_path, folder)) as client:
        url = _project_url(client)
        revision = _answered(client.get(url))["revision"]
        compiled.clear()
        client.app.state.project_folders._plan_memos.cache_clear()
        together.reset()
        with ThreadPoolExecutor() as workers:
            for reply in [
                workers.submit(client.get, f"{url}/{name}", params={"revision": revision})
                for name in ("plan-structure", "train-runs")
            ]:
                _answered(reply.result(HANG_SECONDS))
    assert compiled["plan"] == 1


def _files(*roots: Path) -> dict[Path, tuple[int, int, int]]:
    return {
        path: (state.st_ino, state.st_size, state.st_mtime_ns)
        for root in roots for path in (root, *root.rglob("*")) if (state := path.lstat())
    }


def test_the_early_read_reads_the_results_and_writes_nothing(tmp_path, monkeypatch, gate):
    """Caught: opening a project in a new backend writes to its Store or the Studio home, or starts a check or a Host."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)
    _hold(monkeypatch, gate, ProjectPlanService, "read_ahead")
    read = Counter()
    account = ResultView.account
    monkeypatch.setattr(ResultView, "account", lambda *args: read.update(("account",)) or account(*args))
    submitted = []
    monkeypatch.setattr(JobService, "choose_automatic_runs", lambda *args, **kwargs: submitted.append(args))
    threads = []
    start = Thread.start

    def started(thread):
        if thread.name == "plan-read-ahead":
            threads.append(thread)
        start(thread)

    monkeypatch.setattr(Thread, "start", started)
    with TestClient(_open_in_place(tmp_path, folder)):
        assert gate.reached.wait(HANG_SECONDS)
        roots = folder / "results", tmp_path / "home"
        before = _files(*roots)
        gate.opened.set()
        (thread,) = threads
        thread.join(HANG_SECONDS)
        assert not thread.is_alive() and read["account"]
        assert _files(*roots) == before
        assert not submitted and not (tmp_path / "host").exists()


def test_the_structure_is_answered_while_the_results_are_read_and_cannot_state_one(tmp_path, monkeypatch, gate):
    """Caught: the map waits for the saved results, or what it draws before they are read can say a result is current."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)
    _hold(monkeypatch, gate, JobService, "read_plan_attempts")
    workers = ThreadPoolExecutor()
    with TestClient(_open_in_place(tmp_path, folder)) as client:
        url = _project_url(client)
        revision = _answered(client.get(url))["revision"]
        full = workers.submit(requested_train_runs, client, _project_id(client), revision)
        assert gate.reached.wait(HANG_SECONDS)
        client.app.state.project_folders.read_plan(_project_id(client), revision=revision)
        structure = _answered(workers.submit(
            client.get, f"{url}/plan-structure", params={"revision": revision},
        ).result(HANG_SECONDS / 2))
        assert not full.done()
        planned = structure["window_map"]
        assert len(planned["steps"]) == SMALL and planned["edges"] and planned["requests"]
        assert planned["analysis_elements"] and not planned["problems"]
        gate.opened.set()
        plan = full.result(HANG_SECONDS)["window_map"]
        assert sorted(map(json.dumps, planned["requests"])) == sorted(map(json.dumps, plan["requests"]))

    schema = StudioPlanStructure.model_json_schema()
    definitions = schema["$defs"]
    stated = {name for definition in definitions.values() for name in definition.get("properties", ())}
    assert not stated & {
        "status", "status_counts", "reason", "on_run", "can_run", "result", "previous", "light", "attempts",
        "validity", "receipt", "settled", "rule_metrics",
    }
    assert not definitions.keys() & {"JobStatus", "JobReceipt", "ReceiptValidity"}


@pytest.fixture
def no_compile():
    """Wait out a compile still in progress, such as the read-ahead an earlier test's Studio leaves running."""
    wait_until(lambda: not collection._compiles)


@pytest.fixture
def default_collector(no_compile):
    process = gc.get_threshold()
    gc.set_threshold(700, *process[1:])
    yield
    gc.set_threshold(*process)


@pytest.mark.usefixtures("default_collector")
def test_the_collector_returns_to_its_usual_setting_after_overlapping_compiles():
    usual = gc.get_threshold()
    early, page = collect_less_often(), collect_less_often()
    early.__enter__()
    page.__enter__()
    early.__exit__(None, None, None)
    assert gc.get_threshold()[0] > usual[0]
    failed = OSError("The Store cannot be read.")
    with suppress(OSError):
        page.__exit__(OSError, failed, None)
    assert gc.get_threshold() == usual


@pytest.mark.usefixtures("no_compile")
def test_a_compile_never_makes_the_collector_run_more_often():
    rare = gc.get_threshold()
    gc.set_threshold(1_000_000, *rare[1:])
    try:
        with collect_less_often():
            assert gc.get_threshold()[0] == 1_000_000
    finally:
        gc.set_threshold(*rare)


def test_a_window_receives_a_compiles_plan_events_while_the_host_is_refused(tmp_path, monkeypatch):
    """Caught: plan events wait on the Host's job log, so a window whose Host is down shows its steps pending though
    they compiled; or a connection that asks only for plan events starts the Host."""
    folder = tmp_path / "saved"
    saved_project(SMALL, folder)

    def unavailable(*_args, **_kwargs):
        raise HostError("unavailable", "The Host is not running.")

    monkeypatch.setattr(ProjectPlanService, "_check_steps", unavailable)
    # The steps compile after the connection subscribes: a read ahead could compile them all before it, and their
    # events would then reach no one; a window reads those steps from its structure reply.
    monkeypatch.setattr(ProjectPlanService, "read_ahead", lambda *_: None)
    with TestClient(_open_in_place(tmp_path, folder)) as client:
        project, url = _project_id(client), _project_url(client)
        replies = []

        async def until(frames):
            kinds = [frame.event for frame in frames]
            if not replies and "folders_ready" in kinds:
                revision = _answered(await asyncio.to_thread(client.get, url))["revision"]
                replies.append(_answered(await asyncio.to_thread(
                    client.get, f"{url}/train-runs", params={"revision": revision},
                )))
            failed = {
                (step["variant"], step["step_id"])
                for frame in frames if frame.event == "plan_check_failed" for step in frame.data["steps"]
            }
            return len(failed) == SMALL

        frames = asyncio.run(frames_until(client.app, urlencode({"folder": project}), until))
    compiled = {
        (frame.data["step"]["variant"], frame.data["step"]["step_id"]) for frame in frames if frame.event == "plan_step"
    }
    assert len(compiled) == SMALL
    assert {frame.data["code"] for frame in frames if frame.event == "plan_check_failed"} == {"unavailable"}
    assert not [thread for thread in threading.enumerate() if thread.name == "studio-job-activity"]
