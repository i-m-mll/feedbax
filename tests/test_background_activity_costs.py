"""What following the Host for the menu-bar item costs the Host, and that no Service request waits on it.

Studio's menu-bar item reads the Service's background Activity twice a second for as long as Studio runs. The Service
answers from memory; its one follower's Host work is the rows of the jobs an event admits or ends, never the other live
jobs, the Host's finished jobs or earlier history, and does not count as use of the Host.
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from fastapi import FastAPI
import httpx
import pytest

from feedbax.contracts.refusal import HostClientClosed, HostDisconnected, Refused
from feedbax.contracts.jobs import JobStatus
from feedbax.desktop import activity as background
from feedbax.contracts.service import ServiceRuntimeInfo
from feedbax.desktop.activity import BackgroundActivity, Presence, mount_activity
from feedbax.desktop.service_operations import mount_service
from feedbax.desktop.serve import working
from feedbax.desktop.transport import ControlRouter
from feedbax.feeds import Cursor
from feedbax.host import HostClient
from feedbax.host.store import Store
from feedbax.process_state import ProjectUses
from tests.support.hang import HANG_SECONDS
from tests.support.host import vm_steps, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.host_rows import job_rows

pytestmark = pytest.mark.count

GROWTH = 400
"""Rows added along one dimension at a time: a cost that follows them grows by at least this many steps."""


class _CountedHost:
    """The reads the follower makes, answered by a Store reader as the Host's reader threads answer them, counting the
    calls and the SQLite virtual-machine steps they take. `events` waits for `changed`, as the Host's wait for an
    event does. With no `database` there is no Host."""

    def __init__(self, database: Path | None):
        self.database = database
        self.calls = 0
        self.steps = 0
        self._closed = False
        self._changed = threading.Semaphore(0)

    def _read(self, read):
        if self.database is None:
            raise Refused(HostDisconnected()) from FileNotFoundError()
        reader = Store.reader(self.database)
        try:
            with reader.reading():
                steps, value = vm_steps(reader.db, lambda: read(reader))
        finally:
            reader.db.close()
        self.calls += 1
        self.steps += steps
        return value

    def changed(self, database: Path | None) -> None:
        self.database = database
        self._changed.release()

    def close(self) -> None:
        self._closed = True
        self._changed.release()

    def jobs_snapshot(self, *, start_host: bool, background: bool, job_ids=(), **filters) -> dict:
        assert not start_host and background
        arguments = dict(project=None, request=None, job_id=None, include_launch=False) | filters
        return self._read(lambda store: store.jobs_snapshot(job_ids=list(job_ids), **arguments))

    def events(self, after: dict, *, wait: float, start_host: bool, background: bool) -> dict:
        assert not start_host and background
        assert self._changed.acquire(timeout=HANG_SECONDS)
        if self._closed:
            raise Refused(HostClientClosed())
        return self._read(lambda store: store.events(after=after, projects=[], limit=256))

    def live_projects(self) -> list[str]:
        return self._read(lambda store: store.live_projects())


@contextmanager
def _following(host) -> Iterator[BackgroundActivity]:
    activity = BackgroundActivity(host)
    try:
        yield activity
    finally:
        activity.close()


def _add(database: Path, state: str, *, count: int, studio: bool = True, events: int = 1) -> list[str]:
    """Add `count` jobs in `state`, each with `events` events, a terminal one last when the state is terminal."""
    store = Store(database)
    start = store.db.execute("SELECT count(*) FROM jobs").fetchone()[0]
    ids = [f"job-{start + index}" for index in range(count)]
    data = {"label": "Train", "manifest_root": "/nowhere"} | ({"run_key": "row"} if studio else {})
    terminal = state in {"succeeded", "failed", "stopped"}
    with store.db:
        for job in ids:
            job_rows(store.db).execute("INSERT INTO job_rows(id, project, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?)",
                (job, "probe", f"train:{job}", "{}", "compute", json.dumps(data), state),
            )
            for index in range(events):
                kind = "terminal" if terminal and index == events - 1 else "progress"
                store.db.execute(
                    "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,?,?,?)",
                    (job, "probe", kind, "{}", 0.0),
                )
    store.db.close()
    return ids


def _cursor(database: Path) -> Cursor:
    store = Store(database)
    try:
        return Cursor(store.instance, store.head())
    finally:
        store.db.close()


def _end(database: Path, job: str, state: str) -> None:
    store = Store(database)
    with store.db:
        store.db.execute("UPDATE jobs SET state=? WHERE id=?", (state, job))
        store.db.execute(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,?,?,?)", (job, "probe", "terminal", "{}", 0.0),
        )
    store.db.close()


def _cost_of_ended_jobs(root: Path, *, live: int, finished: int = 5, history: int = 5, ended: int = 1) -> tuple[int, int]:
    """The steps of listing a Host with `live` running jobs and `finished` succeeded ones, holding `history` more
    events, and then of following the failure of `ended` of its running jobs."""
    root.mkdir()
    database = root / "host.sqlite"
    running = _add(database, "running", count=live)
    _add(database, "succeeded", count=finished)
    _add(database, "succeeded", count=1, events=history + 1)
    host = _CountedHost(database)
    with _following(host) as activity:
        activity.read(None)
        wait_until(lambda: activity.read(None)[1] == live)
        start, count, _ = activity.read(None)
        listing, host.steps, host.calls = host.steps, 0, 0
        for _ in range(50):
            assert activity.read(start) == (start, live, None)
        assert host.calls == 0
        for job in running[:ended]:
            _end(database, job, "failed")
        host.changed(database)
        wait_until(lambda: activity.read(None)[1] == live - ended)
        return listing, host.steps


def test_following_an_ended_job_reads_that_job_and_a_menu_bar_read_reads_nothing(tmp_path):
    """Caught: each of the menu-bar item's reads, twice a second, snapshots every live job (1.6 MB at 1,000 open on
    the owner's Host), or following one event does."""
    listing, base = _cost_of_ended_jobs(tmp_path / "base", live=10)
    grown = {
        "live": _cost_of_ended_jobs(tmp_path / "live", live=1000),
        "finished": _cost_of_ended_jobs(tmp_path / "finished", live=10, finished=5 + GROWTH),
        "history": _cost_of_ended_jobs(tmp_path / "history", live=10, history=5 + GROWTH),
    }
    for dimension, (_, steps) in grown.items():
        # An index one level deeper may add a step; a step per added row is a scan.
        assert steps - base < GROWTH // 10, (dimension, base, steps)
    assert grown["live"][0] - listing >= GROWTH, "the count cannot see a read of every live job"
    _, two = _cost_of_ended_jobs(tmp_path / "two", live=10, ended=2)
    assert two > base


def test_the_count_and_notices_follow_the_host_through_its_absence_and_replacement(tmp_path, monkeypatch):
    """Caught: a run counted after it ended, a finished run noticed twice or never, as when another submission
    redefines its address, and a count kept from a Host that
    has gone or whose database was replaced."""
    monkeypatch.setattr(background, "_PROBE_SECONDS", 0.01)
    database = tmp_path / "host.sqlite"
    (earlier,) = _add(database, "running", count=1)
    before = _cursor(database)
    _end(database, earlier, "failed")
    running = _add(database, "running", count=3)
    _add(database, "running", count=1, studio=False)
    host = _CountedHost(None)
    with _following(host) as activity:
        assert activity.read(before) == (before, 0, None)
        host.database = database
        wait_until(lambda: activity.read(before)[1] == 3)

        host.changed(database)
        wait_until(lambda: activity.read(before)[2])
        seen, _, notice = activity.read(before)
        assert notice is not None and (notice.job, notice.status) == (earlier, JobStatus.FAILED)
        # The two jobs end together, beside an admission and a foreign job's end: each Studio run is noticed, in order.
        _end(database, running[0], "failed")
        _end(database, running[1], "failed")
        _end(database, running[2], "stopped")
        _add(database, "stopped", count=1, studio=False)
        (admitted,) = _add(database, "queued", count=1)
        admission = Store(database)
        with admission.db:
            admission.db.execute("UPDATE events SET kind='queued' WHERE job=?", (admitted,))
        admission.db.close()
        host.changed(database)
        wait_until(lambda: activity.live() == [admitted])
        noticed = []
        while (found := activity.read(seen))[2] is not None:
            seen = found[0]
            noticed.append(found[2].job)
        assert noticed == running[:2]
        assert activity.read(None) == (_cursor(database), 1, None)

        redefined = Store(database)
        with redefined.db:
            for job in (running[0], admitted):
                redefined.append(redefined.get(job), "redefined", {})
        redefined.db.close()
        host.changed(database)
        wait_until(lambda: activity.read(seen)[0] == _cursor(database))
        assert activity.read(seen) == (_cursor(database), 1, None) and activity.live() == [admitted]

        host.changed(None)
        wait_until(lambda: activity.read(seen)[1] == 0)
        _end(database, admitted, "failed")
        (later,) = _add(database, "running", count=1)
        host.database = database
        wait_until(lambda: activity.live() == [later])
        host.changed(database)
        wait_until(lambda: activity.read(seen)[2])
        notice = activity.read(seen)[2]
        assert notice is not None and notice.job == admitted

        other = tmp_path / "other.sqlite"
        replaced = _add(other, "running", count=2)
        host.changed(other)
        wait_until(lambda: activity.live() == sorted(replaced))
        assert activity.read(seen) == (_cursor(other), 2, None)


def test_no_service_request_waits_for_a_host_that_holds_its_reads(tmp_path, monkeypatch):
    """Caught: each menu-bar read holding one of asyncio's threads for as long as the Host does not answer (30 to
    100 s on 13 Dec), until Stop All, Quit Service and the menu bar's own reads wait for a thread."""
    entered, release = threading.Event(), threading.Event()
    snapshot = Store.jobs_snapshot

    def held(self, **arguments):
        entered.set()
        assert release.wait(HANG_SECONDS)
        return snapshot(self, **arguments)

    class _Backends:
        def represented(self, generation, body):
            return {"declaration": None}

    async def requests(client: HostClient, activity: BackgroundActivity) -> None:
        app = FastAPI()
        router = ControlRouter(app)
        router.register_ticket_route(lambda: False, backends=_Backends(), locations=None)  # type: ignore[arg-type]
        mount_service(
            app, stopping=lambda: False, backends=_Backends(), release=None,  # type: ignore[arg-type]
            runtime=ServiceRuntimeInfo(python="python", python_version="3", source_commit=None),
        )
        mount_activity(app, Presence("fixture", client, activity))

        async def unix_socket(scope, receive, send):
            await router({**scope, "server": None}, receive, send)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=unix_socket), base_url="http://localhost",
        ) as service:
            operation = "/_desktop/op/"
            # More than the threads of asyncio's executor, which has at most 32.
            reads = await asyncio.gather(*(
                service.post(operation + "readActivity", json={"release": "fixture", "after": None}) for _ in range(40)
            ))
            await asyncio.to_thread(entered.wait, HANG_SECONDS)
            window = await service.post(operation + "reportWindow", json={
                "release": "fixture", "pid": 1, "project": None, "ready": True,
            })
            represented = await service.post(operation + "representedProject", json={
                "project_id": "probe", "folder_inode": 1, "generation": "g",
            })
            assert {reply.status_code for reply in (*reads, window, represented)} == {200}
            assert not release.is_set()

    with inline_host_at(tmp_path / "host") as client:
        monkeypatch.setattr(Store, "jobs_snapshot", held)
        try:
            with _following(HostClient(client.root, interpreter=None)) as activity:
                asyncio.run(asyncio.wait_for(requests(client, activity), HANG_SECONDS))
        finally:
            release.set()


def test_a_backend_is_needed_by_a_live_job_of_its_project_at_any_number_of_live_jobs(tmp_path):
    """Caught: a backend ended under its project's live job, or kept by another project's; and a reply that carries
    every live job's row."""
    def needed(host: _CountedHost, project: str) -> bool:
        return working(host, None, (SimpleNamespace(project_id=project),), ProjectUses())  # type: ignore[arg-type]

    replies = []
    for live in (10, 1000):
        database = tmp_path / f"{live}.sqlite"
        _add(database, "running", count=live)
        host = _CountedHost(database)
        assert needed(host, "probe")
        assert not needed(host, "other")
        replies.append(host.live_projects())
    assert replies == [["probe"], ["probe"]]
    ended = tmp_path / "ended.sqlite"
    _add(ended, "succeeded", count=3)
    assert not needed(_CountedHost(ended), "probe")
    assert not needed(_CountedHost(None), "probe")


@pytest.mark.real_process("An idle Host must really run out its idle limit on the clock while the Service follows its events.")
def test_an_idle_host_exits_while_the_service_follows_it(tmp_path, monkeypatch):
    """Caught: the follower's connection counted as use of the Host, so neither the Host nor its warm workers ever
    exited while Studio ran."""
    from feedbax.host.daemon import Host
    from feedbax.host.io import OWNER_ENV

    monkeypatch.delenv(OWNER_ENV, raising=False)
    client = HostClient(tmp_path / "host", interpreter=None)
    asked = []
    events = Store.events
    monkeypatch.setattr(Store, "events", lambda self, *args, **named: (asked.append(1), events(self, *args, **named))[1])

    async def scenario(activity: BackgroundActivity) -> None:
        serving = asyncio.create_task(Host(client.root, idle_exit_seconds=0.5).run())
        try:
            activity.read(None)
            await asyncio.wait_for(serving, HANG_SECONDS)
        finally:
            serving.cancel()

    with _following(client) as activity:
        asyncio.run(scenario(activity))
        assert asked and activity.read(None)[0] is not None
