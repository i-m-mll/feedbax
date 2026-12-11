"""What the menu-bar item's Activity read costs the Host, and whether it keeps an idle Host alive.

Studio's menu-bar item reads `JobService.background_activity` twice a second for as long as Studio runs. Its Host work
follows the live jobs and the events since its cursor, never the Host's finished jobs or earlier history, and its reads
do not count as use of the Host.
"""

import asyncio
import json
from pathlib import Path
import time

import pytest

from tests.support.application_registry import new_application_registry_bundle
from feedbax.contracts.refusal import Refused
from feedbax.feeds import Cursor
from feedbax.host import HostClient
from feedbax.host.store import Store
from feedbax.jobs import JobService, JobStatus
from tests.support.hang import HANG_SECONDS
from tests.support.host import vm_steps

GROWTH = 400
"""Rows added along one dimension at a time: a cost that follows them grows by at least this many steps."""


class _CountedHost:
    """The two Host reads `background_activity` makes, answered by a Store reader as the Host's reader threads answer
    them, counting the SQLite virtual-machine steps they take."""

    def __init__(self, database: Path):
        self.database = database
        self.steps = 0

    def _read(self, read):
        reader = Store.reader(self.database)
        try:
            with reader.reading():
                steps, value = vm_steps(reader.db, lambda: read(reader))
        finally:
            reader.db.close()
        self.steps += steps
        return value

    def jobs_snapshot(self, *, start_host: bool, background: bool = False, job_ids=(), **filters) -> dict:
        assert not start_host
        arguments = dict(project=None, request=None, job_id=None, include_launch=False) | filters
        return self._read(lambda store: store.jobs_snapshot(job_ids=list(job_ids), **arguments))

    def events(self, after: dict, *, start_host: bool, background: bool = False) -> dict:
        assert not start_host
        return self._read(lambda store: store.events(after=after, projects=[], limit=256))


def _add(database: Path, state: str, *, count: int, studio: bool = True, events: int = 1) -> list[str]:
    """Add `count` jobs in `state`, each with `events` events, a terminal one last when the state is terminal."""
    store = Store(database)
    start = store.db.execute("SELECT count(*) FROM jobs").fetchone()[0]
    ids = [f"job-{start + index}" for index in range(count)]
    data = {"label": "Train", "manifest_root": "/nowhere"} | ({"run_key": "row"} if studio else {})
    terminal = state in {"succeeded", "failed", "stopped"}
    with store.db:
        for job in ids:
            store.db.execute(
                "INSERT INTO jobs(id, project, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?)",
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


def _counted(root: Path, *, live: int, finished: int, history: int) -> tuple[int, tuple]:
    """The steps of one read on a Host with `live` running jobs and `finished` succeeded ones, holding `history` more
    events before the cursor, after which a foreign job stopped and a Studio job failed; and what the read returned."""
    root.mkdir()
    database = root / "host.sqlite"
    running = _add(database, "running", count=live)
    _add(database, "succeeded", count=finished)
    _add(database, "succeeded", count=1, events=history + 1)
    after = _cursor(database)
    _add(database, "stopped", count=1, studio=False)
    (failed,) = _add(database, "failed", count=1)
    host = _CountedHost(database)
    jobs = JobService(host, new_application_registry_bundle())  # type: ignore[arg-type]
    cursor, active, terminal = jobs.background_activity(after)
    assert sorted(active) == sorted(running)
    assert terminal == (failed, "probe", "Train", JobStatus.FAILED)
    assert cursor == _cursor(database)
    return host.steps, (cursor.position - after.position, terminal[3])


def test_the_activity_read_follows_live_jobs_and_new_events_not_the_hosts_history(tmp_path):
    """Caught: each of the menu-bar item's reads, twice a second, snapshots every job the Host has ever run (about
    1 ms a job on the owner's Host, 1,280 jobs on 9 Dec)."""
    base, shown = _counted(tmp_path / "base", live=3, finished=5, history=5)
    grown = {
        "finished": _counted(tmp_path / "finished", live=3, finished=5 + GROWTH, history=5),
        "history": _counted(tmp_path / "history", live=3, finished=5, history=5 + GROWTH),
    }
    for dimension, (steps, result) in grown.items():
        assert result == shown, dimension
        # An index one level deeper may add a step; a step per added row is a scan.
        assert steps - base < GROWTH // 10, (dimension, base, steps)
    live, _ = _counted(tmp_path / "live", live=3 + GROWTH, finished=5, history=5)
    assert live - base >= GROWTH, (base, live)


@pytest.mark.real_process("An idle Host must really run out its idle limit on the clock while the Activity read polls it.")
def test_an_idle_host_exits_while_the_activity_read_polls_it(tmp_path, monkeypatch):
    """Caught: each poll's connection counted as use of the Host, so neither the Host nor its warm workers ever
    exited while Studio ran."""
    from feedbax.host.daemon import Host
    from feedbax.host.io import OWNER_ENV

    monkeypatch.delenv(OWNER_ENV, raising=False)
    client = HostClient(tmp_path / "host", interpreter=None)
    jobs = JobService(client, new_application_registry_bundle())
    idle = 0.5

    async def scenario() -> int:
        host = Host(client.root, idle_exit_seconds=idle)
        serving = asyncio.create_task(host.run())
        polls = 0

        def poll() -> None:
            nonlocal polls
            while not serving.done():
                try:
                    jobs.background_activity(None)
                    polls += 1
                except Refused:
                    if not serving.done():
                        time.sleep(0.01)  # real clock: a refused poll must recur within the idle limit
                time.sleep(idle / 10)  # real clock: polls must recur several times within the idle limit

        try:
            await asyncio.wait_for(asyncio.gather(serving, asyncio.to_thread(poll)), HANG_SECONDS)
        finally:
            serving.cancel()
        return polls

    # The Host answered polls for longer than its idle limit before it exited.
    assert asyncio.run(scenario()) > 10
