"""What the Host's scheduler costs per tick and per ending job, while the Host's history and its other queued jobs vary
separately, and that the jobs it starts and blocks stay right wherever a job ends, publishes or gains an edge."""

from contextlib import closing
import sys

import pytest

from feedbax.host.protocol import Edge, Job, Launch
from feedbax.host.records import AdmissionItem
from feedbax.host.store import Store

LAUNCH = Launch((sys.executable, "-c", ""))


def _admit(store: Store, job_id: str, *edges: Edge) -> None:
    store.admit(f"admit-{job_id}", [AdmissionItem(job_id, Job(job_id, "p", f"request-{job_id}", LAUNCH, edges=edges)).to_payload()], {})


def _states(store: Store, *job_ids: str) -> list[str]:
    return [store.get(job_id)["state"] for job_id in job_ids]


def _host(path, *, terminal: int, waiting: int) -> Store:
    """A Host with `terminal` ended producer and consumer pairs, some of whose edges were never satisfied, `waiting`
    queued jobs waiting on one running producer, three queued jobs free to start in two compute slots, and a queued
    job `ending` with one queued dependent."""
    store = Store(path)
    jobs, edges = [], []
    for n in range(terminal):
        failed = n % 2 == 0
        jobs += [
            (f"made-{n}", "failed" if failed else "succeeded"),
            (f"used-{n}", "blocked" if failed else "succeeded"),
        ]
        edges.append((f"used-{n}", f"made-{n}", not failed))
    jobs.append(("producer", "running"))
    for n in range(waiting):
        jobs.append((f"waiting-{n}", "queued"))
        edges.append((f"waiting-{n}", "producer", False))
    jobs += [("free-0", "queued"), ("free-1", "queued"), ("free-2", "queued"), ("ending", "queued"), ("dependent", "queued")]
    edges.append(("dependent", "ending", False))
    with store.db:
        store.db.executemany(
            "INSERT INTO jobs(id, project, request, launch, slot, data, state) VALUES (?,?,?,?,'compute','{}',?)",
            [(job_id, "p", f"request-{job_id}", '{"warm_entrypoint": null, "payload": {}}', state) for job_id, state in jobs],
        )
        store.db.executemany("INSERT INTO edges(job, parent, publication, satisfied) VALUES (?,?,'',?)", edges)
    store.policy(compute=3)
    return store


def _cost(store: Store, operation) -> int:
    steps = 0

    def count() -> int:
        nonlocal steps
        steps += 1
        return 0

    store.db.set_progress_handler(count, 1)
    try:
        with store.db:
            operation()
    finally:
        store.db.set_progress_handler(None, 0)
    return steps


@pytest.mark.parametrize("grown", ["terminal", "waiting"])
def test_a_tick_and_an_ending_cost_the_same_however_much_else_the_host_holds(tmp_path, grown):
    small = _host(tmp_path / "small.sqlite3", terminal=50, waiting=50)
    large = _host(tmp_path / "large.sqlite3", **{"terminal": 50, "waiting": 50} | {grown: 2000})
    with closing(small.db), closing(large.db):
        for store in (small, large):
            assert [row["id"] for row in store.ready()] == ["free-0", "free-1"]
        assert _cost(large, large.ready) <= 1.5 * _cost(small, small.ready)
        ending = [
            _cost(store, lambda store=store: store.finished(store.get("ending"), {"outcome": "failed"}))
            for store in (small, large)
        ]
        assert ending[1] <= 1.5 * ending[0]
        assert _states(large, "dependent", "waiting-0") == ["blocked", "queued"]


def test_jobs_start_and_block_as_their_edges_change(tmp_path):
    store = Store(tmp_path / "host.sqlite3")
    store.policy(compute=10)

    def ready() -> set[str]:
        return {row["id"] for row in store.ready()}

    with closing(store.db):
        _admit(store, "parent")
        _admit(store, "on-key", Edge("parent", "key"))
        _admit(store, "on-end", Edge("parent"))
        _admit(store, "on-on-end", Edge("on-end"))
        _admit(store, "on-both", Edge("parent"), Edge("on-key"))
        assert ready() == {"parent"}

        with store.db:
            store.ingest(store.get("parent"), "publication", {"key": "key"})
        assert ready() == {"parent", "on-key"}

        with store.db:
            store.finished(store.get("parent"), {"outcome": "failed"})
        assert _states(store, "on-end", "on-on-end", "on-both") == ["blocked", "blocked", "blocked"]
        assert ready() == {"on-key"}

        _admit(store, "after-failure", Edge("parent"))
        _admit(store, "after-success", Edge("on-key"))
        assert _states(store, "after-failure", "after-success") == ["blocked", "queued"]
        assert ready() == {"on-key"}

        store.mark_satisfied("after-success", {"job_id": "on-key", "publication": None})
        assert ready() == {"on-key", "after-success"}

        with store.db:
            store.finished(store.get("on-key"), {"outcome": "succeeded"})
        assert ready() == {"after-success"}
