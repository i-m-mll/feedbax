"""What the Host's scheduler costs per tick and per ending job, while the Host's history and its other queued jobs vary
separately, and that the jobs it starts and blocks stay right wherever a job ends, publishes or gains an edge."""

from contextlib import closing
import json
import sys

import pytest

from feedbax.host import conversions
from feedbax.host.bindings import forget_superseded
from feedbax.host.protocol import Edge, Job, Launch
from feedbax.host.records import AdmissionItem
from feedbax.host.store import Store
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.conversion_record import write_conversion
from tests.support.host import vm_steps
from tests.support.open_requests import launch as naming

pytestmark = pytest.mark.count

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
    def transaction():
        with store.db:
            operation()

    return vm_steps(store.db, transaction)[0]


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


def _waiting_on_completion(path, *, terminal: int, waiting: int) -> Store:
    """`_host`, with each waiting job an Evaluate that would reuse a result once its edge on its producer's
    completion binds."""
    store = _host(path, terminal=terminal, waiting=waiting)
    with store.db:
        store.db.execute("UPDATE jobs SET request='evaluate:'||id WHERE id LIKE 'waiting-%'")
        store.db.execute("UPDATE edges SET authenticated_completion=1 WHERE parent='producer'")
        store.db.execute(
            """INSERT INTO deferred_reuses(job, attempt, receipt, policy, threshold_seconds, roots)
               SELECT id, 'producer', '{}', 'automatic', 0, '{}' FROM jobs WHERE id LIKE 'waiting-%'"""
        )
    return store


@pytest.mark.parametrize("grown", ["terminal", "waiting"])
def test_an_idle_tick_reads_no_waiting_edge_and_an_event_reads_only_its_producers(tmp_path, monkeypatch, grown):
    """A tick reads a waiting edge again only after an event of a job of its producer's request: one where nothing
    happened costs the same however many edges wait and jobs have ended, and one after an unrelated event reads none."""
    read: list[tuple[str, str]] = []
    monkeypatch.setattr(Store, "_resolve_checkpoint_edge", lambda self, job, parent, payload: read.append((job["id"], parent)))
    small = _waiting_on_completion(tmp_path / "small.sqlite3", terminal=50, waiting=50)
    large = _waiting_on_completion(tmp_path / "large.sqlite3", **{"terminal": 50, "waiting": 50} | {grown: 2000})

    def tick(store: Store) -> None:
        store.resolve_completions()
        store.deferred.settle()

    with closing(small.db), closing(large.db):
        for store in (small, large):
            tick(store)
        assert len(read) == 50 + (2000 if grown == "waiting" else 50)
        read.clear()
        idle = [_cost(store, lambda store=store: tick(store)) for store in (small, large)]
        assert idle[1] <= 1.5 * idle[0] and read == []

        for store in (small, large):
            with store.db:
                store.ingest(store.get("free-0"), "publication", {"key": "unrelated"})
        unrelated = [_cost(store, lambda store=store: tick(store)) for store in (small, large)]
        assert unrelated[1] <= 1.5 * unrelated[0] and read == []

        with large.db:
            large.db.execute("UPDATE jobs SET state='interrupted' WHERE id='producer'")
            large.db.execute(
                "INSERT INTO jobs(id, project, request, launch, slot, data, state) VALUES "
                "('resumed','p','request-producer','{\"warm_entrypoint\": null, \"payload\": {}}','compute','{}','running')"
            )
            large.ingest(large.get("resumed"), "publication", {"key": "checkpoint"})
        tick(large)
        assert sorted(read) == sorted((f"waiting-{n}", "producer") for n in range(2000 if grown == "waiting" else 50))


def _reading_host(path, *, finished: int, launch_bytes: int, failed: int = 0) -> Store:
    """A Host holding one output of `made`, read by one queued job and by `finished` jobs that succeeded and `failed`
    attempts of one reader that failed with no checkpoint, every launch padded to `launch_bytes`, with two queued jobs
    that read nothing held, in two compute slots. The jobs that may run or be resumed read through `job_reads`, as
    admission writes it; a job that succeeded or cannot be resumed has no rows there."""
    store = Store(path)
    launch = json.dumps({"warm_entrypoint": None, "payload": {"padding": "x" * launch_bytes}})
    jobs = [("made", "request-made", "succeeded")]
    jobs += [(f"read-{n}", f"request-read-{n}", "succeeded") for n in range(finished)]
    jobs += [("free", "request-free", "queued"), ("reader", "request-reader", "queued"), ("other", "request-other", "queued")]
    with store.db:
        store.db.executemany(
            "INSERT INTO jobs(id, project, store_id, request, launch, slot, data, state) VALUES (?,'p','store',?,?,'compute','{}',?)",
            [(job_id, request, launch, state) for job_id, request, state in jobs],
        )
        store.db.execute(
            "INSERT INTO held_outputs VALUES ('store', 'request-made', 'out', 'out', 'made', ?, 1)", ("ab" * 32,),
        )
        store.db.executemany(
            "INSERT INTO job_reads(job, request) VALUES (?, ?)",
            [("reader", "request-made"), ("other", "request-free")],
        )
    for n in range(failed):
        with store.db:
            store.db.execute(
                "INSERT INTO jobs(id, project, store_id, request, launch, slot, data, state) VALUES (?,'p','store',?,?,'compute','{}','queued')",
                (f"attempt-{n}", "request-attempted", launch),
            )
            store.db.execute("INSERT INTO job_reads(job, request) VALUES (?, 'request-made')", (f"attempt-{n}",))
            forget_superseded(store.db, "store", "request-attempted")
            store.finished(store.get(f"attempt-{n}"), {"outcome": "failed", "error": {"code": "worker_exit", "message": ""}})
    store.policy(compute=2)
    return store


@pytest.mark.parametrize("grown", ["finished", "launch_bytes", "failed"])
def test_the_order_of_ready_jobs_and_a_release_cost_the_same_however_many_jobs_ended_or_large_their_launches(
    tmp_path, grown,
):
    """Caught: a reader found by decoding launches, or by walking every job that ever read a held output, including
    each failed attempt of a reader."""
    small = _reading_host(tmp_path / "small.sqlite3", finished=20, launch_bytes=100)
    large = _reading_host(tmp_path / "large.sqlite3", **{"finished": 20, "launch_bytes": 100} | {grown: 500 if grown == "failed" else 2000})
    with closing(small.db), closing(large.db):
        for store in (small, large):
            assert [row["id"] for row in store.ready()] == ["reader", "free"]
            assert store.held.release() == []
        assert _cost(large, large.ready) <= 1.5 * _cost(small, small.ready)
        assert _cost(large, large.held.release) <= 1.5 * _cost(small, small.held.release)


def _queue(store: Store, root: str, store_id: str | None, *jobs: str, launch_bytes: int = 10_000) -> None:
    """Queue ``jobs``, whose launches name the Store at ``root``, as admission does."""
    with store.db:
        for job in jobs:
            store.insert_queued({
                "id": job, "project": "p", "store_id": store_id, "request": f"evaluate:{job}", "slot": "compute",
                "launch": json.loads(naming(root, launch_bytes)), "data": {},
            })


def _settling_cost(directory, *, queued: int, launch_bytes: int, stores: int = 1) -> int:
    """The SQLite steps, and the bytes of launches decoded, of the settling one tick does, once the Host has read
    ``queued`` jobs of each of ``stores`` converted Stores, one of which has started since."""
    store = Store(directory / "host.sqlite")
    decoded = 0

    def extract(document, path):
        nonlocal decoded
        decoded += len(document or "")
        return (json.loads(document)["payload"] or {}).get(path.rsplit(".", 1)[1]) if document else None

    with closing(store.db):
        for index in range(stores):
            root = directory / f"results-{index}"
            root.mkdir()
            provider = ImmutableArtifactBlobProvider(root)
            write_conversion(provider)
            _queue(store, str(root), provider.store_id, *(f"{index}-{n}" for n in range(queued)), launch_bytes=launch_bytes)
        named = conversions.QueuedStores(store.db)

        def settle() -> None:
            for root in named.roots():
                conversions.settle_reached(store.db, root)

        settle()
        with store.db:
            store.db.execute("UPDATE jobs SET state='running' WHERE id='0-0'")
            store.ingest(store.get("0-0"), "progress", {"completed": 1})
        store.db.create_function("json_extract", 2, extract, deterministic=True)
        steps, _ = vm_steps(store.db, settle)
        return steps + decoded


def test_the_settling_of_a_tick_costs_the_same_however_many_jobs_are_queued_or_large_their_launches(tmp_path):
    """Caught: each scheduler pass, five a second on the writer thread, decodes the launch of every queued job to find
    which Stores they name."""
    def cost(name: str, **sizes: int) -> int:
        (tmp_path / name).mkdir()
        return _settling_cost(tmp_path / name, **{"queued": 10, "launch_bytes": 10_000} | sizes)

    small = cost("small")
    assert cost("stores", stores=3) > 1.5 * small
    assert cost("queued", queued=1000) <= 1.5 * small
    assert cost("launches", launch_bytes=100_000) <= 1.5 * small


def test_a_store_converted_while_jobs_are_queued_is_settled_before_the_next_pass(tmp_path):
    """Caught: a Store is forgotten while a queued job names it (when the job that stood for it starts, when a copy of
    it with the same key ends first, or when a lost worker returns a job to the queue), so the scheduler reads a
    request from before the Store's conversion."""
    root, copy = str(tmp_path / "results"), str(tmp_path / "copy")
    provider = ImmutableArtifactBlobProvider(root)
    key = provider.store_id
    store = Store(tmp_path / "host.sqlite")
    with closing(store.db):
        named = conversions.QueuedStores(store.db)
        assert named.roots() == []
        _queue(store, root, key, "first", "second")
        assert named.roots() == [root]
        _queue(store, copy, key, "copied")
        assert sorted(named.roots()) == sorted([root, copy])
        with store.db:
            store.finished(store.get("copied"), {"outcome": "failed"})
            store.db.execute("UPDATE jobs SET state='running' WHERE id='second'")
        assert named.roots() == [root]
        with store.db:
            store.db.execute("UPDATE jobs SET state='assigned' WHERE id='first'")
        named.roots()
        with store.db:
            store.db.execute("UPDATE jobs SET state='queued' WHERE id='first'")
        with store.db:
            store.db.execute("UPDATE jobs SET submitted_at_ms=1")
        write_conversion(provider)
        for path in named.roots():
            conversions.settle_reached(store.db, path)
        assert _states(store, "first", "second") == ["failed", "running"]
        assert named.roots() == [] and store.ready() == []
