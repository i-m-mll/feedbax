"""What the Host's scheduler costs per tick and per ending job, while the Host's history and its other queued jobs vary
separately, and that the jobs it starts and blocks stay right wherever a job ends, publishes or gains an edge."""

import builtins
from collections import Counter
from contextlib import closing
import io
import json
import os
import sys
import threading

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
from tests.support.host_rows import job_rows

pytestmark = pytest.mark.count

LAUNCH = Launch((sys.executable, "-c", ""))


def _admit(store: Store, job_id: str, *edges: Edge) -> None:
    store.admit(f"admit-{job_id}", [AdmissionItem(job_id, Job(job_id, "p", {f"request-{job_id}": "kept"}, LAUNCH, edges=edges)).to_payload()], {})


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
        job_rows(store.db).executemany("INSERT INTO job_rows(id, project, request, launch, slot, data, state) VALUES (?,?,?,?,'compute','{}',?)",
            [(job_id, "p", f"request-{job_id}", '{"warm_entrypoint": null, "payload": {}}', state) for job_id, state in jobs],
        )
        store.db.executemany(
            "INSERT INTO edges(job, parent, request, publication, satisfied) SELECT ?1, ?2, request, '', ?3 FROM job_requests WHERE job=?2",
            edges,
        )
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
        store.db.execute("UPDATE job_requests SET request='evaluate:'||job WHERE job LIKE 'waiting-%'")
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
            job_rows(large.db).execute("INSERT INTO job_rows(id, project, request, launch, slot, data, state) VALUES "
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
        job_rows(store.db).executemany("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,'p','store',?,?,'compute','{}',?)",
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
            job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,'p','store',?,?,'compute','{}','queued')",
                (f"attempt-{n}", "request-attempted", launch),
            )
            store.db.execute("INSERT INTO job_reads(job, request) VALUES (?, 'request-made')", (f"attempt-{n}",))
            forget_superseded(store.db, f"attempt-{n}")
            store.finished(store.get(f"attempt-{n}"), {"outcome": "failed", "error": {"code": "worker_exit"}})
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
                "id": job, "project": "p", "store_id": store_id, "requests": {f"evaluate:{job}": "kept"}, "slot": "compute",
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


def _path_of(descriptor: int) -> str:
    if sys.platform == "darwin":
        import fcntl

        return fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0").decode()
    return os.readlink(f"/proc/self/fd/{descriptor}")


def test_a_worker_writes_its_result_in_one_hold_and_the_host_reads_none_of_the_store(
    inline_host, tmp_path, monkeypatch,
):
    """Caught: the Host publishing a result on its writer, which holds the Store's lock and reads the Store while no
    job is admitted, stopped or assigned; and a worker that takes the Store's lock again for each thing it writes."""
    from feedbax.host.delivery import current_delivery
    from feedbax.jobs import JobService
    from feedbax.persistence import artifact_custody
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.application_registry import application_registries, new_application_registry_bundle
    from tests.support.host import run_rows
    from tests.support.project_analyze_plan import _project
    from tests.support.saved_project import save_project

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    results = tmp_path / "results"
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", _project(), store=str(results))
    jobs = JobService(inline_host, new_application_registry_bundle())
    root = str(ImmutableArtifactBlobProvider(results).root)
    ingesting = threading.local()
    holds: Counter[str] = Counter()
    touched: list[str] = []
    exclusive, shared = artifact_custody._exclusive_store_lock, artifact_custody._shared_store_lock

    def held(lock):
        def acquire(store_root, *args, **kwargs):
            if str(store_root) == root:
                if getattr(ingesting, "terminal", False):
                    touched.append(f"{lock.__name__} during ingestion")
                elif lock is exclusive and root not in getattr(artifact_custody._store_lock_state, "held", {}):
                    try:
                        holds[current_delivery().job_id] += 1
                    except KeyError:
                        holds["outside a delivery"] += 1
            return lock(store_root, *args, **kwargs)
        return acquire

    def watched(original, descriptor):
        def opened(*args, **kwargs):
            result = original(*args, **kwargs)
            if getattr(ingesting, "terminal", False) and _path_of(descriptor(result)).startswith(root):
                touched.append(_path_of(descriptor(result)))
            return result
        return opened

    ingest = Store.ingest

    def ingest_terminal(self, row, kind, data):
        ingesting.terminal = kind == "terminal"
        try:
            return ingest(self, row, kind, data)
        finally:
            ingesting.terminal = False

    monkeypatch.setattr(artifact_custody, "_exclusive_store_lock", held(exclusive))
    monkeypatch.setattr(artifact_custody, "_shared_store_lock", held(shared))
    monkeypatch.setattr(os, "open", watched(os.open, lambda result: result))
    monkeypatch.setattr(io, "open", watched(io.open, lambda result: result.fileno()))
    monkeypatch.setattr(builtins, "open", watched(io.open, lambda result: result.fileno()))
    monkeypatch.setattr(Store, "ingest", ingest_terminal)

    def run(step: str) -> list[str]:
        plan = folders.read_plan("p", revision=None)
        row = next(row for row in plan.plan.rows if row.key.step == step)
        return [job["id"] for job in run_rows(jobs, folders, plan, (row.key,), name=step)]

    (train,) = run("train")
    (evaluate,) = run("baseline")
    light = run("analyze")
    assert touched == []
    assert holds[evaluate] == 1 and [holds[job] for job in light] == [1] * len(light), holds
    assert holds[train] > 0


_ADDRESS = "evaluate:address"
_ROOT = "root"


def _long_history(path, *, ended: int = 50, events: int = 50, attempts: int = 50, held: int = 50) -> Store:
    """A Host with a running job ``current`` of the request at the address ``address``, which a queued job waits on to
    complete, a queued job free to start, and a held output a queued job reads under a viewer's hold; and history in
    four sizes: ``ended`` ended and seen jobs of requests of their own, half of them live Evaluates; ``events`` events
    of those jobs; ``attempts`` failed, seen attempts at ``address``; and ``held`` held outputs, each read by a failed
    reader. The history is made through the Host's own calls where it writes what is left of it."""
    store = Store(path)
    data = json.dumps({"run_key": "address", "manifest_root": _ROOT})
    launch = '{"warm_entrypoint": null, "payload": {}}'
    rows = [(f"ended-{n}", f"evaluate:ended-{n}", "running", "{}") for n in range(ended)]
    rows += [(f"attempt-{n}", _ADDRESS, "running", data) for n in range(attempts)]
    rows += [(f"made-{n}", f"analyze:made-{n}", "succeeded", "{}") for n in range(held)]
    rows += [(f"reader-{n}", f"analyze:reader-{n}", "failed", "{}") for n in range(held)]
    insert = (
        "INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) "
        "VALUES (?, 'p', 'store', ?, ?, 'compute', ?, ?)"
    )
    evaluations = {f"ended-{n}": f"ended-{n + 1}" for n in range(0, ended - 1, 2)}
    with store.db:
        for job, request, state, job_data in rows:
            job_rows(store.db).execute(insert, (job, request, launch, job_data, state))
            if job in evaluations:
                continue
            for evaluation, producer in evaluations.items():
                if producer == job:
                    store.db.execute("INSERT INTO live_evaluations VALUES (?, ?, 1)", (evaluation, producer))
            if state == "running":
                if job.startswith("ended-"):
                    store.db.executemany(
                        "INSERT INTO events(job, project, kind, data, time) VALUES (?, 'p', 'phase', '{}', 0)",
                        [(job,)] * (events // max(ended, 1) + (int(job.split("-")[1]) < events % max(ended, 1))),
                    )
                for evaluation, producer in evaluations.items():
                    if producer == job:
                        store.finished(store.get(evaluation), {"outcome": "succeeded"})
                store.finished(store.get(job), {"outcome": "failed"})
            else:
                store.db.execute("UPDATE jobs SET ended_at_ms=1 WHERE id=?", (job,))
        store.db.executemany(
            "INSERT INTO attempt_addresses VALUES ('p', ?, 'address', ?)", [(_ROOT, f"attempt-{n}") for n in range(attempts)],
        )
        store.db.execute("INSERT INTO address_requests VALUES ('p', ?, 'address', 'evaluate:earlier')", (_ROOT,))
        store.db.executemany(
            "INSERT INTO held_outputs VALUES ('store', ?, 'out', 'out', ?, ?, 1)",
            [(f"analyze:made-{n}", f"made-{n}", f"{n:064x}") for n in range(held)],
        )
        store.db.executemany(
            "INSERT INTO job_reads(job, request, store_id) VALUES (?, ?, 'store')",
            [(f"reader-{n}", f"analyze:made-{n}") for n in range(held)],
        )
        store.db.execute("UPDATE jobs SET seen_at_ms=ended_at_ms WHERE ended_at_ms IS NOT NULL")
        job_rows(store.db).executemany(
            "INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) "
            "VALUES (?, 'p', 'store', ?, ?, 'compute', '{}', ?)",
            [
                ("current", _ADDRESS, launch, "running"), ("waiting", "evaluate:waiting", launch, "queued"),
                ("free", "evaluate:free", launch, "queued"), ("viewed", "analyze:viewed", launch, "succeeded"),
                ("reading", "analyze:reading", launch, "queued"),
            ],
        )
        store.db.execute(
            """INSERT INTO edges(job, parent, request, publication, authenticated_completion)
               VALUES ('waiting', 'current', ?, '', 1)""",
            (_ADDRESS,),
        )
        store.db.execute("INSERT INTO held_outputs VALUES ('store', 'analyze:viewed', 'out', 'out', 'viewed', ?, 1)", ("ef" * 32,))
        store.db.execute("INSERT INTO job_reads(job, request, store_id) VALUES ('reading', 'analyze:viewed', 'store')")
    store.held.hold("store", "analyze:viewed")
    store.policy(compute=2)
    return store


def _tick(store: Store) -> None:
    """What the scheduler's pass asks of the Host's record, as `feedbax.host.daemon.Host._tick` asks it."""
    store.stopping_live_evaluations()
    store.active()
    if store.held.due():
        store.held.release()
    store.resolve_completions()
    store.deferred.settle()
    store.ready()
    store.active()


def _admission(store: Store, job_id: str) -> None:
    """Admit a job at ``address``, whose recorded request it changes."""
    job = Job(job_id, "p", {_ADDRESS: "kept"}, LAUNCH, data={"run_key": "address", "manifest_root": _ROOT})
    record = {"project": "p", "command": {"store": _ROOT}, "runs": {"address": {"request_id": _ADDRESS}}}
    store.admit(f"admit-{job_id}", [AdmissionItem("address", job).to_payload()], record)


@pytest.mark.parametrize("grown", ["ended", "events", "attempts", "held"])
def test_a_tick_an_admission_and_an_ending_cost_the_same_however_long_the_hosts_history(tmp_path, monkeypatch, grown):
    """Caught: a tick that reads every attempt of a request one of whose jobs had an event, every held output, or
    every live Evaluate that ever ran; an admission that reads every job ever admitted at an address or every attempt
    of its request; an ending that reads every attempt of its request."""
    monkeypatch.setattr(Store, "_resolve_checkpoint_edge", lambda self, job, parent, payload: None)
    hosts = [_long_history(tmp_path / "small.sqlite3"), _long_history(tmp_path / "large.sqlite3", **{grown: 2000})]
    costs: dict[str, list[int]] = {"tick": [], "ending": [], "admission": []}
    for store in hosts:
        with closing(store.db):
            _tick(store)
            with store.db:
                store.ingest(store.get("current"), "progress", {"completed": 1})
            costs["tick"].append(vm_steps(store.db, lambda store=store: _tick(store))[0])
            costs["ending"].append(_cost(store, lambda store=store: store.finished(store.get("current"), {"outcome": "failed"})))
            costs["admission"].append(vm_steps(store.db, lambda store=store: _admission(store, "next"))[0])
            ready = [row["id"] for row in store.ready()]
            assert ready == ["reading", "free"], ready
    assert all(large <= 1.2 * small for small, large in costs.values()), costs


def _start(directory, *, ended: int, monkeypatch) -> tuple[int, int, list[str]]:
    """The SQLite steps and directory entries a Host's start reads to settle its deliveries, on a Host with ``ended``
    jobs whose files it settled when it last closed and three that ended after, each with a log and an input; and the
    files left of those three."""
    from feedbax.host import daemon

    directory.mkdir()
    store = Store(directory / "host.sqlite3")
    deliveries = directory / "deliveries"

    def delivered(job: str) -> None:
        folder = deliveries / job / "1"
        folder.mkdir(parents=True)
        (folder / "log").write_text("ran\n")
        (folder / "input.json").write_text("{}")

    with closing(store.db):
        with store.db:
            job_rows(store.db).executemany(
                "INSERT INTO job_rows(id, project, request, launch, slot, data, state, ended_at_ms) "
                "VALUES (?, 'p', ?, '{}', 'compute', '{}', 'failed', ?)",
                [(f"old-{n}", f"evaluate:old-{n}", 1) for n in range(ended)]
                + [(f"new-{n}", f"evaluate:new-{n}", 3) for n in range(3)],
            )
        for n in range(ended):
            folder = deliveries / f"old-{n}" / "1"
            folder.mkdir(parents=True)
            (folder / "log").write_text("ran\n")
        for n in range(3):
            delivered(f"new-{n}")
        store.record_put(daemon.CUSTODY_SETTLED, {"ended_at_ms": 2})
        listed = 0
        iterdir, scandir = type(deliveries).iterdir, os.scandir

        def counted_iterdir(path):
            nonlocal listed
            for entry in iterdir(path):
                listed += 1
                yield entry

        def counted_scandir(path="."):
            nonlocal listed
            entries = list(scandir(path))
            listed += len(entries)
            return iter(entries)

        with monkeypatch.context() as patch:
            patch.setattr(type(deliveries), "iterdir", counted_iterdir)
            patch.setattr(os, "scandir", counted_scandir)
            steps, _ = vm_steps(store.db, lambda: daemon.settle_custody(store, deliveries))
        left = sorted(str(path.relative_to(deliveries)) for path in deliveries.glob("new-*/*/*"))
    return steps, listed, left


def test_a_hosts_start_reads_only_the_jobs_ended_since_it_last_settled_them(tmp_path, monkeypatch):
    """Caught: a Host's start reading every job id and listing every job's deliveries folder, so that each start costs
    the Host's whole history; or leaving the worker files of a job that ended after the Host last settled them."""
    few = _start(tmp_path / "few", ended=10, monkeypatch=monkeypatch)
    many = _start(tmp_path / "many", ended=2000, monkeypatch=monkeypatch)
    assert few[2] == many[2] == [f"new-{n}/1/log" for n in range(3)]
    assert many[1] == few[1] and many[0] <= 1.2 * few[0], (few, many)
