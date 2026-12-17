"""What a Host status read costs.

A whole-plan snapshot compares every saved Analyze with the checkpoints it selected, counted on a Train collected
from another Host at two lengths: its hashing follows the checkpoints selected, not the Train's length, and a
repeated read over an unchanged Store hashes nothing. Activity's reads for one event page follow the rows the page
shows, not the Host's other jobs or the submissions it accepted before.
"""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
from threading import Semaphore

import pytest

from feedbax.feeds import Cursor, Journal
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.model_checkpoint import model_replica_array_path
from feedbax.contracts.project import Project
from feedbax.contracts.jobs import StudioActivityJob
from feedbax.host import AdmissionItem, Edge, HostClient, ladder
from feedbax.host.store import Store
from feedbax.host_evidence import KeptHostEvidence
from feedbax.jobs import JobService, resumed_run, take_custody
from feedbax.job_status import host_cursor
from feedbax.keeping import underway
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content
from feedbax.persistence.receipt_summaries import _studio
from feedbax.persistence.train_job import publications, read_train_job
from feedbax.project_folder import ProjectFolder
from feedbax.web.services.job_activity import JobActivity
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.host import held_until_released, inline_job, request_of, token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.managed_train_fixture import managed_train_project
from tests.support.open_requests import PRODUCER, PROJECT, Cost, CountedHost, open_requests, values
from tests.support.object_memo import forget_read_objects
from tests.support.store_damage import writable_store_object
from tests.support.exact_operation_checkpoint import PROBE
from tests.support.saved_project import save_project
from tests.support.probe_plugin import install_plugin
from tests.support.host_rows import job_rows, request_column

pytestmark = pytest.mark.count

SHORT, LONG = 4, 8
"""The two Train lengths compared, in updates, each saving every update: a cost that follows the length doubles."""


@pytest.fixture
def collected(tmp_path, monkeypatch):
    """Two Trains of SHORT and LONG updates run on another Host and collected here, the long one in two attempts (Run
    Until SHORT, then Resume), and one Analyze of each that reads its update 2, run here. Yields this Host, the
    project, its Store, each Analyze's request and each Train's newest attempt."""
    install_plugin(monkeypatch, tmp_path, "checkpoint_probe", PROBE, entry="probe")
    registries = application_registries()
    folders = ProjectFolder(tmp_path / "projects", registries)
    raw = managed_train_project(batches=SHORT).model_dump(mode="json", by_alias=True, exclude_unset=True)
    base = raw["steps"]["train"]
    base["base"]["inline"].update(method="checkpoint_probe.increment", settings={}, seed=7)
    base["base"]["inline"]["training_config"].update(batch_size=1, checkpoints=[{"every": 1}], replicates=1)
    raw["documents"]["read-model"] = {"label": "read-model", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": {"model": {"kind": "model"}},
        "operations": {"read_weight": {
            "label": "Read", "operation": "checkpoint_probe.read_weight", "inputs": {"model": {"input": "model"}},
        }},
    }}
    del raw["steps"]["train"]
    for name, updates in (("short", SHORT), ("long", LONG)):
        train = json.loads(json.dumps(base))
        train["label"] = name.capitalize()
        train["base"]["inline"]["training_config"]["n_batches"] = updates
        raw["steps"][name] = train
        raw["steps"][f"read-{name}"] = {
            "label": f"Read {name}", "kind": "analyze", "base": {"document": "read-model"},
            "inputs": {"model": {"step": name, "checkpoint": {"at": 2}}},
            "sweep": {"axes": {"model": {"input": "model"}}},
        }

    def save(store: Path):
        save_project(folders.root / "probe", Project.model_validate(raw), store=str(store))
        review = folders.read_plan("probe", revision=None)
        assert not review.plan.diagnostics, [(d.path, d.detail) for d in review.plan.diagnostics]
        return review, {row.key.step: row.key for row in review.plan.rows}

    def settled(client, job, state="succeeded"):
        def read():
            (found,) = client.jobs(job_id=job, include_launch=True)
            return found if found["outcome"] is not None else None

        row = wait_until(read)
        assert row["state"] == state, row["outcome"]
        return row

    with inline_host_at(tmp_path / "venue") as venue:
        review, keys = save(tmp_path / "venue-results")
        service = JobService(venue, registries)
        (short,) = service.admit_plan(folders, review, run_keys=(keys["short"],), token=token("venue")).items
        (first,) = service.admit_plan(
            folders, review, run_keys=(keys["long"],), token=token("venue-until"), until=SHORT,
        ).items
        stopped = settled(venue, first.job_id, "stopped")
        resumed = service.resume(
            resumed_run(review, keys["long"]), stopped["id"], token("venue-resume"), guards=(),
        )
        trained = {"short": settled(venue, short.job_id), "long": settled(venue, resumed.job_id)}
    with inline_host_at(tmp_path / "here") as here:
        local, keys = save(tmp_path / "results")
        jobs = JobService(here, registries)
        for row in trained.values():
            take_custody(ImmutableArtifactBlobProvider(review.store_path), row, project=local.project_id, store=local.store_path)
        items = jobs.admit_plan(
            folders, local, run_keys=tuple(keys[step] for step in ("short", "long", "read-short", "read-long")),
            token=token("here"),
        ).items
        reads = {}
        for item in items:
            step = json.loads(item.run_key.split("/")[0])[1]
            if step.startswith("read-"):
                assert item.disposition == "admitted", item.reason
                reads[step] = settled(here, item.job_id)
        yield here, local, reads, {step: row["id"] for step, row in trained.items()}


def _snapshot(host, local, read: dict) -> dict:
    return host.jobs_snapshot(
        project=local.project_id, include_launch=True, checkpoint_progress_root=str(local.store_path),
        checkpoint_admission=(str(local.store_path), [read["request"]]),
    )


@contextmanager
def _hashed(monkeypatch) -> Iterator[Counter[str]]:
    """Count each Store object whose bytes are hashed, by digest, starting as a new process would."""
    hashed: Counter[str] = Counter()
    read_blob, stream = artifact_custody._read_blob, artifact_custody._stream_file_descriptor

    def counted_read(target, expected_size):
        hashed[target.name] += 1
        return read_blob(target, expected_size)

    with monkeypatch.context() as patch:
        patch.setattr(artifact_custody, "_read_blob", counted_read)
        patch.setattr(artifact_custody, "_stream_file_descriptor", lambda *args, **kwargs: (
            hashed.update(("streamed",)), stream(*args, **kwargs))[1])
        yield hashed


def test_a_snapshot_hashes_the_checkpoints_it_selects_and_a_repeated_one_hashes_nothing(collected, monkeypatch):
    """Caught: a status read hashes every checkpoint of a collected Train lineage (13 s on 9 Dec), or hashes the
    same objects again on every read."""
    host, local, reads, _ = collected
    first = {}
    for name, read in reads.items():
        forget_read_objects(monkeypatch)
        with _hashed(monkeypatch) as hashed:
            assert _snapshot(host, local, read)["checkpoint_differences"] == {}
        first[name] = sum(hashed.values())
        with _hashed(monkeypatch) as hashed:
            assert _snapshot(host, local, read)["checkpoint_differences"] == {}
        assert not hashed, f"a repeated read of {name} hashed {sum(hashed.values())} objects"
    assert first["read-short"] == first["read-long"], first
    _studio.cache_clear()
    for name, read in reads.items():
        forget_read_objects(monkeypatch)
        _snapshot(host, local, read)
        with _hashed(monkeypatch) as hashed:
            assert _snapshot(host, local, read)["checkpoint_differences"] == {}
        assert not hashed, f"a read of {name} after its rebuild hashed {sum(hashed.values())} objects"


def test_a_replaced_checkpoint_object_is_noticed_by_the_next_read(collected, monkeypatch):
    """Caught: a read trusts a checkpoint it hashed before after its file was rewritten."""
    host, local, reads, trains = collected
    read = reads["read-long"]
    assert _snapshot(host, local, read)["checkpoint_differences"] == {}
    store = ImmutableArtifactBlobProvider(local.store_path)
    (checkpoint,) = (
        job.recovery for job in publications(store, read_train_job(store, trains["long"]).ref)
        if job.recovery.pointer.completed_updates == 2
    )
    manifest = verify_method_checkpoint_content(store, checkpoint.pointer, checkpoint.content)
    (arrays,) = (file.object for file in store.get_tree(manifest.model.tree).files
                 if file.relative_path == model_replica_array_path(0))
    path = store.object_path(arrays)
    original = path.read_bytes()
    with writable_store_object(path):
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert read["id"] in _snapshot(host, local, read)["checkpoint_differences"]


_FAILS = "raise RuntimeError('ends failed')"
"""An inline job's source: it ends failed at once, so its row is terminal and reads nothing from a Store."""


def _studio_record(project: str, store: str, runs: dict) -> dict:
    return {
        "project": project, "continues": None, "runs": runs, "command": {"store": store},
        "actor": {"client": "cli", "label": "probe"},
    }


def _row_data(address: str, store: str) -> dict:
    """What a Studio job at ``address`` of ``store`` states."""
    return {
        "run_key": address, "manifest_root": store, "label": address, "stage_id": "train", "scenario_id": "default",
        "coordinates": {},
    }


def _admit_rows(
    host: HostClient, name: str, project: str, store: str, addresses: list[str], *, actor: bool = True,
    waiting_on: str | None = None,
):
    """Admit one failing Studio job per address under one submission, as the backend does, and wait for them to end;
    or, `waiting_on` a live job, leave them queued behind it."""
    jobs = [
        replace(
            inline_job(
                f"{name}-{address}", _FAILS, project=project, request=f"train:{name}-{address}",
                edges=(Edge(waiting_on),) if waiting_on is not None else (),
            ),
            data=_row_data(address, store) | ({"actor": {"client": "cli", "label": "probe"}} if actor else {}),
        )
        for address in addresses
    ]
    host.admit(
        token(name), [AdmissionItem(job.data["run_key"], job) for job in jobs],
        record=_studio_record(project, store, {job.data["run_key"]: {"request_id": request_of(job)} for job in jobs}),
    )
    if waiting_on is None:
        for job in jobs:
            wait_until(lambda job=job: host.jobs(job_id=job.id)[0]["outcome"])
    return jobs


def _activity_reads(tmp_path: Path, *, shown: int, others: int, history: int) -> dict[str, int]:
    """The JSON values of each Host reply one Activity event page reads, on a Host of its own that holds `others`
    ended jobs and `history` submissions of 50 reused rows, accepted before the page's `shown` jobs. The shown jobs
    wait on a held job, so each page holds the same events whatever state a worker is in; inline deliveries run one
    at a time, so the held job starts after the others end."""
    project, store = "probe", str(tmp_path / "results")
    release = tmp_path / f"release-{shown}-{others}-{history}"
    with inline_host_at(tmp_path / f"host-{shown}-{others}-{history}") as host:
        if others:
            _admit_rows(host, "other", project, store, [f"other-{index}" for index in range(others)])
        for index in range(history):
            runs = {f"row-{row}": {"request_id": f"train:history-{index}-{row}"} for row in range(50)}
            host.admit(
                token(f"history-{index}"), [AdmissionItem(address, disposition="reused") for address in runs],
                record=_studio_record(project, store, runs),
            )
        gate = inline_job("gate", held_until_released(release), project=project)
        host.admit(token("gate"), [AdmissionItem(gate.id, gate)], record={})
        wait_until(lambda: host.jobs(job_id=gate.id)[0]["state"] == "running")
        after = host_cursor(host.events(None)["cursor"])
        _admit_rows(host, "shown", project, store, [f"shown-{index}" for index in range(shown)], waiting_on=gate.id)
        replies: Counter[str] = Counter()
        call = host._call

        def counted(op, **request):
            reply = call(op, **request)
            replies[op] += values(reply)
            return reply

        host._call = counted
        page = JobService(host, new_application_registry_bundle()).activity_page(after=after, wait=0)
        host._call = call
        release.touch()
        assert sum(isinstance(entry.activity, StudioActivityJob) for entry in page.entries) == shown
        return dict(replies)


def test_an_activity_page_reads_what_it_shows_and_not_the_other_jobs_or_earlier_submissions(tmp_path):
    """Caught: each Activity page read every submission the Host ever accepted, twice a second while a Train ran,
    and failed for every window once they summed past the 32 MiB message cap."""
    shown = _activity_reads(tmp_path, shown=1, others=0, history=0)
    assert _activity_reads(tmp_path, shown=2, others=0, history=0) != shown
    assert _activity_reads(tmp_path, shown=1, others=3, history=0) == shown
    assert _activity_reads(tmp_path, shown=1, others=0, history=4) == shown


def test_activity_marks_the_row_a_later_submission_gave_another_request(tmp_path):
    """Caught: the row of request B stays the current definition after a later run reuses A's result at its
    address, or a Host upgraded from before jobs carried their actor loses who submitted each."""
    project, store, address = "probe", str(tmp_path / "results"), "row"
    root = tmp_path / "host"
    with inline_host_at(root) as host:
        (a,) = _admit_rows(host, "a", project, store, [address], actor=False)
        (b,) = _admit_rows(host, "b", project, store, [address], actor=False)
    with closing(sqlite3.connect(root / "host.sqlite")) as database, database:
        database.execute("DROP TABLE address_requests")
        with request_column(database):
            ladder.STEPS[0](database)

    def activity(host):
        rows = JobService(host, new_application_registry_bundle()).activity(None).rows
        return {row.job_id: (row.earlier_definition, row.actor and row.actor.label) for row in rows}

    with inline_host_at(root) as host:
        assert activity(host) == {a.id: (True, "probe"), b.id: (False, "probe")}
        host.admit(
            token("reuse-a"), [AdmissionItem(address, disposition="reused")],
            record=_studio_record(project, store, {address: {"request_id": request_of(a), "reused_job_id": a.id}}),
        )
        assert activity(host) == {a.id: (False, "probe"), b.id: (True, "probe")}


def test_a_window_following_activity_holds_what_a_fresh_read_gives_after_each_submission(tmp_path):
    """Caught: a submission changes which request is current at an address, by a new job, a reuse or a live job
    attached there, and an open window keeps the earlier definition of the rows at that address."""
    project, store = "probe", str(tmp_path / "results")
    release = tmp_path / "release"
    with inline_host_at(tmp_path / "host") as host:
        (a,) = _admit_rows(host, "a", project, store, ["x"])
        (b,) = _admit_rows(host, "b", project, store, ["x"])
        gate = inline_job("gate", held_until_released(release), project=project)
        host.admit(token("gate"), [AdmissionItem(gate.id, gate)], record={})
        wait_until(lambda: host.jobs(job_id=gate.id)[0]["state"] == "running")
        (live,) = _admit_rows(host, "live", project, store, ["z"], waiting_on=gate.id)

        def new(name: str, address: str):
            return AdmissionItem(address, replace(
                live, id=name, requests={f"train:{name}": "kept"}, data=live.data | {"run_key": address, "label": name},
            )), {"request_id": f"train:{name}"}

        def reused(job):
            return AdmissionItem("x", disposition="reused"), {"request_id": request_of(job), "reused_job_id": job.id}

        attached = AdmissionItem("x", replace(live, id="other", data=live.data | {"run_key": "x"})), {"request_id": request_of(live)}
        service = JobService(host, new_application_registry_bundle())
        activity = JobActivity(service, Journal("backend", 64))

        def current() -> set[str]:
            """The jobs at x that Activity shows as of the current definition."""
            return {row.job_id for row in activity.snapshot().jobs if row.run_key == "x" and not row.earlier_definition}

        try:
            assert current() == {b.id}
            for name, submitted, shown in (
                ("new", [new("c", "x")], {"c"}),
                ("new and reused", [new("d", "y"), reused(a)], {a.id}),
                ("reused", [reused(b)], {b.id}),
                ("new and attached", [new("e", "w"), attached], set()),
                ("reused again", [reused(b)], {b.id}),
                ("unchanged", [reused(b)], {b.id}),
            ):
                head = host.ping()["stream_id"], host.events(None)["cursor"]
                host.admit(
                    token(name), [item for item, _ in submitted],
                    record=_studio_record(project, store, {item.run_key: run for item, run in submitted}),
                )
                activity.advance()
                fresh = service.activity(None).rows
                assert {row.job_id: row for row in activity.snapshot().jobs} == {row.job_id: row for row in fresh}, name
                assert current() == shown, name
                if name == "unchanged":
                    assert (host.ping()["stream_id"], host.events(None)["cursor"]) == head
            assert not any(
                event.kind == "redefined" for job in (a, b) for event in service.run_events(job.id)
            )
        finally:
            activity.close()
            release.touch()


class _FollowedHost(CountedHost):
    """A counted Host whose wait for an event ends when the test says the Host has one."""

    def __init__(self, database: Path) -> None:
        super().__init__(database)
        self.closed = False
        self.wrote = Semaphore(0)

    def events(self, after, *, projects=(), limit: int = 256, wait: float = 0):
        if not self.closed:
            self.wrote.acquire()
        return super().events(after, projects=projects, limit=limit, wait=wait)

    def close(self) -> None:
        self.closed = True
        self.wrote.release()


def _redefinition(directory: Path, *, changed: int, named: int = 2, others: int = 10, history: int = 0) -> Cost:
    """What a window's Activity reads after a submission that admits one job and reuses a result at ``named`` addresses,
    each with an ended job of request a and one of request b, where ``changed`` of them get another current request; on a Host with
    ``others`` open jobs of the same project and ``history`` ended ones, each with a submission of its own. The jobs
    at addresses past the first two are dismissed, so that Activity lists the same rows whatever ``named``; a
    redefinition writes an event only for the rows Activity lists."""
    opened = open_requests(directory, readers=others // 2, ended=history)
    listed = min(named, 2)

    def submit(name: str, request: Callable[[int], str]) -> int:
        """Reuse ``request`` of each address there and admit a job ``name``, and return how many events that writes."""
        made = replace(
            inline_job(name, "pass", project=PROJECT, request=f"train:{name}"), data=_row_data(name, opened.store),
        )
        store = Store(opened.database)
        with closing(store.db):
            before = store.head()
            store.admit(
                name, [item.to_payload() for item in (
                    AdmissionItem(name, made), *(AdmissionItem(f"at-{n}", disposition="reused") for n in range(named)),
                )],
                _studio_record(PROJECT, opened.store, {name: {"request_id": request_of(made)}} | {
                    f"at-{n}": {"request_id": f"train:{request(n)}-{n}"} for n in range(named)
                }),
            )
            return store.head() - before

    store = Store(opened.database)
    with closing(store.db), store.db:
        job_rows(store.db).executemany("""INSERT INTO job_rows(id, project, request, launch, slot, data, state, submitted_at_ms, ended_at_ms, seen_at_ms, outcome)
               VALUES (?, ?, ?, '{}', 'compute', ?, 'failed', 1, 2, ?, '{"outcome": "failed"}')""",
            [
                (f"{kind}-{n}", PROJECT, f"train:{kind}-{n}", json.dumps(_row_data(f"at-{n}", opened.store)), None if n < listed else 3)
                for n in range(named) for kind in "ab"
            ],
        )
        store.db.executemany(
            "INSERT INTO attempt_addresses VALUES (?, ?, ?, ?)",
            [(PROJECT, opened.store, f"at-{n}", f"{kind}-{n}") for n in range(named) for kind in "ab"],
        )
    assert submit("first", lambda n: "b") == listed + 1
    assert submit("unchanged", lambda n: "b") == 1
    host = _FollowedHost(opened.database)
    activity = JobActivity(JobService(host, new_application_registry_bundle()), Journal("backend", 4096))  # type: ignore[arg-type]

    def current() -> set[str]:
        return {
            row.job_id for row in activity.snapshot().jobs if row.run_key.startswith("at-") and not row.earlier_definition
        }

    try:
        assert current() == {f"b-{n}" for n in range(listed)}
        host.counted()
        assert submit("later", lambda n: "a" if n < changed else "b") == 2 * min(changed, listed) + 1
        host.wrote.release()
        wait_until(lambda: current() == {f"{'a' if n < changed else 'b'}-{n}" for n in range(listed)})
        return host.counted()
    finally:
        host.close()
        activity.close()


def test_a_window_reads_the_rows_a_submission_redefines_and_no_other_job_of_the_project(tmp_path):
    """Caught: a submission makes a window's Activity read every job of the project again (5.4 MB at 1,000 open on 15
    Dec), or writes an event for each row it names whose definition it leaves as it was."""
    base = _redefinition(tmp_path / "base", changed=1)
    two = _redefinition(tmp_path / "two", changed=2)
    assert (base.rows, two.rows) == (3, 5)
    assert two.values > 1.4 * base.values
    for name, sizes in {"open": {"others": 1000}, "history": {"history": 2000}, "submission": {"named": 1000}}.items():
        large = _redefinition(tmp_path / name, changed=1, **sizes)
        assert (large.ops, large.rows, large.values) == (base.ops, base.rows, base.values), name
        assert large.steps <= 1.5 * base.steps, (name, large.steps, base.steps)


def test_a_host_whose_submissions_sum_past_the_message_cap_still_serves_activity(tmp_path, monkeypatch):
    """Caught: once the stored submissions summed past the cap, every Activity read failed on every window. The cap
    is lowered to 64 KiB here so that a few submissions pass it."""
    import feedbax.host.client as client

    monkeypatch.setattr(client, "MAX_RPC_BYTES", 64 * 1024)
    project, store = "probe", str(tmp_path / "results")
    with inline_host_at(tmp_path / "host") as host:
        for index in range(4):
            runs = {f"row-{row}": {"request_id": f"train:history-{index}-{row}"} for row in range(300)}
            host.admit(
                token(f"history-{index}"), [AdmissionItem(address, disposition="reused") for address in runs],
                record=_studio_record(project, store, runs),
            )
        (shown,) = _admit_rows(host, "shown", project, store, ["shown"])
        service = JobService(host, new_application_registry_bundle())
        assert [row.job_id for row in service.activity(None).rows] == [shown.id]
        page = service.activity_page(after=Cursor(host.ping()["stream_id"], 0), wait=0)
        assert {entry.activity.job_id for entry in page.entries if entry.activity is not None} == {shown.id}


def _evidence_reply(tmp_path: Path, *, succeeded: int, failed: int, monkeypatch) -> tuple[list[dict], list[str]]:
    """The jobs of one Host reply to a backend's evidence read of `succeeded` succeeded and `failed` failed Trains,
    each its own request, and the Host's warnings while it answered, with every call counted as slow."""
    import logging

    from feedbax.host import daemon

    monkeypatch.setattr(daemon, "SLOW_OPERATION_SECONDS", 0.0)
    project, store = "probe", str(tmp_path / f"results-{succeeded}-{failed}")
    with inline_host_at(tmp_path / f"host-{succeeded}-{failed}") as host:
        jobs = [
            inline_job(f"{kind}-{index}", source, project=project, request=f"train:{kind}-{index}")
            for kind, count, source in (("ok", succeeded, "pass"), ("bad", failed, _FAILS)) for index in range(count)
        ]
        host.admit(token("rows"), [AdmissionItem(job.id, job) for job in jobs], record={})
        for job in jobs:
            wait_until(lambda job=job: host.jobs(job_id=job.id)[0]["outcome"])
        replies = []
        call = host._call

        def recorded(op, **request):
            reply = call(op, **request)
            if op == "jobs_snapshot":
                replies.append(json.loads(json.dumps(reply)))
            return reply

        host._call = recorded
        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append
        logger = logging.getLogger("feedbax.host")
        logger.addHandler(handler)
        try:
            KeptHostEvidence().read(
                host, project=project, root=store, store_id=None, requests=[request_of(job) for job in jobs],
            )
        finally:
            logger.removeHandler(handler)
            host._call = call
    (reply,) = replies
    return reply["jobs"], [
        record.getMessage() for record in records
        if record.levelno == logging.WARNING and record.getMessage().startswith("Host operation jobs_snapshot")
    ]


def test_an_evidence_read_returns_launches_only_of_jobs_whose_launch_a_reader_reads(tmp_path, monkeypatch):
    """Caught: the Host returns the launch of every succeeded job a backend reads evidence of, most of a 3 MB reply,
    which the backend then drops; or drops the launch of a failed job, which a reader reads."""
    for succeeded in (2, 5):
        rows, _ = _evidence_reply(tmp_path, succeeded=succeeded, failed=1, monkeypatch=monkeypatch)
        assert sorted((row["state"], "launch" in row) for row in rows) == [
            ("failed", True), *[("succeeded", False)] * succeeded,
        ]


def test_a_slow_host_call_logs_its_arguments_times_and_rows(tmp_path, monkeypatch):
    """Caught: a slow Host read logs nothing that says whether its time was spent waiting for a thread or running,
    or how much it was asked and returned (23 s for 565 jobs on 9 Dec, not attributable)."""
    _, lines = _evidence_reply(tmp_path, succeeded=3, failed=0, monkeypatch=monkeypatch)
    (line,) = lines
    assert "requests 3," in line and "returned 3 rows" in line
    assert "for its thread" in line and " ran " in line and "in all" in line


_VOLATILE = {"worker_pid", "phase"}
"""Fields of an inline job's row that vary between Hosts by how far its worker got, not by what was read."""


def _standing_read(tmp_path: Path, monkeypatch, *, asked: int, others: int, history: int) -> dict[str, int]:
    """What one standing read of `asked` Analyze requests costs, on a Host that also holds `others` requests not asked
    and `history` succeeded attempts of each request, the last of which is its current receipt in the Store; the
    first asked request also has a live attempt, queued behind a held job."""
    from hashlib import sha256

    from datetime import UTC, datetime

    import inspect

    from feedbax.host import conversions
    from feedbax.host_evidence import _LAUNCH_READ
    from feedbax.persistence.committed import attempt_ref_name, attempt_value, run_ref_name, run_value
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.conversion_record import RECORD_REF
    from tests.support.conversion_record import write_conversion

    name = f"{asked}-{others}-{history}"
    project, root = "probe", tmp_path / f"results-{name}"
    root.mkdir()
    requests = [f"analyze:{sha256(f'request-{index}'.encode()).hexdigest()}" for index in range(asked + others)]
    attempts = {
        request: [
            replace(
                inline_job(f"a{attempt}-r{index:02}", "pass", project=project, request=request),
                data={"manifest_root": str(root)},
            )
            for attempt in range(history)
        ]
        for index, request in enumerate(requests)
    }
    release = tmp_path / f"release-{name}"
    receipts: Counter[str] = Counter()
    read_receipt = SuccessView.read_receipt

    def counted(view, ref):
        receipts[ref.sha256] += 1
        return read_receipt(view, ref)

    settling: Counter[str] = Counter()
    init, read_store_id, read_named_ref, settle = (
        ImmutableArtifactBlobProvider.__init__, ImmutableArtifactBlobProvider.read_store_id,
        ImmutableArtifactBlobProvider.read_ref, conversions.settle_conversion,
    )

    def in_settling() -> bool:
        return any(frame.function == "recorded_conversion" for frame in inspect.stack(0)[1:4])

    def opened(provider, *args, **kwargs):
        settling["opens"] += in_settling()
        return init(provider, *args, **kwargs)

    def identified(provider):
        settling["id reads"] += in_settling()
        return read_store_id(provider)

    def read_ref(provider, name):
        settling["record reads"] += name == RECORD_REF
        return read_named_ref(provider, name)

    def settled(*args):
        settling["settles"] += 1
        return settle(*args)

    with inline_host_at(tmp_path / f"host-{name}") as host:
        jobs = [job for made in attempts.values() for job in made]
        for attempt in range(history):
            made = [attempts[request][attempt] for request in requests]
            host.admit(token(f"history-{attempt}"), [AdmissionItem(job.id, job) for job in made], record={})
            for job in made:
                wait_until(lambda job=job: host.jobs(job_id=job.id)[0]["outcome"])
        gate = inline_job("gate", held_until_released(release), project=project)
        live = replace(
            inline_job("live-r00", "pass", project=project, request=requests[0], edges=(Edge(gate.id),)),
            data={"manifest_root": str(root)},
        )
        host.admit(token("live"), [AdmissionItem(job.id, job) for job in (gate, live)], record={})
        wait_until(lambda: host.jobs(job_id=gate.id)[0]["state"] == "running")
        store = ImmutableArtifactBlobProvider(root)
        ref = {job.id: store.store_object(job.id.encode()) for job in jobs}
        for job, receipt in ref.items():
            store.compare_and_swap_ref(
                attempt_ref_name(job), expected=None, replacement=attempt_value(receipt, datetime.now(UTC)),
            )
        for request, made in attempts.items():
            store.compare_and_swap_ref(run_ref_name(request), expected=None, replacement=run_value(ref[made[-1].id]))
        write_conversion(store)
        host.output_facts(project=project, manifest_root=str(root), requests=[])
        with monkeypatch.context() as patch:
            patch.setattr(SuccessView, "read_receipt", counted)
            patch.setattr(ImmutableArtifactBlobProvider, "__init__", opened)
            patch.setattr(ImmutableArtifactBlobProvider, "read_store_id", identified)
            patch.setattr(ImmutableArtifactBlobProvider, "read_ref", read_ref)
            patch.setattr(conversions, "settle_conversion", settled)
            reply = host.jobs_snapshot(
                project=project, include_launch=True, launch_states=_LAUNCH_READ, requests=requests[:asked],
                standing_root=str(root), checkpoint_admission=(str(root), requests[:asked]),
            )
        release.touch()
    rows = reply["jobs"]
    assert {row["id"] for row in rows} == {
        *(attempts[request][-1].id for request in requests[:asked]), live.id, gate.id,
    }
    return {
        **settling,
        "jobs": len(rows), "launches": sum("launch" in row for row in rows), "receipts": sum(receipts.values()),
        "bytes": len(json.dumps({**reply, "cursor": None, "jobs": [
            {key: value for key, value in row.items() if key not in _VOLATILE} for row in rows
        ]})),
    }


def test_a_standing_read_returns_live_jobs_and_current_receipts_whatever_the_rest_and_history(
    tmp_path, monkeypatch,
):
    """Caught: a standing read returns, reads the receipt of, or sends the launch of every earlier attempt of a
    request or the jobs of requests it did not ask for, so that its cost follows the project's history; or settling
    the conversion of the Store it names, which the Host has settled, costs more than one open, one id read and one read
    of the record's ref, or writes."""
    base = _standing_read(tmp_path, monkeypatch, asked=2, others=0, history=1)
    assert {key: base.get(key, 0) for key in ("opens", "id reads", "record reads", "settles")} == {
        "opens": 1, "id reads": 1, "record reads": 1, "settles": 0,
    }, base
    assert _standing_read(tmp_path, monkeypatch, asked=3, others=0, history=1)["jobs"] == base["jobs"] + 1
    assert _standing_read(tmp_path, monkeypatch, asked=2, others=3, history=1) == base
    assert _standing_read(tmp_path, monkeypatch, asked=2, others=0, history=3) == base


def test_a_read_of_what_reads_requests_returns_their_jobs_and_readers_and_no_other_job(tmp_path):
    """Caught: retire's Host question returning the project's other jobs or a reader that can no longer run, or
    missing a job that may still run and reads a selected request."""
    release = tmp_path / "release"
    project = "probe"
    with inline_host_at(tmp_path / "host") as host:
        producer = inline_job("producer", "pass", project=project, request="analyze:producer")
        reader = inline_job("reader", "pass", project=project, request="analyze:reader", edges=(Edge(producer.id),))
        other = inline_job("other", "pass", project=project, request="analyze:other")
        held = inline_job(
            "held", held_until_released(release), project=project, request="analyze:pinning", edges=(Edge(producer.id),),
        )
        host.admit(token("jobs"), [AdmissionItem(job.id, job) for job in (producer, reader, other)], record={})
        for job in (producer, reader, other):
            wait_until(lambda job=job: host.jobs(job_id=job.id)[0]["outcome"])
        host.admit(token("held"), [AdmissionItem(held.id, held)], record={})
        wait_until(lambda: host.jobs(job_id=held.id)[0]["state"] == "running")
        try:
            reply = host.jobs_snapshot(project=project, include_launch=True, reading=["analyze:producer"])
            assert {job["id"] for job in reply["jobs"]} == {producer.id, held.id}
        finally:
            release.touch()
        wait_until(lambda: host.jobs(job_id=held.id)[0]["outcome"])
        reply = host.jobs_snapshot(project=project, include_launch=True, reading=["analyze:producer"])
        assert {job["id"] for job in reply["jobs"]} == {producer.id}


def _open_costs(directory: Path, *, readers: int, ended: int) -> dict[str, Cost]:
    """What a backend's evidence reads cost on a Host whose running producer ``readers`` queued Evaluates read, after
    ``ended`` jobs: bringing the evidence of every open request current after one progress event of the producer, after
    one of the producer and one of a reader, and after one queued job ends; and a first read of ten requests."""
    opened = open_requests(directory, readers=readers, ended=ended)
    host = CountedHost(opened.database)

    def read(kept: KeptHostEvidence, requests: list[str]) -> Cost:
        held = kept.read(
            host, project=PROJECT, root=opened.store, store_id=opened.store_id, requests=requests,
        ).get("held")
        assert held is not None and set(held) == {request for request in requests if request.startswith("evaluate:held-")}
        return host.counted()

    def progress(store: Store, *jobs: str) -> None:
        for job in jobs:
            store.ingest(store.get(job), "progress", {"fraction": 0.5, "completed": 1, "total": 2})

    kept, every = KeptHostEvidence(), [
        PRODUCER, *(f"{kind}-{n}" for kind in ("evaluate:reader", "analyze:summary") for n in range(readers)),
    ]
    read(kept, every)
    costs = {}
    for name, write in {
        "progress": lambda store: progress(store, "producer"),
        "two changed": lambda store: progress(store, "producer", "reader-0"),
        "ended": lambda store: store.finished(store.get("summary-0"), {"outcome": "failed"}),
    }.items():
        store = Store(opened.database)
        with closing(store.db), store.db:
            write(store)
        costs[name] = read(kept, every)
    costs["ten asked"] = read(KeptHostEvidence(), [f"evaluate:{kind}-{n}" for kind in ("reader", "held") for n in range(5)])
    return costs


def test_one_changed_job_costs_a_whole_project_reader_one_request_however_many_are_open(tmp_path):
    """Caught: a progress event of a running producer makes `feedbax status` read every request that reads it again
    (21.8 MB at 1,000 open on 15 Dec), or an evidence read walks every live job or every held output and its readers."""
    small = _open_costs(tmp_path / "small", readers=10, ended=0)
    assert small["progress"].read == [PRODUCER]
    assert small["two changed"].read == [PRODUCER, "evaluate:reader-0"]
    assert small["two changed"].steps > 1.5 * small["progress"].steps
    assert small["two changed"].values > 1.5 * small["progress"].values
    for name, sizes in {"open": {"readers": 1000, "ended": 0}, "history": {"readers": 10, "ended": 2000}}.items():
        large = _open_costs(tmp_path / name, **sizes)
        for read, cost in large.items():
            assert cost.read == small[read].read, (name, read)
            assert cost.steps <= 1.5 * small[read].steps, (name, read, cost.steps, small[read].steps)
            assert cost.values <= 1.5 * small[read].values, (name, read, cost.values, small[read].values)


_PAGE = 5
"""How many ended runs one read of what Activity lists gives, in these tests."""


def _listed(
    directory: Path, monkeypatch, *, unseen: int, live: int = 2, seen: int = 0, elsewhere: int = 0, launch: int = 2,
) -> tuple[Cost, int, list[str]]:
    """What a read of what Activity lists of one project costs, in SQLite steps, rows and Store files opened, and the
    ended runs it gives then and by reading on, on a Host whose project holds ``live`` queued jobs and ``unseen`` and
    ``seen`` succeeded ones besides the running ``producer``, another project ``elsewhere`` of each kind, and each
    launch about ``launch`` bytes."""
    opened = open_requests(directory, readers=0, ended=0, held=0)
    names = {"unseen": unseen, "seen": seen, "live": live}
    rows = [
        (f"{project}-{kind}-{n}", project, kind)
        for project, counts in ((PROJECT, names), ("elsewhere", dict.fromkeys(names, elsewhere)))
        for kind, count in counts.items() for n in range(count)
    ]
    store = Store(opened.database)
    with closing(store.db), store.db:
        job_rows(store.db).executemany(
            """INSERT INTO job_rows(id, project, request, launch, slot, data, state, submitted_at_ms, ended_at_ms,
                                    seen_at_ms, outcome)
               VALUES (?, ?, ?, ?, 'compute', ?, ?, 1, ?, ?, ?)""",
            [
                (job, project, f"train:{job}", json.dumps({"payload": "x" * launch}), json.dumps(_row_data(job, opened.store)), *(
                    ("queued", None, None, None) if kind == "live"
                    else ("succeeded", 2 + n % 3, 9 if kind == "seen" else None, '{"outcome": "succeeded"}')
                )) for n, (job, project, kind) in enumerate(rows)
            ],
        )
    host = CountedHost(opened.database)
    service = JobService(host, new_application_registry_bundle())  # type: ignore[arg-type]
    files = [0]
    real = os.open

    def counted(*args, **kwargs):
        files[0] += 1
        return real(*args, **kwargs)

    with underway(), monkeypatch.context() as patched:
        patched.setattr(os, "open", counted)
        first = service.activity(PROJECT, limit=_PAGE)
    cost = host.counted()
    read, after = [row.job_id for row in first.rows], first.after
    while after is not None:
        more = service.activity(PROJECT, after=after, limit=_PAGE)
        assert all(row.status != "queued" for row in more.rows)
        read, after = read + [row.job_id for row in more.rows], more.after
    return cost, files[0], read


def test_activity_reads_what_it_lists_and_not_the_rest_of_the_project_or_its_history(tmp_path, monkeypatch):
    """Caught: Activity's first read of a project took 7.0 s on rlrmp3 on 16 Dec, reading every job the Host ever held
    of every project with its launch and edges, and the result of each ended run nobody had dismissed; or a read on
    from where the last ended skips a run, gives one twice, or gives one seen."""
    def unseen(count: int) -> list[str]:
        return [f"{PROJECT}-unseen-{n}" for n in range(count)]

    few, few_files, few_read = _listed(tmp_path / "few", monkeypatch, unseen=2)
    assert sorted(few_read) == sorted([*unseen(2), *(f"{PROJECT}-live-{n}" for n in range(2)), "producer"])
    shown, shown_files, _ = _listed(tmp_path / "shown", monkeypatch, unseen=_PAGE)
    assert shown.rows > few.rows and shown.steps > few.steps and shown_files > few_files
    for name, sizes in {
        "rest of the project": {"seen": 1000},
        "other projects": {"elsewhere": 1000},
        "launches": {"launch": 100_000},
        "history not yet seen": {"unseen": _PAGE + 1000},
    }.items():
        cost, files, read = _listed(tmp_path / name, monkeypatch, **{"unseen": _PAGE, **sizes})
        assert (cost.rows, files) == (shown.rows, shown_files), name
        assert cost.steps <= 1.5 * shown.steps, (name, cost.steps, shown.steps)
        assert cost.values <= 1.5 * shown.values, (name, cost.values, shown.values)
        listed = [job for job in read if "-live-" not in job and job != "producer"]
        assert sorted(listed) == sorted(unseen(sizes.get("unseen", _PAGE))) and len(set(listed)) == len(listed), name


def test_a_window_holds_what_activity_lists_and_dismissing_takes_runs_off_it(tmp_path):
    """Caught: Dismiss or Dismiss All Runs leaves a run listed in an open window, marks a run still running, or a
    run that ended after it was asked; or a window's first read of a project lists the runs of another."""
    opened = open_requests(tmp_path / "host", readers=0, ended=0, held=0)
    store = Store(opened.database)
    with closing(store.db), store.db:
        job_rows(store.db).executemany(
            """INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state, submitted_at_ms, ended_at_ms, outcome)
               VALUES (?, ?, 'store', ?, '{}', 'compute', ?, ?, 1, ?, ?)""",
            [
                (job, project, f"train:{job}", json.dumps(_row_data(job, opened.store)), *(
                    ("queued", None, None) if job.endswith("live") else ("failed", 2, '{"outcome": "failed"}')
                )) for job, project in (("a-ended", "a"), ("a-other", "a"), ("a-live", "a"), ("b-ended", "b"))
            ],
        )
    service = JobService(CountedHost(opened.database), new_application_registry_bundle())  # type: ignore[arg-type]
    activity = JobActivity(service, Journal("backend", 64))

    def listed(project: str | None) -> dict[str, bool]:
        return {job.job_id: job.seen for job in activity.snapshot(project=project).jobs}

    try:
        assert listed("a") == {"a-ended": False, "a-other": False, "a-live": False}
        writer = Store(opened.database)
        with closing(writer.db):
            assert writer.see(["a-ended", "a-live"]) == ["a-ended"]
            assert writer.see_all("a") == ["a-other"]
            assert writer.see_all("a") == []
        activity.advance()
        assert listed("a") == {"a-ended": True, "a-other": True, "a-live": False}
        assert listed("b") == {"b-ended": False}
        assert {job.job_id for job in service.activity("a").rows} == {"a-live"}
    finally:
        activity.close()


def test_dismiss_all_runs_writes_one_event_whatever_the_runs_it_dismisses(tmp_path):
    """Caught: Dismiss All Runs writes an event for each run it dismisses (329 at the first on rlrmp3 on 16 Dec), each
    stored, sent to every window and mirrored to every session; or it marks a live run, or a run of another project
    than the one asked."""

    def dismissed(name: str, project: str | None, count: int) -> tuple[int, set[str]]:
        """How many runs Dismiss All Runs of ``project`` marks, writing one event, and the runs left unseen, on a Host
        whose projects p and q each hold ``count`` ended runs not yet seen and one live run."""
        opened = open_requests(tmp_path / name, readers=0, ended=0, held=0)
        store = Store(opened.database)
        with closing(store.db):
            with store.db:
                job_rows(store.db).executemany(
                    """INSERT INTO job_rows(id, project, request, launch, slot, data, state, submitted_at_ms, ended_at_ms, outcome)
                       VALUES (?, ?, ?, '{}', 'compute', ?, ?, 1, ?, ?)""",
                    [
                        (job, scope, f"train:{job}", json.dumps(_row_data(job, opened.store)), *(
                            ("queued", None, None) if n == count else ("failed", 2 + n, '{"outcome": "failed"}')
                        ))
                        for scope in "pq" for n in range(count + 1) for job in (f"{scope}-{n}",)
                    ],
                )
            head = store.head()
            marked = store.see_all(project)
            events = store.db.execute("SELECT kind, data FROM events WHERE cursor > ?", (head,)).fetchall()
            unseen = {job for (job,) in store.db.execute("SELECT id FROM jobs WHERE seen_at_ms IS NULL AND id != 'producer'")}
        assert [(kind, json.loads(data)) for kind, data in events] == [
            ("seen_all", {} if project is None else {"project": project}),
        ], name
        return len(marked), unseen

    for count in (2, 1000):
        live = {f"p-{count}", f"q-{count}"}
        assert dismissed(f"p-{count}", "p", count) == (count, live | {f"q-{n}" for n in range(count)})
        assert dismissed(f"all-{count}", None, count) == (2 * count, live)
