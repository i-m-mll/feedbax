"""What a Host status read costs.

A whole-plan snapshot compares every saved Analyze with the checkpoints it selected, counted on a Train collected
from another Host at two lengths: its hashing follows the checkpoints selected, not the Train's length, and a
repeated read over an unchanged Store hashes nothing. Activity's reads for one event page follow the rows the page
shows, not the Host's other jobs or the submissions it accepted before.
"""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3

import pytest

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.application.composition import load_application
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.model_checkpoint import model_replica_array_path
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.contracts.jobs import StudioActivityJob
from feedbax.host import AdmissionItem, Edge, HostClient, HostError
from feedbax.jobs import JobService, take_custody
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content
from feedbax.persistence.train_job import read_train_job_entry
from feedbax.project_folder import ProjectFolder
from tests.support.host import held_until_released, inline_job, token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.managed_train_fixture import managed_train_project
from tests.support.object_memo import forget_read_objects
from tests.support.store_damage import writable_store_object
from tests.test_exact_operation_checkpoint import _PROBE

SHORT, LONG = 4, 8
"""The two Train lengths compared, in updates, each saving every update: a cost that follows the length doubles."""


@pytest.fixture
def collected(tmp_path, monkeypatch):
    """Two Trains of SHORT and LONG updates run on another Host and collected here, and one Analyze of each that
    reads its update 2, run here. Yields this Host, the project, its Store and each Analyze's request."""
    package = tmp_path / "checkpoint_probe"
    package.mkdir()
    (package / "__init__.py").write_text(_PROBE)
    metadata = tmp_path / "checkpoint_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: checkpoint-probe\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[feedbax.plugins]\nprobe = checkpoint_probe\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))))
    registries = load_application().bundle
    folders = ProjectFolder(
        tmp_path / "projects", components=registries.components, python_tasks=registries.python_tasks,
        operations=registries.operations, functions=registries.expression_functions,
        training_methods=registries.training_methods,
    )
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
        for name, data in dump_text_project(
            Project.model_validate(raw), ProjectConfiguration(project="probe", store=str(store)),
        ).items():
            path = folders.root / "probe" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        review = folders.read_plan("probe", revision=None)
        assert not review.plan.diagnostics, [(d.path, d.detail) for d in review.plan.diagnostics]
        return review, {row.key.step: row.key for row in review.plan.rows}

    def settled(client, job):
        def read():
            (found,) = client.jobs(job_id=job, include_launch=True)
            return found if found["outcome"] is not None else None

        row = wait_until(read)
        assert row["state"] == "succeeded", row["outcome"]
        return row

    with inline_host_at(tmp_path / "venue") as venue:
        review, keys = save(tmp_path / "venue-results")
        items = JobService(venue, registries).admit_plan(
            folders, review, run_keys=(keys["short"], keys["long"]), token=token("venue"),
        ).items
        trained = {
            json.loads(item.run_key.split("/")[0])[1]: settled(venue, item.job_id) for item in items
        }
    with inline_host_at(tmp_path / "here") as here:
        local, keys = save(tmp_path / "results")
        jobs = JobService(here, registries)
        for row in trained.values():
            take_custody(ImmutableArtifactBlobProvider(review.store_path), row, project=local.project_id, store=local.store_path)
            jobs.mirror_session_attempt(row, project=local.project_id, store=local.store_path, project_root=local.project_root)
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


def test_a_replaced_checkpoint_object_is_noticed_by_the_next_read(collected, monkeypatch):
    """Caught: a read trusts a checkpoint it hashed before after its file was rewritten."""
    host, local, reads, trains = collected
    read = reads["read-long"]
    assert _snapshot(host, local, read)["checkpoint_differences"] == {}
    store = ImmutableArtifactBlobProvider(local.store_path)
    (checkpoint,) = (
        checkpoint for checkpoint in read_train_job_entry(store, trains["long"]).checkpoints
        if checkpoint.pointer.completed_updates == 2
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
            data={
                "run_key": address, "manifest_root": store, "label": address, "stage_id": "train",
                "scenario_id": "default", "coordinates": {},
                **({"actor": {"client": "cli", "label": "probe"}} if actor else {}),
            },
        )
        for address in addresses
    ]
    host.admit(
        token(name), [AdmissionItem(job.data["run_key"], job) for job in jobs],
        record=_studio_record(project, store, {job.data["run_key"]: {"request_id": job.request} for job in jobs}),
    )
    if waiting_on is None:
        for job in jobs:
            wait_until(lambda job=job: host.jobs(job_id=job.id)[0]["outcome"])
    return jobs


def _nodes(value) -> int:
    if isinstance(value, dict):
        return 1 + sum(_nodes(item) for item in value.values())
    if isinstance(value, list):
        return 1 + sum(_nodes(item) for item in value)
    return 1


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
        after = host.events(wait=0)["head"]
        _admit_rows(host, "shown", project, store, [f"shown-{index}" for index in range(shown)], waiting_on=gate.id)
        replies: Counter[str] = Counter()
        call = host._call

        def counted(op, **request):
            reply = call(op, **request)
            replies[op] += _nodes(reply)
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
    with sqlite3.connect(root / "host.sqlite") as database:
        database.execute("DROP TABLE address_requests")
    database.close()

    def activity(host):
        rows = JobService(host, new_application_registry_bundle()).activity_snapshot(project=project).rows
        return {row.job_id: (row.earlier_definition, row.actor and row.actor.label) for row in rows}

    with inline_host_at(root) as host:
        assert activity(host) == {a.id: (True, "probe"), b.id: (False, "probe")}
        host.admit(
            token("reuse-a"), [AdmissionItem(address, disposition="reused")],
            record=_studio_record(project, store, {address: {"request_id": a.request, "reused_job_id": a.id}}),
        )
        assert activity(host) == {a.id: (False, "probe"), b.id: (True, "probe")}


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
        with pytest.raises(HostError) as refused:
            host.submissions(project=project)
        assert refused.value.code == "message_too_large"
        service = JobService(host, new_application_registry_bundle())
        assert [row.job_id for row in service.activity_snapshot(project=project).rows] == [shown.id]
        page = service.activity_page(after=0, wait=0)
        assert {entry.activity.job_id for entry in page.entries if entry.activity is not None} == {shown.id}


def _evidence_reply(tmp_path: Path, *, succeeded: int, failed: int, monkeypatch) -> tuple[list[dict], list[str]]:
    """The jobs of one Host reply to a backend's evidence read of `succeeded` succeeded and `failed` failed Trains,
    each its own request, and the Host's warnings while it answered, with every call counted as slow."""
    import logging

    from feedbax.host import daemon
    from feedbax.host_evidence import KeptHostEvidence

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
                host, project=project, root=store, store_id=None, requests=[job.request for job in jobs],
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

    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.effective_success import INDEX_REF, SuccessIndex
    from feedbax.host_evidence import _LAUNCH_READ
    from feedbax.persistence.effective_success import SuccessView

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
        ref = {job.id: ContentObjectRef((sha256(job.id.encode()).hexdigest(), 1)) for job in jobs}
        ImmutableArtifactBlobProvider(root).compare_and_swap_ref(INDEX_REF, expected=None, replacement=SuccessIndex(
            authored={request: ref[made[-1].id] for request, made in attempts.items()},
            attempts=ref,
        ).model_dump(mode="json"))
        with monkeypatch.context() as patch:
            patch.setattr(SuccessView, "read_receipt", counted)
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
        "jobs": len(rows), "launches": sum("launch" in row for row in rows), "receipts": sum(receipts.values()),
        "bytes": len(json.dumps({**reply, "cursor": None, "jobs": [
            {key: value for key, value in row.items() if key not in _VOLATILE} for row in rows
        ]})),
    }


def test_a_standing_read_returns_live_jobs_and_current_receipts_whatever_the_rest_and_history(
    tmp_path, monkeypatch,
):
    """Caught: a standing read returns, reads the receipt of, or sends the launch of every earlier attempt of a
    request or the jobs of requests it did not ask for, so that its cost follows the project's history."""
    base = _standing_read(tmp_path, monkeypatch, asked=2, others=0, history=1)
    assert _standing_read(tmp_path, monkeypatch, asked=3, others=0, history=1)["jobs"] == base["jobs"] + 1
    assert _standing_read(tmp_path, monkeypatch, asked=2, others=3, history=1) == base
    assert _standing_read(tmp_path, monkeypatch, asked=2, others=0, history=3) == base


def test_a_read_of_what_reads_requests_returns_their_jobs_and_readers_and_no_other_job(tmp_path):
    """Caught: retire's Host question returning the project's other jobs, or missing a job that reads a selected
    request by an edge or, while live, by its launch's ``retained``."""
    from feedbax.host.protocol import Launch

    release = tmp_path / "release"
    project = "probe"
    with inline_host_at(tmp_path / "host") as host:
        producer = inline_job("producer", "pass", project=project, request="analyze:producer")
        reader = inline_job("reader", "pass", project=project, request="analyze:reader", edges=(Edge(producer.id),))
        other = inline_job("other", "pass", project=project, request="analyze:other")
        held = inline_job("held", held_until_released(release), project=project, request="analyze:pinning")
        held = replace(held, launch=Launch(
            held.launch.argv, cwd=held.launch.cwd, warm_entrypoint=held.launch.warm_entrypoint,
            payload={"retained": {"analyze:producer": {}}},
        ))
        host.admit(token("jobs"), [AdmissionItem(job.id, job) for job in (producer, reader, other)], record={})
        for job in (producer, reader, other):
            wait_until(lambda job=job: host.jobs(job_id=job.id)[0]["outcome"])
        host.admit(token("held"), [AdmissionItem(held.id, held)], record={})
        wait_until(lambda: host.jobs(job_id=held.id)[0]["state"] == "running")
        try:
            reply = host.jobs_snapshot(project=project, include_launch=True, reading=["analyze:producer"])
            assert {job["id"] for job in reply["jobs"]} == {producer.id, reader.id, held.id}
        finally:
            release.touch()
        wait_until(lambda: host.jobs(job_id=held.id)[0]["outcome"])
        reply = host.jobs_snapshot(project=project, include_launch=True, reading=["analyze:producer"])
        assert {job["id"] for job in reply["jobs"]} == {producer.id, reader.id}
