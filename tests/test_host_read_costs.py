"""What a Host status read costs in Store work, counted on a Train collected from another Host at two lengths.

A whole-plan snapshot compares every saved Analyze with the checkpoints it selected. Its hashing follows the
checkpoints selected, not the Train's length, and a repeated read over an unchanged Store hashes nothing.
"""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path

import pytest

from feedbax.application.composition import load_application
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.model_checkpoint import model_replica_array_path
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.jobs import JobService, take_custody
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content
from feedbax.persistence.train_job import read_train_job_entry
from feedbax.project_folder import ProjectFolder
from tests.support.host import token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.managed_train_fixture import managed_train_project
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
            token=token("here"), reuse_completed=True,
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


def _fresh_process(monkeypatch) -> None:
    monkeypatch.setattr(artifact_custody, "_verified", artifact_custody._VerifiedObjects(
        entries=200_000, kept_bytes=64 * 1024 * 1024, kept_object=1024 * 1024,
    ))
    monkeypatch.setattr(artifact_custody, "_decoded", artifact_custody._Decoded(entries=8192))


def test_a_snapshot_hashes_the_checkpoints_it_selects_and_a_repeated_one_hashes_nothing(collected, monkeypatch):
    """Caught: a status read hashes every checkpoint of a collected Train lineage (13 s on 9 Dec), or hashes the
    same objects again on every read."""
    host, local, reads, _ = collected
    first = {}
    for name, read in reads.items():
        _fresh_process(monkeypatch)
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
