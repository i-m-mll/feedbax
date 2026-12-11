"""A Train attempt's Store entry advances with each checkpoint its worker publishes."""

from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import signal

import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.host.job_completion import training_binding_path
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence import store_sync
from feedbax.persistence.train_job import _closure, advance_train_job, read_train_job
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, private_host as host_fixture, wait_until
from tests.support.publication_gate import publication_gate
from tests.support.canonical_train_admission import saved_chain
from tests.support.application_registry import application_registries, new_application_registry_bundle

host = host_fixture


@pytest.mark.real_process("A real Train worker publishes checkpoints to its Host, and is killed with signal 9.")
def test_entry_names_every_publication_and_outlives_a_killed_worker(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, _ = saved_chain(folders, updates=64, every=16)
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    jobs = JobService(host, new_application_registry_bundle())
    gate = tmp_path / "gate"
    worker = jobs._training_worker
    jobs._training_worker = replace(worker, env=worker.env | publication_gate(gate))
    for update in (0, 16, 32):
        (gate / f"hold-{update}").touch()
    assert store.store_id
    entries = Path(store.root) / "refs" / "jobs"
    entries.mkdir(parents=True, exist_ok=True)
    entries.chmod(0o500)
    try:
        (item,) = jobs.admit_plan(folders, reviewed, run_keys=(train,), token="entry-advances").items
        assert item.disposition == "admitted", item.reason
        job_id = item.job_id
        assert job_id is not None

        def row():
            (current,) = host.jobs(job_id=job_id)
            return current

        def row_where(condition):
            def read():
                current = row()
                return current if condition(current) else {}

            return wait_until(read)

        published = []

        def publication(completed):
            wait_until(lambda: (gate / f"at-{completed}").exists())
            current = row_where(
                lambda current: current["checkpoint"] and current["checkpoint"]["completed_updates"] == completed
            )
            published.append(current["checkpoint"]["pointer"])
            return current

        def entry_of(current):
            ref = ContentObjectRef.model_validate(current["train_entry"])
            return [checkpoint.pointer.model_dump(mode="json") for checkpoint in read_train_job(store, job_id, expected=ref).checkpoints]

        unwritable = publication(0)
        assert unwritable["state"] == "running"
        assert unwritable["train_entry"] is None and unwritable["train_entry_error"] is not None
    finally:
        entries.chmod(0o700)
    (gate / "hold-0").unlink()

    retried = publication(16)
    assert retried["state"] == "running" and retried["train_entry_error"] is None
    assert entry_of(retried) == published
    (gate / "hold-16").unlink()

    third = publication(32)
    assert entry_of(third) == published
    os.kill(int((gate / "at-32").read_text()), signal.SIGKILL)
    killed = row_where(lambda current: current["outcome"] is not None)
    assert killed["state"] == "interrupted", killed["outcome"]
    assert killed["train_entry"] == third["train_entry"]
    assert entry_of(killed) == published

    held = read_train_job(store, job_id)
    entry_ref = store.read_ref(f"jobs/{job_id}")
    assert entry_ref is not None and held.binding.model_dump(mode="json") in entry_ref["roots"]
    assert store.get_object(held.binding) == training_binding_path(Path(store.root), job_id).read_bytes()
    name = f"jobs/{job_id}"
    assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=None)
    reads, refs = [], []
    with monkeypatch.context() as counted:
        calls = Counter()
        for method in ("get_object", "get_tree", "verify_object"):
            original = getattr(ImmutableArtifactBlobProvider, method)

            def counting(*args, _method=method, _original=original, **kwargs):
                calls[_method] += 1
                return _original(*args, **kwargs)

            counted.setattr(ImmutableArtifactBlobProvider, method, counting)
        for count in range(1, len(held.checkpoints) + 1):
            calls.clear()
            refs.append(advance_train_job(store, held.model_copy(update={"checkpoints": held.checkpoints[:count]})))
            reads.append(dict(calls))
    read = [{method: calls[method] for method in ("get_object", "get_tree")} for calls in reads]
    assert reads[2] and read[1] == read[2], "an advance reads every earlier checkpoint again"
    assert refs[-1] == ContentObjectRef.model_validate(killed["train_entry"])
    assert read_train_job(store, job_id) == held


@pytest.mark.real_process("A real Train worker publishes the checkpoints whose collection is counted.")
def test_collecting_one_added_checkpoint_reads_no_held_checkpoint(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, _ = saved_chain(folders, updates=62, every=2)
    (item,) = JobService(host, new_application_registry_bundle()).admit_plan(
        folders, reviewed, run_keys=(train,), token="held-count",
    ).items
    job_id = item.job_id
    assert job_id is not None
    row = wait_until(lambda: (found if (found := job_row(host, job_id)) and found["outcome"] is not None else None))
    assert row["state"] == "succeeded", row["outcome"]
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    entry = read_train_job(store, job_id)
    assert len(entry.checkpoints) > 31
    name = f"jobs/{job_id}"
    trees = Counter()
    get_tree = ImmutableArtifactBlobProvider.get_tree

    def counting(self, tree_ref):
        trees[tree_ref.descriptor.sha256] += 1
        return get_tree(self, tree_ref)

    def collect(held_count):
        held = entry.model_copy(update={"checkpoints": entry.checkpoints[:held_count]})
        source = entry.model_copy(update={"checkpoints": entry.checkpoints[:held_count + 1]})
        store.store_object(held._canonical_bytes())
        ref = store.store_object(source._canonical_bytes())
        assert store.compare_and_swap_ref(
            name, expected=store.read_ref(name), replacement=_closure(store, ref, source).model_dump(mode="json"),
        )
        selection = store_sync._TrainSource(attempt=job_id, request_id=entry.request.id, held=held.object_ref)
        trees.clear()
        with monkeypatch.context() as counted, store._exclusive_lock(create=False):
            counted.setattr(ImmutableArtifactBlobProvider, "get_tree", counting)
            store_sync._inventory(store, selection)
        return sum(trees.values())

    assert collect(3) == collect(30), "collecting a checkpoint reads the held checkpoints again"
