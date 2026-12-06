"""A Train attempt's Store entry advances with each checkpoint its worker publishes."""

from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import signal

import pytest

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.host.job_completion import training_binding_path
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.train_job import advance_train_job, read_train_job
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.hang import HANG_SECONDS
from tests.support.host import private_host as host_fixture, wait_until
from tests.test_canonical_train_admission import _saved_chain

host = host_fixture

_GATE = """
import os
from pathlib import Path
from time import monotonic, sleep
from feedbax.host.training_worker import _Events

append = _Events.append

def held_after_publication(self, kind, data, *, sync=False):
    append(self, kind, data, sync=sync)
    if kind == "publication":
        root = Path(os.environ["ENTRY_GATE_ROOT"])
        completed = data["checkpoint_product"]["checkpoint"]["completed_updates"]
        (root / f"published-{completed}").write_text(str(os.getpid()))
        deadline = monotonic() + HANG_SECONDS
        while not (root / f"release-{completed}").exists():
            if monotonic() > deadline:
                raise TimeoutError(f"checkpoint {completed} was not released")
            sleep(.002)

_Events.append = held_after_publication
"""


@pytest.mark.round("A real Train worker publishes checkpoints to its Host, and is killed with signal 9.")
def test_entry_names_every_publication_and_outlives_a_killed_worker(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects")
    reviewed, train, _ = _saved_chain(folders)
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    jobs = JobService(host, new_application_registry_bundle())
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "entry_gate.py").write_text(f"HANG_SECONDS = {HANG_SECONDS}\n" + _GATE)
    worker = jobs._training_worker
    jobs._training_worker = replace(
        worker,
        env=worker.env | {"ENTRY_GATE_ROOT": str(gate), "PYTHONPATH": f"{gate}:{Path.cwd()}"},
        preload=(*worker.preload, "entry_gate"),
    )
    assert store.store_id
    entries = Path(store.root) / "refs" / "jobs"
    entries.mkdir(parents=True, exist_ok=True)
    entries.chmod(0o500)
    try:
        (item,) = jobs.admit_plan(folders, reviewed, run_keys=(train,), token="entry-advances").items
        assert item.disposition == "admitted", item.reason
        job_id = item.job_id

        def row():
            (current,) = host.jobs(job_id=job_id)
            return current

        published = []

        def publication(completed):
            wait_until(lambda: (gate / f"published-{completed}").exists())
            current = wait_until(
                lambda: (current := row())["checkpoint"]
                and current["checkpoint"]["completed_updates"] == completed and current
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
    (gate / "release-0").touch()

    retried = publication(16)
    assert retried["state"] == "running" and retried["train_entry_error"] is None
    assert entry_of(retried) == published
    (gate / "release-16").touch()

    third = publication(32)
    assert entry_of(third) == published
    os.kill(int((gate / "published-32").read_text()), signal.SIGKILL)
    killed = wait_until(lambda: (current := row())["outcome"] is not None and current)
    assert killed["state"] == "interrupted", killed["outcome"]
    assert killed["train_entry"] == third["train_entry"]
    assert entry_of(killed) == published

    held = read_train_job(store, job_id)
    assert held.binding.model_dump(mode="json") in store.read_ref(f"jobs/{job_id}")["roots"]
    assert store.get_object(held.binding) == training_binding_path(Path(store.root), job_id).read_bytes()
    name = f"jobs/{job_id}"
    assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=None)
    reads = []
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
            ref = advance_train_job(store, held.model_copy(update={"checkpoints": held.checkpoints[:count]}))
            reads.append(dict(calls))
    assert reads[2] and reads[1] == reads[2], "an advance reads every earlier checkpoint again"
    assert ref == ContentObjectRef.model_validate(killed["train_entry"])
    assert read_train_job(store, job_id) == held
