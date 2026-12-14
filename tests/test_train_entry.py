"""A Train attempt's Store entry advances with each checkpoint its worker publishes."""

from collections import Counter
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal

import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.host.job_completion import training_binding_path
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence import store_sync
from feedbax.persistence.receipt_content import tree_objects
from feedbax.persistence.train_job import (
    _named, advance_train_job, attempt_checkpoints, attempt_publications, collect_train_job, held_train_tip,
    publications, read_named_train_job, read_train_job,
)
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, resume, wait_until
from tests.support.publication_gate import publication_gate
from tests.support.canonical_train_admission import saved_chain
from tests.support.application_registry import application_registries, new_application_registry_bundle


@pytest.mark.real_process("A real Train worker publishes checkpoints to its Host, and is killed with signal 9.")
def test_entry_names_every_publication_and_outlives_a_killed_worker(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, _ = saved_chain(folders, updates=64, every=16)
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    jobs = JobService(private_host, new_application_registry_bundle())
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
            (current,) = private_host.jobs(job_id=job_id)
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
            job = read_train_job(store, job_id, expected=ref)
            return [checkpoint.pointer.model_dump(mode="json") for checkpoint in attempt_checkpoints(store, job)]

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
    assert held.ref == ContentObjectRef.model_validate(killed["train_entry"])
    assert store.get_object(held.binding) == training_binding_path(Path(store.root), job_id).read_bytes()


def _run(host, folders, reviewed, key, token) -> str:
    (item,) = JobService(host, new_application_registry_bundle()).admit_plan(
        folders, reviewed, run_keys=(key,), token=token,
    ).items
    assert item.job_id is not None, item.reason
    row = wait_until(lambda: (found if (found := job_row(host, item.job_id)) and found["outcome"] is not None else None))
    assert row["state"] == "succeeded", row["outcome"]
    return item.job_id


@pytest.mark.real_process("A real Train worker publishes the checkpoints whose publication is counted.")
def test_a_publication_costs_the_same_however_many_the_store_holds(private_host, tmp_path, monkeypatch):
    """Caught: publishing one checkpoint writes or reads in proportion to the checkpoints its attempt already holds,
    or to the other attempts in the Store."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, child = saved_chain(folders, updates=202, every=2)
    job_id = _run(private_host, folders, reviewed, train, "publication-count")
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    newest = read_named_train_job(store, job_id)
    assert newest is not None
    chain = list(publications(store, newest.ref))[::-1]
    assert len(chain) > 101
    name = f"jobs/{job_id}"
    calls: Counter = Counter()

    def counted(method):
        original = getattr(ImmutableArtifactBlobProvider, method)

        def counting(self, *args, **kwargs):
            calls[method] += 1
            if method == "store_object":
                data = args[0]
                calls["bytes"] += len(data) if isinstance(data, bytes) else sum(len(chunk) for chunk in data)
            if method == "compare_and_swap_ref":
                calls["bytes"] += len(json.dumps(kwargs["replacement"]))
            return original(self, *args, **kwargs)

        return counting

    def publish(held: int) -> dict:
        """Publish the checkpoint after the first ``held``, as the Host does: read the newest, then advance."""
        assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=_named(chain[held - 1].ref))
        calls.clear()
        with monkeypatch.context() as patched:
            for method in ("get_object", "get_tree", "verify_object", "read_ref", "store_object", "compare_and_swap_ref"):
                patched.setattr(ImmutableArtifactBlobProvider, method, counted(method))
            current = read_named_train_job(store, job_id)
            assert current is not None
            assert advance_train_job(store, current, (chain[held].recovery,)) == chain[held].ref
        return dict(calls)

    few, many = publish(10), publish(100)
    digits = len(str(chain[100].recovery.pointer.completed_updates)) - len(str(chain[10].recovery.pointer.completed_updates))
    assert few["store_object"] == many["store_object"] == 1, (few, many)
    assert many["bytes"] - few["bytes"] == digits, (few, many)
    assert {**few, "bytes": 0} == {**many, "bytes": 0}, (few, many)
    assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=_named(newest.ref))
    _run(private_host, folders, folders.read_plan("saved-chain", revision=None), child, "other-attempt")
    folders.close()
    assert publish(10) == few, "a publication reads the other attempts in the Store"


@pytest.mark.real_process("A real Train worker publishes the checkpoints whose collection is counted.")
def test_collecting_one_added_checkpoint_reads_no_held_checkpoint(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, _ = saved_chain(folders, updates=62, every=2)
    (item,) = JobService(private_host, new_application_registry_bundle()).admit_plan(
        folders, reviewed, run_keys=(train,), token="held-count",
    ).items
    job_id = item.job_id
    assert job_id is not None
    row = wait_until(lambda: (found if (found := job_row(private_host, job_id)) and found["outcome"] is not None else None))
    assert row["state"] == "succeeded", row["outcome"]
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    newest = read_named_train_job(store, job_id)
    assert newest is not None
    chain = list(publications(store, newest.ref))[::-1]
    assert len(chain) > 31
    name = f"jobs/{job_id}"
    trees = Counter()
    get_tree = ImmutableArtifactBlobProvider.get_tree

    def counting(self, tree_ref):
        trees[tree_ref.descriptor.sha256] += 1
        return get_tree(self, tree_ref)

    def collect(held_count):
        assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=_named(chain[held_count].ref))
        selection = store_sync._TrainSource(attempt=job_id, request_id=newest.request.id, held=chain[held_count - 1].ref)
        trees.clear()
        with monkeypatch.context() as counted, store._exclusive_lock(create=False):
            counted.setattr(ImmutableArtifactBlobProvider, "get_tree", counting)
            store_sync._inventory(store, selection)
        return sum(trees.values())

    assert collect(3) == collect(30), "collecting a checkpoint reads the held checkpoints again"


@dataclass(frozen=True)
class _Machine:
    """A machine's Store whose transfer operations run in this process, so that what they read is counted."""

    root: PurePosixPath

    @property
    def connection(self) -> "_Machine":
        return self

    def call(self, operation: str, request) -> bytes:
        return store_sync._serve(operation, Path(self.root), request.model_dump_json().encode())

    def copy_objects(self, source, destination, objects, *, pull: bool) -> None:
        assert not pull
        for ref in objects:
            target = Path(destination) / content_object_relative_path(ref.sha256)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(source) / content_object_relative_path(ref.sha256), target)


_COUNTED = (
    "get_object", "get_tree", "verify_object", "verify_observed_object", "read_ref", "store_object",
    "compare_and_swap_ref", "_clone_object_from", "_store_file", "holds",
)


def _digests(value) -> tuple[str, ...]:
    if isinstance(value, ContentObjectRef):
        return (value.sha256,)
    if isinstance(value, ContentTreeRef):
        return (value.descriptor.sha256,)
    return ()


@pytest.mark.real_process("Real Train workers publish a stopped attempt and its continuation, whose transfers are counted.")
def test_collecting_or_delivering_one_publication_reads_no_earlier_one(private_host, tmp_path, monkeypatch):
    """Caught: collecting a Train attempt's next checkpoint into this Mac, or delivering it to a machine, reads,
    verifies or sends what a checkpoint before the destination's newest holds, so that it costs in proportion to what
    the destination holds, including the attempt a continuation resumed from; or reads more refs with another attempt
    in the Stores; or a continuation taken by a Store that holds nothing of its lineage cannot be read there; or
    collecting a fresh attempt of the request reads the unrelated attempt the destination holds as its progress."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    jobs = JobService(private_host, new_application_registry_bundle())
    try:
        reviewed, train, child = saved_chain(folders, updates=62, every=2)
        (item,) = jobs.admit_plan(folders, reviewed, run_keys=(train,), token="stopped", until=50).items
        stopped = item.job_id
        assert stopped is not None, item.reason
        _ended(private_host, stopped, "stopped")
        continued = resume(jobs, reviewed, stopped, "continued").job_id
        _ended(private_host, continued, "succeeded")
        other = _run(private_host, folders, reviewed, child, "other-attempt")
        (item,) = jobs.admit_plan(folders, reviewed, run_keys=(train,), token="fresh", again=(train,), until=6).items
        fresh = item.job_id
        assert fresh is not None, item.reason
        _ended(private_host, fresh, "stopped")
    finally:
        folders.close()
    source = ImmutableArtifactBlobProvider(reviewed.store_path)
    tip = read_named_train_job(source, continued)
    assert tip is not None
    lineage = list(publications(source, tip.ref))[::-1]
    first = next(index for index, job in enumerate(lineage) if job.attempt == continued)
    assert first > 21
    request = tip.request.id

    def own(job) -> set[str]:
        """What one publication names that no other need share: itself, its Model's files and its validity files."""
        trees = (job.recovery.content.tree, *((job.recovery.validity,) if job.recovery.validity else ()))
        return {job.ref.sha256, *(tree.descriptor.sha256 for tree in trees), *(
            ref.sha256 for tree in trees for ref in tree_objects(source, tree)
        )}

    owned = [own(job) for job in lineage]

    def at(index: int) -> None:
        """Name publication ``index`` of the lineage as its attempt's newest in the source."""
        name = f"jobs/{lineage[index].attempt}"
        assert source.compare_and_swap_ref(name, expected=source.read_ref(name), replacement=_named(lineage[index].ref))

    def counted(transfer, index: int) -> tuple[int, set[str]]:
        """Transfer publication ``index``, recording the refs it reads and what it reads, verifies or sends of the
        publications before ``index - 1``, which the destination holds."""
        at(index)
        refs, touched = Counter(), set()

        def recording(method):
            original = getattr(ImmutableArtifactBlobProvider, method)

            def record(self, *args, **kwargs):
                if method == "read_ref":
                    refs[args[0]] += 1
                touched.update(digest for value in (*args, *kwargs.values()) for digest in _digests(value))
                return original(self, *args, **kwargs)

            return record

        with monkeypatch.context() as patched:
            for method in _COUNTED:
                patched.setattr(ImmutableArtifactBlobProvider, method, recording(method))
            transfer(lineage[index])
        return sum(refs.values()), touched & (set().union(*owned[:index - 1]) - set().union(*owned[index - 1:]))

    def collection(destination: Path):
        store = ImmutableArtifactBlobProvider(destination)
        return lambda job: collect_train_job(source, store, attempt=job.attempt, request_id=request)

    def delivery(destination: Path):
        machine = _Machine(PurePosixPath(destination))
        return lambda job: store_sync.deliver_train_job(source, machine, job.ref, attempt=job.attempt, request_id=request)

    for transfer in (collection, delivery):
        label = transfer.__name__
        reads = {}
        for held in (3, 20, first):
            destination = transfer(tmp_path / f"{label}-{held}")
            at(held - 1)
            destination(lineage[held - 1])
            count, earlier = counted(destination, held)
            assert not earlier, f"{label} after {held} touched {len(earlier)} objects of earlier checkpoints"
            reads[held] = count
        assert reads[3] == reads[20], (label, reads)
        held_other = tmp_path / f"{label}-other"
        (_collect if transfer is collection else _deliver)(source, held_other, other)
        at(2)
        transfer(held_other)(lineage[2])
        assert counted(transfer(held_other), 3)[0] == reads[3], f"{label} reads the other attempt"

        bare = tmp_path / f"{label}-bare"
        at(first - 1)
        at(len(lineage) - 1)
        transfer(bare)(lineage[-1])
        held = ImmutableArtifactBlobProvider(bare)
        assert [job.ref for job in publications(held, tip.ref)][::-1] == [job.ref for job in lineage]
        assert held.read_ref(f"jobs/{stopped}") == _named(lineage[first - 1].ref), "the resumed attempt is named"

    newest_fresh = read_named_train_job(source, fresh)
    assert newest_fresh is not None and newest_fresh.request.id == request
    assert list(attempt_publications(source, newest_fresh.ref))[-1].previous is None, "a fresh attempt resumes nothing"
    fresh_reads = {}
    calls: Counter = Counter()

    def tallying(method):
        original = getattr(ImmutableArtifactBlobProvider, method)

        def tally(self, *args, **kwargs):
            calls[method] += 1
            return original(self, *args, **kwargs)

        return tally

    for held in (3, 20):
        destination = ImmutableArtifactBlobProvider(tmp_path / f"fresh-{held}")
        at(held - 1)
        collect_train_job(source, destination, attempt=stopped, request_id=request)
        assert held_train_tip(destination, request) == lineage[held - 1].ref
        calls.clear()
        with monkeypatch.context() as patched:
            for method in _COUNTED:
                patched.setattr(ImmutableArtifactBlobProvider, method, tallying(method))
            collect_train_job(source, destination, attempt=fresh, request_id=request)
        assert held_train_tip(destination, request) == newest_fresh.ref, "the fresh attempt is the request's progress"
        fresh_reads[held] = dict(calls)
    assert fresh_reads[3] == fresh_reads[20], f"collecting a fresh attempt reads the held attempt: {fresh_reads}"


def _ended(host, job_id: str, state: str) -> None:
    row = wait_until(lambda: (found if (found := job_row(host, job_id)) and found["outcome"] is not None else None))
    assert row["state"] == state, row["outcome"]


def _collect(source: ImmutableArtifactBlobProvider, destination: Path, attempt: str) -> None:
    job = read_named_train_job(source, attempt)
    assert job is not None
    collect_train_job(source, ImmutableArtifactBlobProvider(destination), attempt=attempt, request_id=job.request.id)


def _deliver(source: ImmutableArtifactBlobProvider, destination: Path, attempt: str) -> None:
    job = read_named_train_job(source, attempt)
    assert job is not None
    store_sync.deliver_train_job(
        source, _Machine(PurePosixPath(destination)), job.ref, attempt=attempt, request_id=job.request.id,
    )


@pytest.mark.real_process("A real Train worker publishes the checkpoints whose summary, collection and retirement are counted.")
def test_the_record_collection_and_retirement_of_a_publication_cost_what_it_adds(private_host, tmp_path, monkeypatch):
    """Caught: once the record has seen an attempt's chain, summarising its next publication writes the record, or a
    collection or retirement plan reads the Store, in proportion to the publications the chain already holds; or the
    chain's objects are not held."""
    from feedbax.persistence import liveness, receipt_summaries
    from feedbax.persistence.liveness import plan_collection
    from feedbax.persistence.receipt_summaries import ReceiptSummaries
    from feedbax.persistence.retirement import plan_retirement, select_attempts

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, _ = saved_chain(folders, updates=202, every=2)
    job_id = _run(private_host, folders, reviewed, train, "record-count")
    folders.close()
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    newest = read_named_train_job(store, job_id)
    assert newest is not None
    chain = list(publications(store, newest.ref))[::-1]
    assert len(chain) > 101
    name = f"jobs/{job_id}"
    reads: Counter = Counter()

    def counted(owner, method):
        original = getattr(owner, method)

        def counting(*args, **kwargs):
            reads[method] += 1
            return original(*args, **kwargs)

        return counting

    def advance(held: int) -> tuple[int, dict, set[str]]:
        """Show the record the chain to ``held`` publications by a collection plan, then publish one more and plan a
        collection and the attempt's retirement: the record's writes for it, the Store reads of all three, and what
        the plan holds."""
        assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=_named(chain[held - 1].ref))
        summaries = ReceiptSummaries(None)
        plan_collection(store, stated=None, summaries=summaries)
        assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=_named(chain[held].ref))
        reads.clear()
        with monkeypatch.context() as patched:
            for method in ("get_object", "get_tree", "verify_object", "read_ref"):
                patched.setattr(ImmutableArtifactBlobProvider, method, counted(ImmutableArtifactBlobProvider, method))
            for module in (liveness, receipt_summaries):
                patched.setattr(module, "_read_store_document", counted(module, "_read_store_document"))
            before = summaries._db.total_changes
            summaries.sync(store)
            writes = summaries._db.total_changes - before
            plan = plan_collection(store, stated=None, summaries=summaries)
            plan_retirement(store, select_attempts(store, attempts=(job_id,), selectors=(job_id,), summaries=summaries),
                            summaries=summaries)
        unheld = {ref.sha256 for ref in (*plan.unreferenced, *plan.young)}
        return writes, dict(reads), unheld

    few, many = advance(10), advance(100)
    assert few[0] == many[0], (few[0], many[0])
    assert few[1] == many[1], (few[1], many[1])
    assert not {job.ref.sha256 for job in chain[:101]} & many[2], "a publication of the chain is not held"
