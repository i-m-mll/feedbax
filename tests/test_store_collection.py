"""The collection plan of a Store written by the real writers, read at supplied times."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
import json
import os
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentRetentionTarget, ContentTreeRef
from feedbax.contracts.effective_success import CheckpointPublicationSource, Product, RequestObject
from feedbax.contracts.store_closure import read_store_closure_ref
from feedbax.contracts.store_collection import COLLECTION_PLANS
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.project import RootDocument
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE
from feedbax.dataset import Dataset, Variable
from feedbax.jobs import JobService, held_activity
from feedbax.contracts.jobs import JobStatus
import feedbax.project_folder
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.trash import InTrash
from feedbax.persistence.collection import (
    Applied, RetirementRefused, apply_collection, keep_plan, read_plan, removals, restore,
)
from feedbax.persistence.committed import CommittedResults, run_ref_name
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.persistence.evidence import release_staged, stage_outputs
from feedbax.persistence.outputs import _publication
from feedbax.persistence.train_job import publications, read_named_train_job
from feedbax.persistence.checkpoint_publication import read_retained_checkpoint
from feedbax.persistence.canonical_train import train_attempt_path
from feedbax.persistence.method_checkpoint import read_method_checkpoint_manifest
from feedbax.contracts.manifest import canonical_manifest_path, load_manifest_bytes, training_run_manifest_id
from feedbax.result_accounts import EvaluationDetail, ResultView
from feedbax.persistence.liveness import (
    CollectionPlan, Days, DocumentRoot, HoldingJob, Refusal, list_objects, plan_collection, stated_requests,
)
from feedbax.persistence.store_check import check_store
from feedbax.persistence.store_refs import read_ref_file, ref_files
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence import collection, retirement
from feedbax.persistence.retirement import (
    Released, RetirementPlan, Selection, apply_retirement, commit, plan_release, plan_retirement, select_attempts,
)
from feedbax.persistence.store_sync import collect_success
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
import feedbax.result_accounts as result_accounts
from scripts.proofs.effective_binding_witness import report_request
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.hang import HANG_SECONDS
from tests.support.commands import backend, command
from tests.support.host import ended, job_row, resume, run_rows, token
from feedbax.contracts.refusal import ObjectInTrash, Place, Refused
from tests.support.project_analyze_plan import FIXTURES, _project
from tests.support.saved_project import save_project


@dataclass(frozen=True)
class Written:
    store: ImmutableArtifactBlobProvider
    stated: frozenset[str]
    """The requests the final revision of the project states."""
    reader: str
    """An unstated attempt of the first revision's Analyze, which reads the first Evaluate result."""
    with_reader: frozenset[str]
    """The final revision's requests and the reader's."""
    attempts: dict[str, str]
    """By name: first-evaluate, stopped-train, base-train, and resumed-from and resumed, a Train attempt stopped with a
    checkpoint and the attempt that resumed it."""
    analyzed: frozenset[str]
    """The attempts of the first revision's Analyze: the edit leaves two unstated and the edited run supersedes one."""
    staged: str
    """An object a light job stored and staged before it was stopped."""
    request: RequestObject
    """A request object stored two days ago, which a queued job names."""
    loaded: str
    """An object only a Loaded Model names."""
    publication: CheckpointPublicationSource
    """An intermediate checkpoint of the base Train result, whose step was edited after it ran."""
    day0: datetime
    folders: ProjectFolderService
    project: object
    """The final revision of the project ``p``."""


def _run(jobs: JobService, folders: ProjectFolderService, name: str, step: str, label: str) -> dict[str, str]:
    """Run the row of ``step`` again; its jobs' requests, by job."""
    plan = folders.read_plan(name, revision=None)
    row = next(row for row in plan.plan.rows if row.key.step == step)
    return {job["id"]: job["request"] for job in run_rows(jobs, folders, plan, (row.key,), name=label, again=(row.key,))}


def _aged(store: ImmutableArtifactBlobProvider, digest: str, days: float) -> None:
    path = store.root / "artifacts" / "sha256" / digest[:2] / digest
    moment = (datetime.now(UTC) - timedelta(days=days)).timestamp()
    os.utime(path, (moment, moment))


@pytest.fixture(scope="module")
def written(module_inline_host, tmp_path_factory) -> Written:
    host = module_inline_host
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    root = tmp_path_factory.mktemp("collection")
    results = root / "results"
    folders = ProjectFolderService(root / "projects", application_registries())
    jobs = JobService(host, new_application_registry_bundle())
    store = ImmutableArtifactBlobProvider(results)
    attempts: dict[str, str] = {}

    base = _project()
    base.steps["train"].base.inline["training_config"]["n_batches"] = 3  # type: ignore[union-attr]
    save_project(folders.root / "base", base, store=str(results))
    plan = folders.read_plan("base", revision=None)
    key = next(row.key for row in plan.plan.rows if row.key.step == "train")
    (stopped,) = jobs.admit_plan(folders, plan, run_keys=(key,), token=token("until"), until=1).items
    assert ended(host, stopped.job_id)["state"] == "stopped"
    attempts["stopped-train"] = stopped.job_id
    (attempts["base-train"],) = _run(jobs, folders, "base", "train", "base")
    edited_base = _project()
    edited_base.steps["train"].base.inline["training_config"]["n_batches"] = 4  # type: ignore[union-attr]
    save_project(folders.root / "base", edited_base, store=str(results))
    newest = read_named_train_job(store, attempts["base-train"])
    assert newest is not None
    (*later, first) = publications(store, newest.ref)
    assert later
    _, publication = _publication(store, first)

    resumed = _project()
    resumed.steps["train"].base.inline["training_config"]["n_batches"] = 5  # type: ignore[union-attr]
    save_project(folders.root / "r", resumed, store=str(results))
    plan = folders.read_plan("r", revision=None)
    key = next(row.key for row in plan.plan.rows if row.key.step == "train")
    (earlier,) = jobs.admit_plan(folders, plan, run_keys=(key,), token=token("resumed-from"), until=1).items
    assert ended(host, earlier.job_id)["state"] == "stopped"
    later = resume(jobs, plan, earlier.job_id, token("resume")).job_id
    assert ended(host, later)["state"] == "succeeded"
    attempts["resumed-from"], attempts["resumed"] = earlier.job_id, later
    resumed_stated = stated_requests(folders.read_plan("r", revision=None).plan)
    assert resumed_stated is not None

    project = _project()
    save_project(folders.root / "p", project, store=str(results))
    _run(jobs, folders, "p", "train", "train")
    (attempts["first-evaluate"],) = _run(jobs, folders, "p", "baseline", "evaluate")
    first = _run(jobs, folders, "p", "analyze", "analyze")
    _run(jobs, folders, "p", "baseline", "rerun")
    payload = json.loads((FIXTURES / "velocity-analysis.json").read_bytes()) | {"inputs": {"states": {"kind": "dataset"}}}
    payload["operations"]["summarize"]["params"]["ddof"] = 0
    edited = project.documents["velocity-analysis"]
    project.documents["velocity-analysis"] = RootDocument.model_validate(
        {"label": edited.label, "schema": edited.schema_id, "payload": payload},
    )
    save_project(folders.root / "p", project, store=str(results))
    _run(jobs, folders, "p", "analyze", "edited")
    stated = stated_requests(folders.read_plan("p", revision=None).plan)
    assert stated is not None
    stated |= resumed_stated
    reader = next(attempt for attempt, request in first.items() if request not in stated and request.startswith("analyze:"))

    output = store.store_object(b"staged by a stopped light job")
    stage_outputs(store, "stopped-light", output)
    release_staged(store, "stopped-light")
    request = store_request(store, encode_request(report_request("queued reader"), {}))
    _aged(store, request.object.sha256, 2)
    loaded = store.store_object(b"weights only a Loaded Model names")
    _aged(store, loaded.sha256, 30)
    return Written(
        store, stated, reader, stated | {SuccessView(store).read_attempt(reader).receipt.request.id}, attempts,
        frozenset(first), output.sha256, request, loaded.sha256, publication, datetime.now(UTC), folders, project,
    )


def _queued(written: Written) -> tuple[JobBinding, ...]:
    """A queued Report that reads a request object, and a queued Evaluate that reads the intermediate checkpoint."""
    publication = written.publication
    return (
        JobBinding(job="queued", request="report:queued", state="queued", requests=(written.request,)),
        JobBinding(
            job="reader", request="evaluate:reader", state="queued",
            objects=(publication.transaction, publication.train_binding), publications=(publication,),
        ),
    )


def _plan(written: Written, summaries: ReceiptSummaries, days: float, *, stated=None, keep=Days(14), queued=True,
          bindings: tuple[JobBinding, ...] | None = None) -> CollectionPlan:
    return plan_collection(
        written.store, stated=written.stated if stated is None else stated, documents=(_loaded(written),),
        bindings=(_queued(written) if queued else ()) if bindings is None else bindings, keep=keep,
        now=written.day0 + timedelta(days=days), summaries=summaries,
    )


def _loaded(written: Written) -> DocumentRoot:
    size = (written.store.root / "artifacts" / "sha256" / written.loaded[:2] / written.loaded).stat().st_size
    return DocumentRoot("document:loaded", (ContentRetentionTarget(
        ref_kind="object", object=ContentObjectRef((written.loaded, size)),
    ),))


def _attempts(items) -> set[str]:
    return {item.attempt for item in items}


def test_past_results_are_due_after_the_keep_period_and_trains_never(written):
    """Caught: a result still stated, a side run's or one a Train made, taken as due; a superseded or unstated one
    never becoming due; a staged object of a stopped job held for good; a queued job's input or a Loaded Model's
    bytes listed as unreferenced."""
    attempts = written.attempts
    summaries = ReceiptSummaries(None)
    day0 = _plan(written, summaries, 0)
    assert day0.due == () and day0.unreferenced == () and written.staged in {ref.sha256 for ref in day0.young}
    assert day0.gaps == (), day0.gaps
    expected = {attempts["first-evaluate"], *written.analyzed}
    assert _attempts(day0.waiting) == expected

    day15 = _plan(written, summaries, 15)
    assert _attempts(day15.due) == expected and day15.waiting == ()
    assert {item.why for item in day15.due if item.attempt == attempts["first-evaluate"]} == {"superseded"}
    assert "unstated" in {item.why for item in day15.due if item.attempt in written.analyzed}
    assert all(item.size > 0 for item in day15.due)
    assert _attempts(day15.trains) == {attempts["base-train"]} and all(item.size > 0 for item in day15.trains)
    assert {entry.attempt for entry in day15.train_entries} == {attempts["stopped-train"]}
    unreferenced = {ref.sha256 for ref in day15.unreferenced}
    assert written.staged in unreferenced
    assert not {written.request.object.sha256, written.loaded} & unreferenced
    assert written.request.object.sha256 in {ref.sha256 for ref in _plan(written, summaries, 15, queued=False).unreferenced}
    assert day15.id != day0.id

    assert _attempts(_plan(written, ReceiptSummaries(None), 0, keep=Days(0)).due) == expected
    assert _attempts(_plan(written, summaries, 400, keep=Days(0)).trains) == {attempts["base-train"]}


def test_a_due_result_that_a_result_not_yet_due_reads_stays(written):
    """Caught: the reader of a superseded result, unstated later than it, not counted as a root, so the result it
    reads is removed while the reader is still kept."""
    attempts = written.attempts
    summaries = ReceiptSummaries(None)
    _plan(written, summaries, 0, stated=written.with_reader)
    _plan(written, summaries, 10)
    day15 = _plan(written, summaries, 15)
    waiting = {item.attempt: item for item in day15.waiting}
    assert not waiting[written.reader].read_by_waiting
    assert waiting[written.reader].due_at == written.day0 + timedelta(days=24)
    assert waiting[attempts["first-evaluate"]].read_by_waiting
    held = {attempt for attempt, item in waiting.items() if item.read_by_waiting}
    assert _attempts(day15.due) | held == {attempts["first-evaluate"], *written.analyzed} - {written.reader}
    assert not _attempts(day15.due) & held


def test_a_past_result_only_a_stopped_job_holds_waits_with_that_job(written):
    """Caught: a result whose request is no longer stated, held only by a stopped job that reads it, left out of the
    plan, so the owner sees neither what it holds nor which job to dismiss to release it."""
    reader = CommittedResults(written.store).attempt_ref(written.reader)
    assert reader is not None
    bindings = (JobBinding(job="stopped", request="analyze:stopped", state="failed", receipts=(reader,)),)
    summaries = ReceiptSummaries(None)
    unheld = {item.attempt: item.size for item in _plan(written, summaries, 0).waiting}
    plan = _plan(written, summaries, 15, bindings=bindings)
    waiting = {item.attempt: item for item in plan.waiting}
    assert written.reader not in _attempts(plan.due)
    held = waiting[written.reader]
    assert (held.why, held.held_by) == ("unstated", (HoldingJob("stopped", None, "failed"),))
    assert held.size == unheld[written.reader] > 0


def test_an_unknown_stated_set_finds_no_result_unstated(written):
    """Caught: with a step that does not compile, every result of a request it would state taken as unstated."""
    summaries = ReceiptSummaries(None)
    _plan(written, summaries, 0, stated=frozenset())
    plan = _plan(written, summaries, 30, stated=frozenset())
    assert written.reader in _attempts(plan.due)
    unknown = plan_collection(written.store, stated=None, now=written.day0 + timedelta(days=30))
    assert written.reader not in _attempts((*unknown.due, *unknown.waiting))
    assert [gap.blocks for gap in unknown.gaps] == ["unstated"]


def test_a_checkpoint_a_queued_job_reads_stays_with_its_ref(written):
    """Caught: a queued Evaluate's checkpoint, of a Train result its project no longer states, left to collection or
    retired with that result; or a checkpoint no ref names taken as held, so its objects pass for unreferenced."""
    store = written.store
    checkpoint = f"checkpoints/{written.publication.pointer.run_id}/{written.publication.pointer.transaction_id}"
    held: set[str] = set()
    for root in read_store_closure_ref(store.read_ref(checkpoint)).roots:
        trees = ReceiptSummaries(None).tree(store, root) if isinstance(root, ContentTreeRef) else (root,)
        held.update(ref.sha256 for ref in trees)
    plan = _plan(written, ReceiptSummaries(None), 400, keep=Days(0))
    assert written.attempts["base-train"] in _attempts(plan.trains)
    assert written.publication.transaction.sha256 in held
    assert not held & {ref.sha256 for ref in (*plan.unreferenced, *plan.young)}

    selection = select_attempts(store, attempts=[written.attempts["base-train"]], selectors=("test",))
    refused = plan_retirement(store, selection, bindings=_queued(written)).refusals
    assert [refusal.subject for refusal in refused] == ["job:reader"], refused
    assert not plan_retirement(store, selection).refusals

    unnamed = written.publication.model_copy(update={
        "pointer": written.publication.pointer.model_copy(update={"transaction_id": "tx-unnamed", "manifest_sha256": "0" * 64}),
        "transaction": ContentObjectRef(("0" * 64, 1)),
    })
    gap = _plan(written, ReceiptSummaries(None), 15, bindings=(
        JobBinding(job="lost", request="evaluate:lost", state="queued", publications=(unnamed,)),
    ))
    assert [(item.subject, item.blocks) for item in gap.gaps] == [("job lost", "unreferenced")]
    assert gap.unreferenced == ()


def _dataset(gain: float) -> Dataset:
    return Dataset.from_arrays({"gain": Variable(np.full((2, 3), gain), ("trial", "state"))})


def _result(store: ImmutableArtifactBlobProvider, title: str, attempt: str, gain: float) -> None:
    ref = publish_dataset(store, _dataset(gain))
    product = Product(
        name="output", content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": ref.descriptor_sha256},
    )
    request = store_request(store, encode_request(report_request(title), {}))
    SuccessView(store).publish(request, attempt=attempt, products={"output": (product,)})


def _counts(tmp_path: Path, monkeypatch, results: int, collections: int) -> tuple[int, int, int]:
    """Receipts the record has that planning after one rerun opens, its object `stat`s, and its candidates."""
    store = ImmutableArtifactBlobProvider(tmp_path / f"store-{results}-{collections}")
    for index in range(results):
        _result(store, f"result-{index}", f"result-{index:04}", float(index))
    for index in range(collections):
        _result(store, f"retired-{index}", f"retired-{index:02}", 1e6 + index)
        planned = plan_retirement(store, select_attempts(store, attempts=[f"retired-{index:02}"], selectors=("test",)))
        apply_retirement(planned, planned.plan.id, reason="history", source="test", keep_removed=Days(14))
    summaries = ReceiptSummaries(tmp_path / f"cache-{results}-{collections}")
    plan_collection(store, stated=None, summaries=summaries)
    _result(store, "result-0", "rerun-0000", -1.0)
    store.store_object(b"named by nothing")

    objects = store.root / "artifacts" / "sha256"
    committed = CommittedResults(store).attempt_refs()
    receipts = {ref.sha256 for attempt, ref in committed.items() if attempt != "rerun-0000"}
    opened: Counter[str] = Counter()
    original_object = ImmutableArtifactBlobProvider.get_object
    original = {name: getattr(os, name) for name in ("stat", "lstat")}

    def get_object(self, ref):
        if getattr(ref, "sha256", ref) in receipts:
            opened["receipts"] += 1
        return original_object(self, ref)

    def counted(name):
        def call(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)) and Path(path).is_relative_to(objects):
                opened["stats"] += 1
            return original[name](path, *args, **kwargs)
        return call

    monkeypatch.setattr(ImmutableArtifactBlobProvider, "get_object", get_object)
    for name in original:
        monkeypatch.setattr(os, name, counted(name))
    try:
        plan = plan_collection(
            store, stated=None, trash=removals(store), summaries=summaries, now=datetime.now(UTC) + timedelta(days=30),
        )
    finally:
        monkeypatch.undo()
    candidates = len(plan.unreferenced) + len(plan.young)
    return opened["receipts"], opened["stats"], candidates


@pytest.mark.parametrize("collections", [0, 5])
def test_planning_after_a_rerun_opens_only_the_new_receipt_and_stats_only_candidates(tmp_path, monkeypatch, collections):
    """Caught: a plan that opens receipts the record has, or `stat`s objects a root holds, so that its cost grows
    with the Store's results and its history rather than with what changed. The `stat`s it makes are the new
    receipt's summary's and the one unreferenced object's, at every size."""
    counted = {size: _counts(tmp_path, monkeypatch, size, collections) for size in (50, 200, 800)}
    assert all(receipts == 0 and candidates == 1 for receipts, _, candidates in counted.values()), counted
    assert len({stats for _, stats, _ in counted.values()}) == 1, counted


def test_a_plan_read_waits_for_no_unstated_write(tmp_path, monkeypatch):
    """Caught: the record of unstated requests written before the compile's reply, so every plan read waits on the
    record's lock and a write to it."""
    returned = threading.Event()
    called = threading.Event()
    noted: list[tuple[Path, bool]] = []

    def note_stated(store, stated):
        noted.append((store, returned.wait(HANG_SECONDS)))
        called.set()

    monkeypatch.setattr(feedbax.project_folder, "note_stated", note_stated)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", _project(), store=str(tmp_path / "results"))
    assert not folders.read_plan("p", revision=None).plan.diagnostics
    returned.set()
    assert called.wait(HANG_SECONDS)
    assert noted == [(tmp_path / "results", True)]


def test_an_attempt_a_resumed_train_continued_is_in_no_plan_and_is_not_retired_alone(written):
    """Caught: the entry of the attempt a resumed Train result continued, which the result's lineage reads, listed as a
    Train attempt to remove, or retired alone while the result stands."""
    store, attempts = written.store, written.attempts
    plan = _plan(written, ReceiptSummaries(None), 400, keep=Days(0))
    earlier = attempts["resumed-from"]
    assert earlier not in {entry.attempt for entry in plan.train_entries}
    assert earlier not in _attempts((*plan.due, *plan.waiting, *plan.trains))
    entry = read_named_train_job(store, earlier)
    assert entry is not None and entry.ref.sha256 not in {ref.sha256 for ref in (*plan.unreferenced, *plan.young)}
    refused = plan_retirement(store, select_attempts(store, attempts=[earlier], selectors=("test",))).refusals
    assert [refusal.subject for refusal in refused] == [f"ref:jobs/{earlier}"], refused


def _snapshot(store: ImmutableArtifactBlobProvider) -> tuple[dict[str, dict], set[str]]:
    """Every ref with its value, and every object."""
    refs = {name: read_ref_file(store, name, path)[1] for name, path in ref_files(store)}
    return refs, list_objects(store).objects


def test_an_applied_collection_removes_what_it_planned_and_a_restore_puts_it_back(written, tmp_path):
    """Caught: an apply that removes more or less than the plan it was given, removes a result a stated row shows or
    an object a remaining result needs, or reads from the trash; a restore that leaves the Store other than it was, or
    puts back less than a reader reads: the restored Evaluate's detail, a restored Train's checkpoints."""
    store = ImmutableArtifactBlobProvider(shutil.copytree(written.store.root, tmp_path / "store", symlinks=True))
    copied = replace(written, store=store)
    summaries = ReceiptSummaries(None)
    _plan(copied, summaries, 0)
    plan = _plan(copied, summaries, 15)
    assert plan.due and plan.unreferenced
    refs, objects = _snapshot(store)
    stated = {request: CommittedResults(store).run(request) for request in written.stated}
    stated = {request: run for request, run in stated.items() if run is not None}

    applied = apply_collection(
        store, keep_plan(store, plan), source="test", stated=written.stated, documents=(_loaded(written),), bindings=_queued(written),
        keep=Days(14), keep_removed=Days(14), now=written.day0 + timedelta(days=15), summaries=summaries,
    )
    assert applied.record is not None and applied.record.act == "collection"
    _, remaining = _snapshot(store)
    assert _trashed(store, applied.record.id) == plan.removes
    assert {request: CommittedResults(store).run(request) for request in stated} == stated
    assert check_store(store).findings == ()
    gone = CommittedResults(written.store).attempt_ref(written.attempts["first-evaluate"])
    with pytest.raises(InTrash) as refused:
        store.get_object(gone)
    assert refused.value.refusal().record == applied.record.id

    evaluate = SuccessView(written.store).read_attempt(written.attempts["first-evaluate"]).receipt.request.id
    rerun = SuccessView(store).authored(evaluate)
    session = ImmutableArtifactBlobProvider(tmp_path / "session")
    delivered = collect_success(store, session, rerun.ref, attempt=rerun.receipt.attempt, request_id=rerun.receipt.request.id)
    assert SuccessView(session).authored(rerun.receipt.request.id) == delivered and delivered.ref == rerun.ref
    assert not list_objects(session).objects & (objects - remaining)

    restored = restore(store, applied.record.id[:12])
    assert restored.moved == ()
    after, back = _snapshot(store)
    assert after == refs and objects <= back
    assert check_store(store).findings == ()
    assert isinstance(ResultView(store.root).detail(gone), EvaluationDetail)

    train = written.attempts["base-train"]
    planned = plan_retirement(store, select_attempts(store, attempts=[train], selectors=("test",)))
    retired = apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert {file.path.split("/", 1)[0] for item in retired.plan.attempts for file in item.files} >= {"checkpoints", "manifests"}
    restore(store, retired.id)
    entry = read_named_train_job(store, train)
    assert entry is not None
    producer = SuccessView(store).read_attempt(train).receipt.request
    for published in publications(store, entry.ref):
        read_retained_checkpoint(store, _publication(store, published)[1], producer)
        read_method_checkpoint_manifest(train_attempt_path(store.root, train), published.recovery.pointer)
    load_manifest_bytes(canonical_manifest_path(
        "TrainingRunManifest", training_run_manifest_id(train), root=store.root,
    ).read_bytes())
    assert check_store(store).findings == ()


def _small(root: Path) -> ImmutableArtifactBlobProvider:
    """A Store with one result of each of two requests."""
    store = ImmutableArtifactBlobProvider(root)
    _result(store, "kept", "kept-1", 1.0)
    _result(store, "dropped", "dropped-1", 2.0)
    return store


def _drop(store: ImmutableArtifactBlobProvider, *, keep_removed: Days, before=lambda: None):
    """Collect the result of the request "dropped", which the project no longer states."""
    kept = SuccessView(store).read_attempt("kept-1").receipt.request.id
    summaries = ReceiptSummaries(None)
    plan = plan_collection(store, stated={kept}, keep=Days(0), summaries=summaries)
    assert _attempts(plan.due) == {"dropped-1"}
    before()
    return apply_collection(
        store, keep_plan(store, plan), source="test", stated={kept}, keep=Days(0), keep_removed=keep_removed, summaries=summaries,
    )


def _reviewed(store: ImmutableArtifactBlobProvider, change, *, documents=lambda: (), refusals=()) -> tuple[CollectionPlan, Applied, set[str]]:
    """Plan the collection of everything but the request "kept", make ``change``, and apply the plan as kept; with the
    files the apply took that the plan did not name, or that were not removable then."""
    kept = SuccessView(store).read_attempt("kept-1").receipt.request.id
    summaries = ReceiptSummaries(None)
    roots = {"stated": {kept}, "keep": Days(0), "keep_removed": Days(14), "summaries": summaries}
    plan = plan_collection(store, **roots, trash=removals(store))
    keep_plan(store, plan)
    change()
    now = plan_collection(store, **roots, documents=documents(), refusals=refusals, trash=removals(store))
    applied = apply_collection(
        store, read_plan(store, plan.id), source="test", **roots, documents=documents(), refusals=refusals,
    )
    record = applied.record.plan if applied.record is not None else RetirementPlan()
    wrong = {item.attempt for item in record.attempts} - (_attempts(plan.due) & _attempts(now.due))
    wrong |= {ref.sha256 for ref in record.unreferenced} - (
        {ref.sha256 for ref in plan.unreferenced} & {ref.sha256 for ref in now.unreferenced}
    )
    wrong |= {item.path for item in record.leftovers} - {item.path for item in plan.leftovers}
    return plan, applied, wrong


def _unused(store: ImmutableArtifactBlobProvider, text: str, days: float) -> ContentObjectRef:
    ref = store.store_object(text.encode())
    _aged(store, ref.sha256, days)
    return ref


def test_an_apply_removes_the_reviewed_list_and_nothing_that_became_removable_since(tmp_path):
    """Caught: an apply refused because more became removable or the Store was written to, or one that also takes what
    nobody reviewed: an object that aged past the grace period, or a result that became past."""
    store = _small(tmp_path / "store")
    old = [_unused(store, f"old {index}", 2) for index in range(3)]
    young = _unused(store, "young", 0)

    def change():
        _aged(store, young.sha256, 2)
        _result(store, "late", "late-1", 3.0)

    plan, applied, wrong = _reviewed(store, change)
    assert not wrong and applied.left == ()
    assert {ref.sha256 for ref in applied.record.plan.unreferenced} == {ref.sha256 for ref in old}
    assert _attempts(applied.record.plan.attempts) == {"dropped-1"}
    assert young.sha256 in list_objects(store).objects and SuccessView(store).read_attempt("late-1")
    assert (applied.unlisted.objects, applied.unlisted.results) == (1, 1)
    assert check_store(store).findings == ()
    assert applied.usable_until is None
    with pytest.raises(ValueError, match="keeps no collection plan"):
        read_plan(store, plan.id)
    assert not any((store.root / COLLECTION_PLANS).iterdir())


def test_an_apply_leaves_what_came_back_into_use_and_says_why(tmp_path):
    """Caught: an apply that removes a listed object or result something uses again, stops over it, or leaves it without
    saying so."""
    store = _small(tmp_path / "store")
    used, rewritten, gone, old = (_unused(store, name, 2) for name in ("used", "rewritten", "gone", "old"))
    receipt = CommittedResults(store).attempt_ref("dropped-1")

    def change():
        store.object_path(gone).unlink()
        _aged(store, rewritten.sha256, 0)

    plan, applied, wrong = _reviewed(store, change, documents=lambda: (DocumentRoot("document:user", tuple(
        ContentRetentionTarget(ref_kind="object", object=ref) for ref in (used, receipt)
    )),))
    assert not wrong
    assert {item.name: item.why for item in applied.left} == {
        "dropped-1": "in use", used.sha256: "in use", rewritten.sha256: "written again in the last day",
        gone.sha256: "no longer in the Store",
    }
    assert [ref.sha256 for ref in applied.record.plan.unreferenced] == [old.sha256]
    with pytest.raises(ValueError, match="keeps no collection plan"):
        apply_collection(store, plan.listed, source="test", stated=None, keep=Days(0), keep_removed=Days(14))
    assert SuccessView(store).read_attempt("dropped-1") and used.sha256 in list_objects(store).objects


def test_a_listed_result_a_newer_past_result_reads_stays_whole(written, tmp_path):
    """Caught: an apply that takes a listed result from under a past result nobody reviewed, or is refused over it."""
    store = ImmutableArtifactBlobProvider(shutil.copytree(written.store.root, tmp_path / "store", symlinks=True))
    copied = replace(written, store=store)
    summaries = ReceiptSummaries(None)
    due = _plan(copied, summaries, 0, keep=Days(0))
    read = written.attempts["first-evaluate"]
    assert {read, written.reader} <= _attempts(due.due)
    listed = keep_plan(store, replace(
        due, due=tuple(item for item in due.due if item.attempt == read), unreferenced=(),
    ))
    applied = apply_collection(
        store, listed, source="test", stated=written.stated, documents=(_loaded(written),), bindings=_queued(written),
        keep=Days(0), keep_removed=Days(14), now=written.day0, summaries=summaries,
    )
    assert applied.record is None
    assert [(item.name, item.why) for item in applied.left] == [(read, "read by a result that stays")]
    assert applied.usable_until is not None and read_plan(store, listed.id) == listed
    assert check_store(store).findings == ()


def test_a_blocked_apply_leaves_everything_and_says_what_blocks_it(tmp_path):
    """Caught: what a removal is refused over reported as in use, or removed."""
    store = _small(tmp_path / "store")
    old = _unused(store, "old", 2)
    _, applied, _ = _reviewed(store, lambda: None, refusals=(Refusal("project", "unreadable"),))
    assert applied.record is None and {item.name for item in applied.left} == {"dropped-1", old.sha256}
    assert all("project: unreadable" in item.why for item in applied.left)
    assert applied.unlisted.results == 0


def test_a_blocked_apply_keeps_its_plan_until_one_removes_something(written, inline_host, tmp_path):
    """Caught: an approval spent by an apply that a broken document kept from removing anything, so that it has to be
    asked for again; or one that still serves after an apply removed something."""
    store = shutil.copytree(written.store.root, tmp_path / "store", symlinks=True)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", written.project, store=str(store))
    broken = folders.root / "p" / "documents" / "broken.json"
    with backend(folders.root, host=inline_host) as state:
        code, out, err = command(state, "store", "gc", "--keep", "none", "--json", folders.root / "p")
        assert code == 0, err
        plan = json.loads(out)["plan"]
        apply = ("store", "gc", "--apply", plan, folders.root / "p")
        broken.write_text(json.dumps(
            {"label": "Broken", "schema": LOADED_MODEL_SCHEMA_ID, "base": {"document": "missing"}},
        ))
        code, out, err = command(state, *apply)
        assert code == 0, err
        assert out.startswith("Removed nothing") and f"Plan {plan} can still be applied until" in out, out
        assert not (store / "trash").exists()
        broken.unlink()
        code, out, err = command(state, *apply)
        assert code == 0, err
        assert f"Plan {plan} is used up" in out and any((store / "trash").iterdir()), out
        code, out, err = command(state, *apply)
        assert code == 2 and "keeps no collection plan" in err, err


def test_an_interrupted_removal_has_used_up_its_plan(tmp_path, monkeypatch):
    """Caught: a plan that can be applied again after a crash in the middle of its removal."""
    store = _small(tmp_path / "store")

    def crash(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(retirement, "_remove_files", crash)
    with pytest.raises(RuntimeError):
        _reviewed(store, lambda: None)
    assert retirement.unfinished_retirement(store) is not None
    assert not any((store.root / COLLECTION_PLANS).iterdir())


def test_a_refused_retirement_removes_nothing_and_keeps_the_plan(tmp_path, monkeypatch):
    """Caught: a collection that removes the rest of its list, or spends the approval, when retiring a listed result is
    refused."""
    store = _small(tmp_path / "store")
    _unused(store, "old", 2)
    before = list_objects(store).objects
    planned = collection.plan_retirement
    monkeypatch.setattr(collection, "plan_retirement", lambda *args, **kwargs: replace(
        planned(*args, **kwargs), refusals=(Refusal("ref", "cannot be walked"),),
    ))
    with pytest.raises(RetirementRefused):
        _reviewed(store, lambda: None)
    assert list_objects(store).objects == before and not (store.root / "trash").exists()
    assert len(list((store.root / COLLECTION_PLANS).iterdir())) == 1


def test_a_plan_is_applied_only_as_written_to_its_own_store_and_for_seven_days(tmp_path):
    """Caught: an apply of a list edited after its review, of a plan made for the Store this one is a copy of, or of an
    approval older than seven days; a file outside the folder read as a plan; or a plan read through a record that
    writes to the Store."""
    store = _small(tmp_path / "store")
    plan = plan_collection(store, stated=set(), keep=Days(0))
    keep_plan(ImmutableArtifactBlobProvider(store.root, recorded=True), plan)
    assert not (store.root / COLLECTION_PLANS).exists()
    keep_plan(store, plan)
    path = store.root / COLLECTION_PLANS / f"{plan.id}.json"
    assert read_plan(store, plan.id) == plan.listed

    copy = ImmutableArtifactBlobProvider(shutil.copytree(store.root, tmp_path / "copy", symlinks=True))
    with pytest.raises(ValueError, match="was made for the Store at"):
        read_plan(copy, plan.id)
    with pytest.raises(ValueError, match="not the id"):
        read_plan(store, "../store")

    written = path.read_bytes()
    path.write_bytes(written.replace(b"kept-1", b"kept-2"))
    with pytest.raises(ValueError, match="was changed"):
        read_plan(store, plan.id)
    path.write_bytes(written)
    for days, kept in ((6.9, True), (7.1, False)):
        moment = (datetime.now(UTC) - timedelta(days=days)).timestamp()
        os.utime(path, (moment, moment))
        if kept:
            assert read_plan(store, plan.id)
        else:
            with pytest.raises(ValueError, match="keeps no collection plan"):
                read_plan(store, plan.id)
        assert path.exists() == kept


def test_a_restore_leaves_a_ref_that_changed_after_the_removal(tmp_path):
    """Caught: a restore that writes back a run ref a later result moved, so the later result is no longer current."""
    store = _small(tmp_path / "store")
    applied = _drop(store, keep_removed=Days(14))
    request = applied.record.plan.attempts[0].request
    _result(store, "dropped", "dropped-2", 4.0)
    current = store.read_ref(run_ref_name(request))
    restored = restore(store, applied.record.id)
    assert restored.moved == (run_ref_name(request),)
    assert store.read_ref(run_ref_name(request)) == current
    assert SuccessView(store).read_attempt("dropped-1")


def test_with_no_trash_period_a_removal_keeps_nothing(tmp_path):
    """Caught: Keep Removed set to none still moving removed files into the trash, so their space is never freed."""
    store = _small(tmp_path / "store")
    applied = _drop(store, keep_removed=Days(0))
    assert applied.record.plan.objects
    assert not any((store.root / "trash").rglob("*"))


def test_gc_applies_its_plan_and_empties_the_trash_from_the_command(written, inline_host, tmp_path):
    """Caught: `feedbax store gc --apply` removing other than the plan `feedbax store gc` printed, `feedbax store
    restore` with no id (Studio's Restore) putting back other than the newest removal, or `gc --empty` leaving a
    removal's files in the trash."""
    store = shutil.copytree(written.store.root, tmp_path / "store", symlinks=True)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", written.project, store=str(store))
    with backend(folders.root, host=inline_host) as state:
        code, out, err = command(state, "store", "gc", "--keep", "none", "--json", folders.root / "p")
        assert code == 0, err
        plan = json.loads(out)
        assert plan["due"]
        code, out, err = command(state, "store", "gc", "--keep", "3", "--apply", plan["plan"], folders.root / "p")
        assert code == 2 and "--keep none" in err, err
        gone = plan["unreferenced"][0]["object"]
        provider = ImmutableArtifactBlobProvider(store)
        provider.object_path(ContentObjectRef((gone, plan["unreferenced"][0]["bytes"]))).unlink()
        _unused(provider, "newer", 2)
        code, out, err = command(state, "store", "gc", "--apply", plan["plan"], folders.root / "p")
        assert code == 0, err
        assert f"left\tobject\t{gone}\tno longer in the Store" in out.splitlines(), out
        assert "Leaves 1 unreferenced objects that became removable after the plan was made" in out, out
        ((collected, _),) = retirement.retirement_records(provider)
        code, out, err = command(
            state, "store", "retire", "--attempt", written.attempts["stopped-train"], "--json", folders.root / "p",
        )
        assert code == 0, err
        code, out, err = command(
            state, "store", "retire", "--attempt", written.attempts["stopped-train"], folders.root / "p",
            "--apply", json.loads(out)["plan"], "--reason", "test",
        )
        assert code == 0, err
        assert len(list((store / "trash").iterdir())) == 2
        code, out, err = command(state, "store", "restore", "--project-dir", folders.root / "p")
        assert code == 0, err
        assert [path.name for path in (store / "trash").iterdir()] == [collected]
        code, out, err = command(state, "store", "gc", "--empty", folders.root / "p")
        assert code == 0, err
    assert not any((store / "trash").iterdir())


def _delivered(root: Path, earlier: int, others: int) -> int:
    """The objects a delivery of a result names, after ``earlier`` runs of its request and ``others`` other results."""
    store = ImmutableArtifactBlobProvider(root / "store")
    for index in range(others):
        _result(store, f"other-{index}", f"other-{index}", 1e3 + index)
    for index in range(earlier + 1):
        _result(store, "delivered", f"run-{index}", float(index))
    result = SuccessView(store).read_attempt(f"run-{earlier}")
    session = ImmutableArtifactBlobProvider(root / "session")
    collect_success(store, session, result.ref, attempt=result.receipt.attempt, request_id=result.receipt.request.id)
    return len(list_objects(session).objects)


def test_a_delivery_names_one_run_of_a_result_whatever_its_history_and_the_store(tmp_path):
    """Caught: a delivery that carries the earlier runs of the result it sends, or anything else the Store holds, so
    that what it sends grows with the result's history or the Store rather than with the result."""
    counts = {
        (earlier, others): _delivered(tmp_path / f"{earlier}-{others}", earlier, others)
        for earlier, others in ((1, 0), (5, 0), (1, 20))
    }
    assert len(set(counts.values())) == 1, counts


def test_a_session_sent_runs_of_a_result_without_their_predecessors_plans_a_collection(tmp_path):
    """Caught: a Store that holds a run without the run it superseded, which it was never sent, failing to plan a
    collection once a later run supersedes that one, or recording the run it never held as damage."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    for index in range(3):
        _result(store, "delivered", f"run-{index}", float(index))
    session = ImmutableArtifactBlobProvider(tmp_path / "session")
    for attempt in ("run-1", "run-2"):
        result = SuccessView(store).read_attempt(attempt)
        collect_success(store, session, result.ref, attempt=attempt, request_id=result.receipt.request.id)
    assert _attempts(plan_collection(session, stated=None, keep=Days(0)).due) == {"run-1"}
    assert check_store(session).findings == ()


def test_a_reader_of_a_result_with_an_object_in_the_trash_is_refused_with_the_removal(written, inline_host, tmp_path):
    """Caught: a reader admitted against a stated result whose object a removal holds, refused as an unreadable Store
    or with the error's text in place of the removal that holds it: an Evaluate of the Train, an Analyze of the
    Evaluate."""
    store = ImmutableArtifactBlobProvider(shutil.copytree(written.store.root, tmp_path / "store", symlinks=True))
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", written.project, store=str(store.root))
    plan = folders.read_plan("p", revision=None)
    producers = {
        row.key.step: SuccessView(store).authored_ref(row.request_id)
        for row in plan.plan.rows if row.key.step in ("train", "baseline")
    }
    with store._exclusive_lock(create=False):
        record = commit(
            store, RetirementPlan(objects=(producers["train"], producers["baseline"])), source="test", reason="test",
            command=None, act="collection", selectors=("test",), keep_removed=Days(14),
        )
    jobs = JobService(inline_host, new_application_registry_bundle())
    for reader in ("baseline", "analyze"):
        keys = tuple(row.key for row in plan.plan.rows if row.key.step == reader)
        with pytest.raises(Refused) as refused:
            jobs.admit_plan(folders, plan, run_keys=keys, token=token(f"trash-{reader}"), again=keys)
        assert refused.value.refusals == (ObjectInTrash(record=record.id),), reader


def _trashed(store: ImmutableArtifactBlobProvider, record: str) -> int:
    """The bytes a removal moved into the trash."""
    return sum(path.lstat().st_size for path in (store.root / "trash" / record).rglob("*") if path.is_file())


def test_a_plan_frees_what_its_apply_removes_of_a_result_whose_outputs_were_released(tmp_path):
    """Caught: a plan that counts an attempt's earlier custody receipt by its own form, so that outputs a release
    already removed are counted again and the plan states more than its apply removes."""
    store = _small(tmp_path / "store")
    request = SuccessView(store).read_attempt("dropped-1").receipt.request.id
    released = plan_release(store, Selection(("test",), (), releases={request: Released(None, frozenset({"output"}))}))
    apply_retirement(released, released.plan.id, reason="test", source="test", keep_removed=Days(0))
    kept = SuccessView(store).read_attempt("kept-1").receipt.request.id
    summaries = ReceiptSummaries(None)
    plan = plan_collection(store, stated={kept}, keep=Days(0), summaries=summaries)
    assert _attempts(plan.due) == {"dropped-1"}
    applied = apply_collection(
        store, keep_plan(store, plan), source="test", stated={kept}, keep=Days(0), keep_removed=Days(14), summaries=summaries,
    )
    assert _trashed(store, applied.record.id) == plan.removes


def test_a_retirement_deletes_the_summaries_of_the_receipts_it_removed(tmp_path):
    """Caught: a retirement that leaves the record's rows of the receipts it removed, so the record grows with every
    result ever retired."""
    store = _small(tmp_path / "store")
    receipt = CommittedResults(store).attempt_ref("dropped-1")
    summaries = ReceiptSummaries(None)
    planned = plan_retirement(store, select_attempts(store, attempts=["dropped-1"], selectors=("test",)), summaries=summaries)
    assert summaries.known({receipt.sha256})
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert not summaries.known({receipt.sha256})


def _interrupted(store: ImmutableArtifactBlobProvider, attempt: str, monkeypatch) -> None:
    """Leave the retirement of ``attempt`` unfinished, as a crash after its record would."""
    planned = plan_retirement(store, select_attempts(store, attempts=[attempt], selectors=("test",)))

    def crash(*args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(retirement, "_remove_files", crash)
        with pytest.raises(RuntimeError):
            apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert retirement.unfinished_retirement(store) is not None


def test_a_collection_finishes_an_unfinished_retirement_and_applies(written, inline_host, tmp_path, monkeypatch):
    """Caught: `feedbax store gc --apply` refused by a retirement a crash left unfinished, which `feedbax store retire`
    finishes first."""
    store = ImmutableArtifactBlobProvider(shutil.copytree(written.store.root, tmp_path / "store", symlinks=True))
    _interrupted(store, written.attempts["stopped-train"], monkeypatch)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", written.project, store=str(store.root))
    with backend(folders.root, host=inline_host) as state:
        code, out, err = command(state, "store", "gc", "--keep", "none", "--json", folders.root / "p")
        assert code == 0, err
        plan = json.loads(out)
        assert plan["due"]
        code, out, err = command(
            state, "store", "gc", "--keep", "none", "--json", "--apply", plan["plan"], folders.root / "p",
        )
        assert code == 0, err
    assert retirement.unfinished_retirement(store) is None
    assert not os.path.lexists(store._ref_path(f"jobs/{written.attempts['stopped-train']}"))
    assert all(CommittedResults(store).attempt_ref(item["attempt"]) is None for item in plan["due"])


def test_a_document_that_cannot_be_read_stops_a_collection_retiring_results(written, inline_host, tmp_path):
    """Caught: a collection that retires past results while a project document cannot be read, though that document
    may name their objects and `feedbax store retire` refuses on it."""
    store = shutil.copytree(written.store.root, tmp_path / "store", symlinks=True)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", written.project, store=str(store))
    (folders.root / "p" / "documents" / "broken.json").write_text(json.dumps(
        {"label": "Broken", "schema": LOADED_MODEL_SCHEMA_ID, "base": {"document": "missing"}},
    ))
    with backend(folders.root, host=inline_host) as state:
        code, out, err = command(state, "store", "gc", "--keep", "none", "--json", folders.root / "p")
        assert code == 0, err
    plan = json.loads(out)
    assert plan["due"] == [] and plan["unreferenced"] == [] and plan["waiting"]
    assert [(gap["subject"], gap["blocks"]) for gap in plan["gaps"] if "broken" in gap["detail"]] == [("project", "removal")]


def test_an_object_in_the_trash_reads_as_its_removal_until_a_restore(written, module_inline_host, inline_host, tmp_path):
    """Caught: an object a removal holds read as corrupt, as a failed read that names no removal, or recorded as damage:
    of an Evaluate's detail, of a light result, and of a stopped Train attempt's collected checkpoint."""
    store = ImmutableArtifactBlobProvider(shutil.copytree(written.store.root, tmp_path / "store", symlinks=True))
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", written.project, store=str(store.root))
    service = ProjectPlanService(folders, JobService(inline_host, new_application_registry_bundle()))
    view = SuccessView(store)
    plan = folders.read_plan("p", revision=None).plan
    evaluate = view.authored_ref(next(row.request_id for row in plan.rows if row.key.step == "baseline"))
    (element,) = next(row for row in plan.rows if row.key.step == "analyze").requests("profile")
    stopped = job_row(module_inline_host, written.attempts["stopped-train"])
    newest = read_named_train_job(store, stopped["id"])
    assert newest is not None
    entry = newest.ref
    integrity = sorted((store.root / "integrity").rglob("*"))

    def removal(target: ContentObjectRef) -> ObjectInTrash:
        with store._exclusive_lock(create=False):
            record = commit(
                store, RetirementPlan(objects=(target,)), source="test", reason="test", command=None,
                act="collection", selectors=("test",), keep_removed=Days(14),
            )
        result_accounts._store_accounts.cache_clear()
        return ObjectInTrash(record=record.id)

    def statuses() -> tuple[dict[str, JobStatus], list[ObjectInTrash]]:
        mounted = service.read("p", revision=None).window_map()
        shown = {row.key.step: row.status for row in mounted.rows if row.status is not None}
        shown |= {f"analyze/{item.name}": item.status for item in mounted.analysis_elements}
        return shown, [problem.model_copy(update={"at": Place()}) for problem in mounted.problems if isinstance(problem, ObjectInTrash)]

    try:
        trashed = removal(view.read_receipt(evaluate).evaluation_manifest)
        assert ResultView(store.root).detail(evaluate) == trashed
        assert JobStatus.CORRUPT not in statuses()[0].values()
        restore(store, trashed.record)

        trashed = removal(view.read_receipt(view.authored_ref(element.request_id)).evidence)
        shown, problems = statuses()
        assert (shown["analyze/profile"], problems) == (JobStatus.REMOVED, [trashed])
        assert JobStatus.CORRUPT not in shown.values()
        restore(store, trashed.record)
        result_accounts._store_accounts.cache_clear()
        assert statuses()[0]["analyze/profile"] is JobStatus.SUCCEEDED

        trashed = removal(entry)
        held = held_activity(stopped, store.root)
        assert (held.status, held.trash) == (JobStatus.REMOVED, trashed)
        restore(store, trashed.record)
        held = held_activity(stopped, store.root)
        assert (held.status, held.trash, held.progress.completed) == (JobStatus.STOPPED, None, 1)

        assert sorted((store.root / "integrity").rglob("*")) == integrity
    finally:
        service.close()


def test_a_job_reading_a_train_request_holds_its_settings_document(written):
    """Caught: a job whose request factors a settings document, as every Train's does, failing its walk, so that every
    collection and retirement is refused; or its document left unheld."""
    store = written.store
    request = SuccessView(store).read_attempt(written.attempts["base-train"]).receipt.request
    assert request.documents
    bindings = (JobBinding(job="train", request=request.id, state="stopped", requests=(request,)),)
    plan = _plan(written, ReceiptSummaries(None), 15, bindings=bindings)
    assert plan.gaps == (), plan.gaps
    held = {request.object.sha256, *(ref.sha256 for ref in request.documents)}
    assert not held & {ref.sha256 for ref in (*plan.unreferenced, *plan.young)}
    selection = select_attempts(store, attempts=[written.attempts["stopped-train"]], selectors=("test",))
    assert not plan_retirement(store, selection, bindings=bindings).refusals


def test_an_object_a_job_names_that_the_store_does_not_hold_blocks_nothing(written, tmp_path):
    """Caught: a stopped job naming an object a removal took refusing every collection and retirement; or the rest of
    what it names left unheld."""
    store = ImmutableArtifactBlobProvider(shutil.copytree(written.store.root, tmp_path / "store", symlinks=True))
    gone = store_request(store, encode_request(report_request("gone"), {}))
    store.object_path(gone.object).unlink()
    bindings = (JobBinding(job="lost", request=gone.id, state="stopped", requests=(gone, written.request)),)
    plan = plan_collection(
        store, stated=written.stated, documents=(_loaded(written),), bindings=bindings,
        now=written.day0 + timedelta(days=15), summaries=ReceiptSummaries(None),
    )
    assert [(gap.subject, gap.blocks) for gap in plan.gaps] == [("job lost", "nothing")], plan.gaps
    assert gone.object.sha256 in plan.gaps[0].detail
    unreferenced = {ref.sha256 for ref in plan.unreferenced}
    assert written.staged in unreferenced and written.request.object.sha256 not in unreferenced
    selection = select_attempts(store, attempts=[written.attempts["stopped-train"]], selectors=("test",))
    assert not plan_retirement(store, selection, bindings=bindings).refusals


def _old_form(store: ImmutableArtifactBlobProvider, attempt: str, monkeypatch) -> str:
    """Publish a result of the request "old" whose receipt reads but whose output fails the current format, as a writer
    of an earlier format did; its request."""
    import feedbax.persistence.effective_success as writer

    source = store.store_object(json.dumps({"earlier": "form", "attempt": attempt}).encode())
    product = Product(name="output", content=ContentRef(
        sha256=source.sha256, size=source.size_bytes, media_type=IMPORTED_MODEL_MEDIA_TYPE,
    ))
    request = store_request(store, encode_request(report_request("old"), {}))
    with monkeypatch.context() as patch:
        patch.setattr(writer, "verify_success_content", lambda *args: None)
        SuccessView(store).publish(request, attempt=attempt, products={"output": (product,)})
    return request.id


def test_a_result_whose_parts_fail_the_current_format_becomes_past(tmp_path, monkeypatch):
    """Caught: a result whose outputs are in an earlier form never found unstated or superseded, so no collection
    removes it."""
    store = _small(tmp_path / "store")
    _old_form(store, "old-1", monkeypatch)
    request = _old_form(store, "old-2", monkeypatch)
    kept = SuccessView(store).read_attempt("kept-1").receipt.request.id
    summaries = ReceiptSummaries(None)
    day0 = datetime.now(UTC)
    stated = plan_collection(store, stated={kept, request}, summaries=summaries, now=day0)
    assert all(summaries.get(ReceiptClosure(store), CommittedResults(store).attempt_ref(a)).scanned for a in ("old-1", "old-2"))
    assert "old-2" not in _attempts((*stated.waiting, *stated.due, *stated.trains))
    first = plan_collection(store, stated={kept}, summaries=summaries, now=day0 + timedelta(days=1))
    expected = {("old-1", "superseded"), ("old-2", "unstated"), ("dropped-1", "unstated")}
    assert {(item.attempt, item.why) for item in first.waiting} == expected and first.due == ()
    later = plan_collection(store, stated={kept}, summaries=summaries, now=day0 + timedelta(days=14.5))
    assert _attempts(later.due) == {"dropped-1"}
    assert {item.attempt for item in later.waiting if item.read_by_waiting} == {"old-1"}
    due = plan_collection(store, stated={kept}, summaries=summaries, now=day0 + timedelta(days=15))
    assert {(item.attempt, item.why) for item in due.due} == expected
    assert due.trains == () and due.gaps == (), due.gaps
