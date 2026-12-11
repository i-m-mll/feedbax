"""The collection plan of a Store written by the real writers, read at supplied times."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentRetentionTarget, ContentTreeRef
from feedbax.contracts.effective_success import CheckpointPublicationSource, Product, RequestObject
from feedbax.contracts.store_closure import read_store_closure_ref
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.project import RootDocument
from feedbax.contracts.request_identity import encode_request
from feedbax.dataset import Dataset, Variable
from feedbax.jobs import JobService
import feedbax.project_folder
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.persistence.evidence import release_staged, stage_outputs
from feedbax.persistence.outputs import _publication
from feedbax.persistence.train_job import TrainJobEntry
from feedbax.persistence.liveness import CollectionPlan, Days, DocumentRoot, plan_collection, stated_requests
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.retirement import apply_retirement, plan_retirement, select_attempts
from feedbax.web.services.project_folder import ProjectFolderService
from scripts.proofs.effective_binding_witness import report_request
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.host import ended, run_rows, token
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
    """By name: first-evaluate, stopped-train, base-train."""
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
    (entry_root, *_) = read_store_closure_ref(store.read_ref(f"jobs/{attempts['base-train']}")).roots
    entry = TrainJobEntry.model_validate_json(store.get_object(entry_root))
    assert len(entry.checkpoints) > 1
    _, publication = _publication(store, entry.checkpoints[0], entry)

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
        frozenset(first), output.sha256, request, loaded.sha256, publication, datetime.now(UTC),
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
        apply_retirement(planned, planned.plan.id, reason="history", source="test")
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
        plan = plan_collection(store, stated=None, summaries=summaries, now=datetime.now(UTC) + timedelta(days=30))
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
        noted.append((store, returned.wait(5)))
        called.set()

    monkeypatch.setattr(feedbax.project_folder, "note_stated", note_stated)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "p", _project(), store=str(tmp_path / "results"))
    assert not folders.read_plan("p", revision=None).plan.diagnostics
    returned.set()
    assert called.wait(30)
    assert noted == [(tmp_path / "results", True)]
