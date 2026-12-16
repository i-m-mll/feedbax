"""A receipt can name a product the Store does not hold; the Store's walkers take only what it holds."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import faulthandler
import json
from pathlib import Path

import numpy as np
import pytest
import threading

from feedbax.host.job_requests import sole_request
from feedbax.persistence.liveness import Days
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import NotKeptProduct, Product, custody_pair
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef, InputMember, ProductRef
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults, attempt_ref_name, attempt_value, run_ref_name, run_value
from feedbax.persistence.dataset import encode_dataset, publish_dataset
from feedbax.persistence.liveness import plan_collection
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView, store_request
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.retirement import (
    Released, Selection, apply_retirement, plan_release, plan_retirement, retirement_records, select_attempts,
)
from feedbax.persistence import receipt_summaries
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.store_check import check_store, recorded_damage
from feedbax.persistence.store_damage import (
    KnownDamage, damage_records, record_damage, removed_missing, require_sound,
)
from scripts.proofs.effective_binding_witness import document_product, report_request
from tests.support.store_walk import held, store_gaps
from tests.support.host_rows import job_rows

_OUTPUT = frozenset({"output"})
"""The one output of every result here."""


def _dataset(gain: float) -> Dataset:
    return Dataset.from_arrays({"gain": Variable(np.full((2, 3), gain), ("trial", "state"))})


@dataclass(frozen=True)
class Fixture:
    store: ImmutableArtifactBlobProvider
    producer: PublishedSuccess
    reader: PublishedSuccess
    dataset: ContentRef
    descriptor: ContentObjectRef


def _publish(store: ImmutableArtifactBlobProvider, title: str, attempt: str, product) -> PublishedSuccess:
    request = store_request(store, encode_request(report_request(title), {}))
    return SuccessView(store).publish(request, attempt=attempt, products={"output": (product,)})


def _read(store: ImmutableArtifactBlobProvider, title: str, producer: PublishedSuccess, attempt: str) -> PublishedSuccess:
    reference = ProductRef(request_id=producer.receipt.request.id, role="output")
    request = store_request(store, encode_request(report_request(title), {"data": (InputMember(reference=reference),)}))
    summary = document_product(store, "summary", json.dumps({"kind": title}).encode())
    return SuccessView(store).publish(request, attempt=attempt, products={"report": (summary,)})


@pytest.fixture
def fixture(tmp_path) -> Fixture:
    """A Store whose producer did not keep its dataset, and a reader of that dataset."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    encoded = encode_dataset(_dataset(1.0))
    descriptor = store.store_object(encoded.descriptor)
    dataset = ContentRef(sha256=sha256(encoded.data).hexdigest(), size=len(encoded.data), media_type=DATASET_MEDIA_TYPE)
    product = NotKeptProduct(
        name="output", content=dataset, descriptor={"descriptor_sha256": encoded.descriptor_sha256},
        descriptor_object=descriptor, kept=False,
    )
    producer = _publish(store, "linearisation", "producer-01", product)
    reader = _read(store, "gain", producer, "reader-01")
    return Fixture(store, producer, reader, dataset, descriptor)


def _receipt_json(store: ImmutableArtifactBlobProvider, published: PublishedSuccess) -> dict:
    return json.loads(store.get_object(published.ref))


def test_a_not_kept_product_is_recorded_and_its_reader_carries_the_mark(fixture):
    (product,) = _receipt_json(fixture.store, fixture.producer)["products"]["output"]
    assert product["kept"] is False and product["content"]["sha256"] == fixture.dataset.sha256
    (bound,) = _receipt_json(fixture.store, fixture.reader)["inputs"]["data"]
    assert bound["kept"] is False and bound["content"] == product["content"]
    assert not fixture.store.object_path(ContentObjectRef((fixture.dataset.sha256, fixture.dataset.size))).exists()


def _closure(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> set[str]:
    reached = ReceiptClosure(store, CommittedResults(store)).walk(StoreClosureRef(roots=(ReceiptRoot(receipt=ref),), include_ancestry=True))
    return {item.sha256 for item in reached}


def test_the_walkers_take_the_descriptor_and_not_the_bytes(fixture):
    producer = _closure(fixture.store, fixture.producer.ref)
    assert fixture.descriptor.sha256 in producer and fixture.dataset.sha256 not in producer
    reader = _closure(fixture.store, fixture.reader.ref)
    assert {fixture.producer.ref.sha256, fixture.descriptor.sha256} <= reader and fixture.dataset.sha256 not in reader

    assert check_store(fixture.store).findings == ()
    assert check_store(fixture.store, attempt="reader-01").findings == ()

    collection = plan_collection(fixture.store, stated=None, now=datetime.now(UTC) + timedelta(days=30))
    assert store_gaps(collection) == () and collection.unreferenced == ()


def test_retiring_a_not_kept_result_removes_its_receipt(fixture):
    store = fixture.store
    selection = select_attempts(store, attempts=["reader-01", "producer-01"], selectors=("test",))
    planned = plan_retirement(store, selection)
    assert planned.refusals == ()
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert not CommittedResults(store).attempt_refs()
    assert not store.object_path(fixture.producer.ref).exists()
    assert not store.object_path(fixture.descriptor).exists()
    assert check_store(store).findings == ()


def test_a_kept_product_and_its_reader_write_nothing_new(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    ref = publish_dataset(store, _dataset(2.0))
    product = Product(
        name="output", content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": ref.descriptor_sha256},
    )
    producer = _publish(store, "kept", "producer-01", product)
    reader = _read(store, "kept-gain", producer, "reader-01")
    (stored,) = _receipt_json(store, producer)["products"]["output"]
    assert stored.keys() == {"name", "content", "descriptor"}
    (bound,) = _receipt_json(store, reader)["inputs"]["data"]
    assert "kept" not in bound
    assert SuccessView(store).read_success(reader.ref) == reader


def _keep(fixture: Fixture) -> PublishedSuccess:
    """Put the producer's dataset bytes in the Store and publish its kept receipt."""
    encoded = encode_dataset(_dataset(1.0))
    assert fixture.store.store_object(encoded.data).sha256 == fixture.dataset.sha256
    return SuccessView(fixture.store).keep(fixture.producer.ref, _OUTPUT)


def test_a_kept_receipt_is_the_same_attempt_and_its_not_kept_receipt_stays_committed(fixture):
    store = fixture.store
    title = "bound-before-keep"
    reference = ProductRef(request_id=fixture.producer.receipt.request.id, role="output")
    request = store_request(store, encode_request(report_request(title), {"data": (InputMember(reference=reference),)}))
    _, bound = SuccessView(store).bind(request)

    kept = _keep(fixture)

    not_kept = fixture.producer.receipt
    assert kept.receipt.supersedes == fixture.producer.ref
    assert kept.receipt.model_copy(update={"products": not_kept.products, "supersedes": not_kept.supersedes}) == not_kept
    assert all(isinstance(product, Product) for product in kept.receipt.products["output"])
    view = SuccessView(store)
    assert view.attempt_ref("producer-01") == kept.ref and view.authored_ref(not_kept.request.id) == kept.ref
    assert view.read_receipt(fixture.producer.ref) == not_kept
    assert SuccessView(store).keep(kept.ref, _OUTPUT) == kept

    summary = document_product(store, "summary", json.dumps({"kind": title}).encode())
    late = SuccessView(store).publish_bound(request, attempt="reader-02", products={"report": (summary,)}, bindings=bound)
    assert late.receipt.inputs["data"][0].selection.receipt == fixture.producer.ref

    assert check_store(store).findings == ()
    assert check_store(store, attempt="producer-01").findings == ()
    collection = plan_collection(store, stated=None, now=datetime.now(UTC) + timedelta(days=30))
    # Its attempt's products are held in their newest form, so the not-kept form's descriptor object goes.
    (descriptor,) = (product.descriptor_object for product in not_kept.products["output"])
    assert store_gaps(collection) == () and collection.unreferenced == (descriptor,)


def test_retiring_a_kept_result_removes_both_its_receipts(fixture):
    store = fixture.store
    kept = _keep(fixture)
    selection = select_attempts(store, attempts=["reader-01", "producer-01"], selectors=("test",))
    planned = plan_retirement(store, selection)
    assert planned.refusals == ()
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert not CommittedResults(store).attempt_refs()
    assert not store.object_path(fixture.producer.ref).exists() and not store.object_path(kept.ref).exists()
    assert check_store(store).findings == ()


def test_no_other_receipt_of_an_attempt_stays_committed(fixture):
    kept = _keep(fixture)
    other = kept.receipt.model_copy(update={"excluded": {"data": ("x",)}})
    assert not custody_pair(kept.receipt, fixture.producer.ref, other)
    assert not custody_pair(kept.receipt, kept.ref, fixture.producer.receipt)


@pytest.mark.parametrize("misplaced", ["run", "attempt"])
def test_store_check_names_a_result_ref_that_names_another_requests_or_attempts_receipt(fixture, misplaced):
    """Caught: a run ref or an attempt ref written by hand, or by a bug, naming another result's receipt, which every
    reader would take as that request's or attempt's result."""
    store = fixture.store
    assert check_store(store).findings == ()
    if misplaced == "run":
        subject = fixture.producer.receipt.request.id
        name, value = run_ref_name(subject), run_value(fixture.reader.ref)
    else:
        subject = "stray-01"
        name, value = attempt_ref_name(subject), attempt_value(fixture.reader.ref, datetime.now(UTC))
    assert store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=value)
    findings = check_store(store).findings
    assert findings and all(finding.code == "check_incomplete" for finding in findings)
    assert any(subject in finding.detail for finding in findings)


def _kept_producer(store: ImmutableArtifactBlobProvider, title: str, attempt: str, gain: float = 2.0) -> PublishedSuccess:
    ref = publish_dataset(store, _dataset(gain))
    product = Product(
        name="output", content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": ref.descriptor_sha256},
    )
    return _publish(store, title, attempt, product)


def _release(store: ImmutableArtifactBlobProvider, *requests: str, keep_removed: Days = Days(14)):
    selection = Selection(selectors=("test",), attempts=(), releases=dict.fromkeys(requests, Released("Lagged gain · linearisation", _OUTPUT)))
    planned = plan_release(store, selection)
    assert planned.refusals == (), planned.refusals
    return planned, apply_retirement(planned, planned.plan.id, reason="released", source="test", keep_removed=keep_removed)


def _object(product: Product) -> ContentObjectRef:
    return ContentObjectRef((product.content.sha256, product.content.size))


def test_releasing_a_kept_output_leaves_its_result_not_kept_and_its_earlier_reader_current(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    reader = _read(store, "gain", producer, "reader-01")
    (output,) = producer.receipt.products["output"]
    request = producer.receipt.request.id

    planned, record = _release(store, request)

    (release,) = record.plan.releases
    assert (release.request, release.kept, release.label) == (request, producer.ref, "Lagged gain · linearisation")
    assert [ref.sha256 for ref in record.plan.objects] == [output.content.sha256] and record.reason == "released"
    assert not store.object_path(_object(output)).exists()
    view = SuccessView(store)
    assert view.authored_ref(request) == release.released == view.attempt_ref("producer-01")
    (now,) = view.read_receipt(release.released).products["output"]
    assert isinstance(now, NotKeptProduct) and now.recorded == output.content and store.object_path(now.descriptor_object).exists()
    assert view.read_receipt(producer.ref) == producer.receipt  # Its reader names it: it stays committed.
    assert view.bind(reader.receipt.request)[0] == reader.receipt.effective  # The reader is current.
    assert check_store(store).findings == ()
    assert store_gaps(plan_collection(store, stated=None)) == ()
    assert retirement_records(store)[-1][1] == record

    again = plan_release(store, Selection(selectors=("test",), attempts=(), releases={request: Released(None, _OUTPUT)}))
    assert [refusal.subject for refusal in again.refusals] == [request]  # Nothing is kept now.


def _integrity(store: ImmutableArtifactBlobProvider) -> list[Path]:
    return [path for path in (store.root / "integrity").rglob("*") if path.is_file()]


@pytest.mark.parametrize("keep_removed", (Days(14), Days(0)), ids=("in-trash", "trash-empty"))
def test_a_kept_reader_of_a_released_output_reads_and_records_no_damage(tmp_path, keep_removed):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    reader = _read(store, "gain", producer, "reader-01")
    (output,) = producer.receipt.products["output"]
    _release(store, producer.receipt.request.id, keep_removed=keep_removed)
    assert not store.object_path(_object(output)).exists()

    view = SuccessView(store)
    assert view.read_success(reader.ref).receipt == reader.receipt
    assert view.read_success(producer.ref).receipt == producer.receipt
    receipt = reader.receipt
    assert view.verify_bindings(receipt.request, receipt.inputs, excluded=receipt.excluded) == receipt.effective
    assert _integrity(store) == []

    (bound,) = receipt.inputs["data"]
    other = publish_dataset(store, _dataset(3.0)).content.model_copy(update={"media_type": DATASET_MEDIA_TYPE})
    with pytest.raises(ValueError):
        view.verify_bindings(receipt.request, {"data": (bound.model_copy(update={"content": other}),)}, excluded=receipt.excluded)


def test_a_missing_object_a_retirement_removed_is_not_damage(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    (output,) = producer.receipt.products["output"]
    released = _object(output)
    _release(store, producer.receipt.request.id, keep_removed=Days(0))

    for read in (store.get_object, store.verify_object):
        with pytest.raises(FileNotFoundError):
            read(released)
    assert _integrity(store) == []

    record_damage(store, released, FileNotFoundError("gone"), verifier="object verification")
    with pytest.raises(KnownDamage):
        require_sound(store, released)
    assert recorded_damage(store) == () and len(_integrity(store)) == 1
    assert check_store(store).findings == ()
    assert _integrity(store) == []

    never = ContentObjectRef((sha256(b"never stored").hexdigest(), len(b"never stored")))
    with pytest.raises(FileNotFoundError):
        store.get_object(never)
    with pytest.raises(KnownDamage):
        require_sound(store, never)
    assert [record.expected for record in damage_records(store)] == [never]


@contextmanager
def _deadline(seconds: float):
    """Fail with every thread's stack, rather than hang the suite, if the body does not return."""
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def test_a_fresh_process_reads_a_recorded_missing_receipt_a_ref_names_as_damage(tmp_path):
    """Caught: deciding whether a missing object is damage reads the Store through a summary sync whose own reads ask
    that question again, so the first read of a damaged object in a new process never returns."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    _read(store, "gain", producer, "reader-01")
    store.object_path(producer.ref).unlink()
    with pytest.raises(FileNotFoundError):
        store.get_object(producer.ref)
    receipt_summaries._studio.cache_clear()
    with _deadline(20):
        with pytest.raises(KnownDamage):
            require_sound(store, producer.ref)
        summaries = ReceiptSummaries.studio()
        summaries.sync(store)
    assert [record.expected for record in damage_records(store)] == [producer.ref]


@pytest.mark.parametrize("held", ("summary sync", "store"))
def test_whether_a_missing_object_was_removed_is_known_while_another_thread_holds_a_lock(tmp_path, held):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    (output,) = producer.receipt.products["output"]
    _release(store, producer.receipt.request.id, keep_removed=Days(0))
    lock = ReceiptSummaries.studio()._syncing if held == "summary sync" else store._exclusive_lock(create=False)
    holding, done = threading.Event(), threading.Event()

    def hold():
        with lock:
            holding.set()
            done.wait()

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        holding.wait()
        with _deadline(20):
            assert removed_missing(store, {output.content.sha256}) == {output.content.sha256}
    finally:
        done.set()
        holder.join()


def test_an_output_another_kept_result_holds_survives_its_release(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    twin = _kept_producer(store, "twin", "twin-01")
    (output,) = producer.receipt.products["output"]
    assert twin.receipt.products["output"][0].content == output.content

    planned, record = _release(store, producer.receipt.request.id)

    assert record.plan.objects == () and [ref.sha256 for ref in planned.plan.shared] == [output.content.sha256]
    assert store.object_path(_object(output)).exists()
    assert check_store(store).findings == ()


def test_an_attempts_custody_receipts_form_a_chain_that_retiring_it_removes_whole(fixture):
    store = fixture.store
    kept = _keep(fixture)
    request = fixture.producer.receipt.request.id
    _, record = _release(store, request)
    (release,) = record.plan.releases
    assert release.kept == kept.ref

    view = SuccessView(store)
    chain = (fixture.producer.ref, kept.ref, release.released)
    assert [view.read_receipt(ref).attempt for ref in chain] == ["producer-01"] * 3
    assert check_store(store).findings == () and check_store(store, attempt="producer-01").findings == ()

    selection = select_attempts(store, attempts=["reader-01", "producer-01"], selectors=("test",))
    planned = plan_retirement(store, selection)
    assert planned.refusals == ()
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert not CommittedResults(store).attempt_refs()
    assert not any(store.object_path(ref).exists() for ref in chain)
    assert check_store(store).findings == ()


def test_measuring_the_store_reads_a_released_producer_once_however_many_results_read_it(tmp_path, monkeypatch):
    """Caught: a reader's closure reading its producer's newest receipt, or its output, again for each reader."""
    reads: Counter[str] = Counter()
    original = ImmutableArtifactBlobProvider.get_object

    def get_object(self, ref):
        reads[ref.sha256] += 1
        return original(self, ref)

    monkeypatch.setattr(ImmutableArtifactBlobProvider, "get_object", get_object)

    def producer_reads(readers: int) -> dict[str, int]:
        store = ImmutableArtifactBlobProvider(tmp_path / f"store-{readers}")
        producer = _kept_producer(store, "linearisation", "producer-01")
        for index in range(readers):
            _read(store, f"gain-{index}", producer, f"reader-{index:02}")
        _, record = _release(store, producer.receipt.request.id)
        (release,) = record.plan.releases
        reads.clear()
        assert store_gaps(plan_collection(store, stated=None)) == ()
        owned = (producer.ref, release.released, *release.descriptors, *release.output)
        return {ref.sha256: reads[ref.sha256] for ref in owned}

    one, many = producer_reads(1), producer_reads(4)
    assert list(one.values()) == list(many.values()), (one, many)


def test_a_packet_of_a_reader_whose_producer_was_released_carries_its_custody_and_keeps_a_held_copy_whole(tmp_path):
    import shutil

    from feedbax.persistence.store_sync import import_packet, sync_store

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    reader = _read(store, "gain", producer, "reader-01")
    (output,) = producer.receipt.products["output"]
    keeper = ImmutableArtifactBlobProvider(shutil.copytree(store.root, tmp_path / "keeper", symlinks=True))
    _, record = _release(store, producer.receipt.request.id)
    (release,) = record.plan.releases

    packet = ImmutableArtifactBlobProvider(tmp_path / "packet")
    selection = StoreClosureRef(roots=(ReceiptRoot(receipt=reader.ref),), include_ancestry=True)
    sync_store(store, packet, selection, destination_ref="packets/export")

    for ref in (reader.ref, producer.ref, release.released, *release.descriptors):
        assert packet.object_path(ref).exists()
    assert not packet.object_path(_object(output)).exists()
    assert CommittedResults(packet).attempt_refs() == {"producer-01": release.released, "reader-01": reader.ref}
    assert check_store(packet).findings == ()

    import_packet(packet, keeper, packet_ref="packets/export", name="gain")
    assert SuccessView(keeper).attempt_ref("producer-01") == producer.ref  # Its own entry stands.
    assert keeper.object_path(_object(output)).exists()
    assert check_store(keeper).findings == ()


def test_a_release_on_a_store_that_imported_a_kept_result_advances_its_entry(tmp_path):
    from feedbax.persistence.store_sync import import_packet, sync_store

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    (output,) = producer.receipt.products["output"]
    packet = ImmutableArtifactBlobProvider(tmp_path / "packet")
    sync_store(store, packet, StoreClosureRef(roots=(ReceiptRoot(receipt=producer.ref),)), destination_ref="packets/export")
    destination = ImmutableArtifactBlobProvider(tmp_path / "destination")
    import_packet(packet, destination, packet_ref="packets/export", name="linearisation")
    assert SuccessView(destination).attempt_ref("producer-01") == producer.ref

    _, record = _release(destination, producer.receipt.request.id)

    (release,) = record.plan.releases
    assert SuccessView(destination).attempt_ref("producer-01") == release.released
    assert not destination.object_path(_object(output)).exists() and store.object_path(_object(output)).exists()
    assert check_store(destination).findings == ()


@pytest.mark.parametrize("state", ("queued", "stopping", "failed"))
def test_release_is_refused_while_a_job_that_may_still_run_reads_the_output(tmp_path, state):
    """Caught: a reader that has not started yet, is ending, or ended without success and may run again not counted
    as reading, so that the release removes the output it will read; or a finished reader still counted."""
    from feedbax.host.bindings import bindings, record_reads
    from feedbax.host.protocol import LIGHT_ENTRYPOINT
    from feedbax.host.store import Store

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    pinned = _kept_producer(store, "pinned", "pinned-01", gain=3.0)
    idle = _kept_producer(store, "idle", "idle-01", gain=4.0)
    requests = [result.receipt.request.id for result in (producer, pinned, idle)]
    host = Store(tmp_path / "host.sqlite")

    def job(job_id, request, state, *, retained=None, outcome=None):
        stored = {result.receipt.request.id: result.receipt.request for result in (producer, idle)}.get(request) or store_request(
            store, encode_request(report_request(job_id), {}),
        )
        stored = stored.model_dump(mode="json")
        request = stored["id"] if request is None else request
        launch = {"warm_entrypoint": LIGHT_ENTRYPOINT, "payload": {
            "operations": [{"request": stored, "produces": {}}], "retained": retained or {},
        }}
        return (job_id, "p", request, json.dumps(launch), "light", json.dumps({"label": f"Gain · {job_id}"}), state,
                store.read_store_id(), None if outcome is None else json.dumps(outcome))

    with host.db:
        job_rows(host.db).executemany("INSERT INTO job_rows(id, project, request, launch, slot, data, state, store_id, outcome) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                job("producer-01", requests[0], "succeeded"),
                job("idle-01", requests[2], "succeeded"),
                job("reading", None, state),
                job("pinning", None, "queued", retained={requests[1]: pinned.ref.model_dump(mode="json")}),
                job("done", None, "succeeded"),
            ],
        )
        host.db.execute(
            "UPDATE job_requests SET outcome=? WHERE job='producer-01'",
            (json.dumps({"receipt": producer.ref.model_dump(mode="json")}),),
        )
        host.db.executemany(
            "INSERT INTO edges(job, parent, request, publication, satisfied) SELECT ?1, ?2, request, '', 1 FROM job_requests WHERE job=?2",
            [("reading", "producer-01"), ("done", "idle-01")],
        )
        for reader in ("reading", "pinning"):
            row = host.get(reader)
            record_reads(host.db, reader, sole_request(row), json.loads(row["launch"]))
    planned = plan_release(
        store, Selection(selectors=("test",), attempts=(), releases=dict.fromkeys(requests, Released(None, _OUTPUT))),
        bindings=bindings(host.db, store.read_store_id()),
    )
    assert {refusal.subject: refusal.detail for refusal in planned.refusals} == {
        requests[0]: f"Gain · reading is {state} and reads this output from the Store",
        requests[1]: "Gain · pinning is queued and reads this output from the Store",
    }
    assert [release.request for release in planned.plan.releases] == [requests[2]]


def _counted_store(tmp_path, *, selected: int, rest: int, history: int):
    """A Store with ``selected`` kept results to plan for, ``rest`` other kept results each with a reader, a job ref
    and a checkpoint ref, and ``history`` superseded attempts of another result and as many earlier retirements."""
    store = ImmutableArtifactBlobProvider(tmp_path / f"store-{selected}-{rest}-{history}")
    chosen = [_kept_producer(store, f"chosen-{index}", f"chosen-{index:02}", gain=10.0 + index) for index in range(selected)]
    for index in range(rest):
        other = _kept_producer(store, f"other-{index}", f"other-{index:02}", gain=100.0 + index)
        _read(store, f"other-reader-{index}", other, f"other-reader-{index:02}")
        job = store.store_object(f"job of other-{index:02}".encode())
        for name, root in ((f"jobs/other-{index:02}", job), (f"checkpoints/other-{index:02}/tx-0", ReceiptRoot(receipt=other.ref))):
            assert store.compare_and_swap_ref(name, expected=None, replacement=StoreClosureRef(roots=(root,)).model_dump(mode="json"))
    for index in range(history):
        _kept_producer(store, "superseded", f"superseded-{index:02}", gain=1000.0 + index)
        retired = _kept_producer(store, f"retired-{index}", f"retired-{index:02}", gain=2000.0 + index)
        planned = plan_retirement(store, select_attempts(store, attempts=[retired.receipt.attempt], selectors=("test",)))
        apply_retirement(planned, planned.plan.id, reason="history", source="test", keep_removed=Days(14))
    return store, chosen


def _counted(
    monkeypatch, store: ImmutableArtifactBlobProvider, plan, kind: str,
) -> tuple[Counter[str], Counter[str]]:
    """What ``plan()``, then applying the plan it returns, read: Store objects by kind (receipt, other) and ref files
    opened. Neither lists a directory under ``refs/``: the record of the Store's refs says which there are."""
    import os
    from pathlib import Path

    from feedbax.persistence import liveness, retirement

    receipts = {ref.sha256 for ref in CommittedResults(store).attempt_refs().values()}
    refs = store.root / "refs"
    reads: Counter[str] = Counter()
    original_object = ImmutableArtifactBlobProvider.get_object
    original_ref = retirement.read_ref_file
    original_document = liveness._read_store_document
    original = {name: getattr(os, name) for name in ("scandir", "listdir")}

    def get_object(self, ref):
        reads["receipt" if ref.sha256 in receipts else "object"] += 1
        return original_object(self, ref)

    def read_ref_file(*args, **kwargs):
        reads["ref"] += 1
        return original_ref(*args, **kwargs)

    def read_document(path):
        if Path(path).is_relative_to(refs):
            reads["ref"] += 1
        return original_document(path)

    def under_refs(name):
        def call(path=".", *args, **kwargs):
            if isinstance(path, (str, os.PathLike)) and Path(path).is_relative_to(refs):
                reads["refs listed"] += 1
            return original[name](path, *args, **kwargs)
        return call

    monkeypatch.setattr(ImmutableArtifactBlobProvider, "get_object", get_object)
    monkeypatch.setattr(retirement, "read_ref_file", read_ref_file)
    monkeypatch.setattr(liveness, "_read_store_document", read_document)
    for name in original:
        monkeypatch.setattr(os, name, under_refs(name))
    try:
        planned = plan()
        assert planned.refusals == (), planned.refusals
        counted = Counter(reads)
        reads.clear()
        apply_retirement(planned, planned.plan.id, reason="counted", source="test", keep_removed=Days(14))
        applied = Counter(reads)
        assert counted["refs listed"] == applied["refs listed"] == 0, (counted, applied)
        return counted, applied
    finally:
        monkeypatch.undo()


def _plan_reads(tmp_path, monkeypatch, kind: str, **sizes: int) -> tuple[Counter[str], Counter[str]]:
    """What planning, then applying, the release (``kind`` "release") or the retirement ("retire") of the selected
    results reads, with the receipt summaries warm."""
    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    store, chosen = _counted_store(tmp_path, **sizes)
    summaries = ReceiptSummaries(tmp_path / f"cache-{kind}-{'-'.join(map(str, sizes.values()))}")
    if kind == "release":
        selection = Selection(selectors=("test",), attempts=(), releases={item.receipt.request.id: Released(None, _OUTPUT) for item in chosen})

        def plan():
            return plan_release(store, selection, summaries=summaries)
    else:
        selection = select_attempts(store, attempts=[item.receipt.attempt for item in chosen], selectors=("test",))

        def plan():
            return plan_retirement(store, selection, summaries=summaries)
    plan()
    return _counted(monkeypatch, store, plan, kind)


def _sync_reads(tmp_path, monkeypatch, **sizes: int) -> tuple[Counter[str], Counter[str]]:
    """What a sync of the record reads after one publish into a Store whose record was synced before it, then what a
    second sync reads: ref files opened, directories under ``refs/`` listed, and receipts opened."""
    import os
    from pathlib import Path

    from feedbax.persistence import receipt_summaries
    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    store, _ = _counted_store(tmp_path, **sizes)
    summaries = ReceiptSummaries(tmp_path / f"cache-{'-'.join(map(str, sizes.values()))}")
    summaries.sync(store)
    published = _kept_producer(store, "published", "published-01", gain=7.0)
    receipts = {ref.sha256 for ref in CommittedResults(store).attempt_refs().values()}
    refs = store.root / "refs"
    reads: Counter[str] = Counter()
    original_object = ImmutableArtifactBlobProvider.get_object
    original_document = receipt_summaries._read_store_document
    original_listings = {name: getattr(os, name) for name in ("scandir", "listdir")}

    def get_object(self, ref):
        if ref.sha256 in receipts:
            reads["receipt"] += 1
        return original_object(self, ref)

    def read_document(path):
        reads["ref"] += 1
        return original_document(path)

    def listing(name):
        def call(path=".", *args, **kwargs):
            if Path(path).is_relative_to(refs):
                reads["refs listed"] += 1
            return original_listings[name](path, *args, **kwargs)
        return call

    monkeypatch.setattr(ImmutableArtifactBlobProvider, "get_object", get_object)
    monkeypatch.setattr(receipt_summaries, "_read_store_document", read_document)
    for name in original_listings:
        monkeypatch.setattr(os, name, listing(name))
    try:
        summaries.sync(store)
        first = Counter(reads)
        reads.clear()
        summaries.sync(store)
        second = Counter(reads)
    finally:
        monkeypatch.undo()
    assert summaries.attempt_receipts(str(store.root))["published-01"] == published.ref
    return first, second


@pytest.mark.parametrize("varied", ("rest", "history"))
def test_a_sync_after_one_publish_reads_what_the_publish_moved_and_the_next_reads_nothing(tmp_path, monkeypatch, varied):
    """Caught: a sync of the record that lists or reads every ref of the Store, or summarises again receipts it
    summarised before, so that its cost grows with the Store's other results or its history; or a second sync with
    nothing new that reads anything. A publish moves its attempt ref and its run ref and names one new receipt."""
    small = dict(selected=1, rest=1, history=1)
    first, second = _sync_reads(tmp_path / "small", monkeypatch, **small)
    assert first == Counter(ref=2, receipt=1) and second == Counter(), (first, second)
    larger = _sync_reads(tmp_path / "larger", monkeypatch, **(small | {varied: 6}))
    assert larger == (first, second), (first, second, larger)


def test_the_record_keeps_each_file_a_result_recorded_with_its_digest_and_whether_it_was_settled(tmp_path):
    """Caught: a file recorded both with a digest and as indeterminate kept as one of the two, a file the evidence
    continues from left out, or a Feedbax file kept as one outside Feedbax."""
    from datetime import timedelta

    from feedbax.contracts.code_validity import (
        AttemptProvenance, CodeTrace, FileSnapshot, ReceiptEvidence, SourcePath,
    )
    from feedbax.persistence.evidence import stage_evidence, store_execution_evidence
    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    started = datetime(2026, 1, 1, tzinfo=UTC)
    provenance = AttemptProvenance(
        feedbax_commit="witness", feedbax_dirty=False, lock_sha256=None, platform="cpu",
        started_at=started, ended_at=started + timedelta(hours=1),
    )
    data, settled, unread, own = (
        SourcePath(scope="project", path="data.csv"), SourcePath(scope="project", path="settled.csv"),
        SourcePath(scope="project", path="unread.csv"), SourcePath(scope="feedbax", path="own.py"),
    )

    def trace(files, indeterminate, prefixes=()):
        return CodeTrace(
            sources=(), registry=(), environment={}, indeterminate=(), files=files,
            indeterminate_files=indeterminate, prefixes=prefixes,
        )

    earlier = store_execution_evidence(store, ReceiptEvidence(
        attempt="report-01", provenance=provenance, trace=trace((FileSnapshot(path=settled, sha256="a" * 64),), ()),
    ))
    staged = stage_evidence(store, ReceiptEvidence(attempt="report-01", provenance=provenance, trace=trace(
        (FileSnapshot(path=data, sha256="b" * 64), FileSnapshot(path=own, sha256="c" * 64)), (data, unread),
        (earlier,),
    )))
    request = store_request(store, encode_request(report_request("files"), {}))
    _, bindings = SuccessView(store).bind(request)
    summary = document_product(store, "summary", json.dumps({"kind": "files"}).encode())
    published = SuccessView(store).publish_bound(
        request, attempt="report-01", bindings=bindings, execution_evidence=staged, products={"report": (summary,)},
    )

    files = ReceiptSummaries(tmp_path / "cache").get(ReceiptClosure(store), published.ref).files
    assert files == {(data, "b" * 64, True), (unread, None, True), (settled, "a" * 64, False)}, files


@pytest.mark.parametrize("kind", ("release", "retire"))
@pytest.mark.parametrize("varied", ("rest", "history"))
def test_a_plan_and_its_apply_read_only_what_the_selected_results_need(tmp_path, monkeypatch, kind, varied):
    """Caught: planning or applying the release or retirement of results reading, for each other result, ref or
    earlier attempt or retirement of the Store, its receipt, its objects or its ref file, or listing the refs, which
    the record of the Store's refs answers. Its reads may grow with the number of selected results only."""
    small = dict(selected=1, rest=1, history=1)
    one = _plan_reads(tmp_path, monkeypatch, kind, **small)
    larger = _plan_reads(tmp_path, monkeypatch, kind, **(small | {varied: 6}))
    assert larger == one, (one, larger)


@pytest.mark.parametrize("kind", ("release", "retire"))
def test_a_plans_reads_grow_with_the_selected_results(tmp_path, monkeypatch, kind):
    """The control for the test above: the reads it compares grow with what is selected."""
    one = _plan_reads(tmp_path, monkeypatch, kind, selected=1, rest=1, history=1)
    more = _plan_reads(tmp_path, monkeypatch, kind, selected=4, rest=1, history=1)
    assert more[0]["receipt"] > one[0]["receipt"], (one, more)


def test_a_cold_plan_reads_each_committed_receipt_once_and_the_next_reads_none(tmp_path, monkeypatch):
    """Caught: summaries not kept between plans, or a summary read again for each lookup that needs it."""
    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    store, chosen = _counted_store(tmp_path, selected=2, rest=3, history=2)
    receipts = {ref.sha256 for ref in CommittedResults(store).attempt_refs().values()}
    selected = {item.ref.sha256 for item in chosen}
    selection = Selection(selectors=("test",), attempts=(), releases={item.receipt.request.id: Released(None, _OUTPUT) for item in chosen})
    reads: Counter[str] = Counter()
    original = ImmutableArtifactBlobProvider.get_object

    def get_object(self, ref):
        reads[ref.sha256] += 1
        return original(self, ref)

    monkeypatch.setattr(ImmutableArtifactBlobProvider, "get_object", get_object)
    plan_release(store, selection, summaries=ReceiptSummaries(tmp_path / "cache"))
    assert {digest: reads[digest] for digest in receipts} == dict.fromkeys(receipts, 1)
    reads.clear()
    plan_release(store, selection, summaries=ReceiptSummaries(tmp_path / "cache"))
    assert {digest: reads[digest] for digest in receipts - selected} == dict.fromkeys(receipts - selected, 0)


@pytest.mark.parametrize("chosen", (
    ("release", ("linearisation",)), ("release", ("unique",)), ("release", ("linearisation", "twin")),
    ("retire", ("unique-01",)), ("retire", ("reader-02",)), ("retire", ("reader-02", "twin-01")),
))
def test_the_summary_lookup_keeps_exactly_what_a_forward_walk_reaches(tmp_path, chosen):
    """Caught: a summary that misses an object its receipt names, or a lookup that misses a holder, so that a plan
    removes an object a root that stays still reaches, or keeps one none does.

    The Store shares objects: a twin keeps the same output, a rerun of the producer's request keeps it again, readers
    read the rerun and the twin, a packet imported into the Store holds the first reader, and the first reader's job
    ref names the unique result's request. A copy of the Store applies each plan; a forward walk of the copy's roots
    must reach every object the plan kept and none it removed."""
    from feedbax.persistence.store_sync import import_packet, sync_store

    kind, names = chosen
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    rerun = _kept_producer(store, "linearisation", "producer-02")
    assert rerun.receipt.supersedes == producer.ref
    twin = _kept_producer(store, "twin", "twin-01")
    unique = _kept_producer(store, "unique", "unique-01", gain=5.0)
    reader = _read(store, "gain", rerun, "reader-01")
    _read(store, "twin-gain", twin, "reader-02")
    packet = ImmutableArtifactBlobProvider(tmp_path / "packet")
    selection = StoreClosureRef(roots=(ReceiptRoot(receipt=reader.ref),), include_ancestry=True)
    sync_store(store, packet, selection, destination_ref="packets/export")
    import_packet(packet, store, packet_ref="packets/export", name="reader")
    job = StoreClosureRef(roots=(unique.receipt.request.object,)).model_dump(mode="json")
    assert store.compare_and_swap_ref("jobs/reader-01", expected=None, replacement=job)
    titles = {"linearisation": rerun, "twin": twin, "unique": unique}
    if kind == "release":
        _matches_walk(tmp_path, store, releases=[titles[name].receipt.request.id for name in names])
    else:
        _matches_walk(tmp_path, store, attempts=list(names))


def _matches_walk(
    tmp_path, store: ImmutableArtifactBlobProvider, *, releases: list[str] = (), attempts: list[str] = (),
) -> tuple[set[str], set[str]]:
    """Plan the release of ``releases`` or the retirement of ``attempts`` and apply it to a copy of the Store; assert
    that a forward walk of the copy's roots reaches every object the plan kept and none it removed. The objects
    removed and kept."""
    import shutil

    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    summaries = ReceiptSummaries(tmp_path / "cache")

    def plan(at: ImmutableArtifactBlobProvider):
        if releases:
            selection = Selection(selectors=("test",), attempts=(), releases=dict.fromkeys(releases, Released(None, _OUTPUT)))
            return plan_release(at, selection, summaries=summaries)
        return plan_retirement(at, select_attempts(at, attempts=list(attempts), selectors=("test",)), summaries=summaries)

    planned = plan(store)
    assert planned.refusals == (), planned.refusals
    copy = ImmutableArtifactBlobProvider(shutil.copytree(store.root, tmp_path / "copy", symlinks=True))
    record = apply_retirement(plan(copy), planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    reached = held(copy)
    removed = {ref.sha256 for ref in record.plan.objects}
    kept = {ref.sha256 for ref in record.shared}
    assert removed | kept and not removed & reached, removed & reached
    assert kept == (removed | kept) & reached, kept ^ ((removed | kept) & reached)
    assert check_store(copy).findings == ()
    return removed, kept


def test_a_retired_result_leaves_the_content_input_and_evidence_another_result_shares(tmp_path):
    """Caught: a summary that indexes a receipt's products but not what it holds itself (a content input that no
    producer holds, or execution evidence such as its source list), so that retiring one of two results that share
    them removes them from under the other."""
    from datetime import timedelta

    from feedbax.contracts.code_validity import AttemptProvenance, CodeTrace, ReceiptEvidence, SourcePath, SourceSnapshot
    from feedbax.persistence.evidence import stage_evidence

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    source = store.store_object(b"def used(): return 1\n")
    trace = CodeTrace(
        sources=(SourceSnapshot(path=SourcePath(scope="project", path="used.py"), content=source, entered=("used",)),),
        registry=(), files=(), environment={}, indeterminate=(),
    )
    shared = store.store_object(b"a content input both results read")
    started = datetime(2026, 1, 1, tzinfo=UTC)

    def publish(title: str, attempt: str) -> PublishedSuccess:
        reference = ContentRef(sha256=shared.sha256, size=shared.size_bytes)
        request = store_request(store, encode_request(
            report_request(title), {"data": (InputMember(reference=reference),)},
        ))
        _, bindings = SuccessView(store).bind(request)
        staged = stage_evidence(store, ReceiptEvidence(attempt=attempt, trace=trace, provenance=AttemptProvenance(
            feedbax_commit="witness", feedbax_dirty=False, lock_sha256=None, platform="cpu",
            started_at=started, ended_at=started + timedelta(hours=1),
        )))
        summary = document_product(store, "summary", json.dumps({"kind": title}).encode())
        return SuccessView(store).publish_bound(
            request, attempt=attempt, bindings=bindings, execution_evidence=staged, products={"report": (summary,)},
        )

    first, second = publish("first", "first-01"), publish("second", "second-01")
    both = {ref.sha256 for ref in ReceiptClosure(store).parts(first.ref).own} & {
        ref.sha256 for ref in ReceiptClosure(store).parts(second.ref).own
    }
    assert {shared.sha256, source.sha256} <= both
    removed, kept = _matches_walk(tmp_path, store, attempts=["first-01"])
    assert {shared.sha256, source.sha256} <= kept and first.ref.sha256 in removed


@pytest.mark.parametrize("manifest", ("own", "other"))
def test_a_release_drops_an_output_its_own_manifest_row_names_and_keeps_one_another_row_names(tmp_path, manifest):
    """Caught: the released result's own manifest row counted as a holder, so that no release of a result with one
    drops anything; or another manifest's row not counted, so that a release drops what it names."""
    import sqlite3
    from contextlib import closing

    from feedbax.contracts.manifest import training_run_manifest_id
    from feedbax.persistence.manifest_index import connect_index

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _kept_producer(store, "linearisation", "producer-01")
    (output,) = producer.receipt.products["output"]
    database = store.root / "index" / "feedbax.sqlite"
    database.parent.mkdir(parents=True, exist_ok=True)
    connect_index(database).close()
    row = training_run_manifest_id("producer-01" if manifest == "own" else "other-01")
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            "INSERT INTO artifacts VALUES (?, 'output', 'output', NULL, ?, 'application/octet-stream', ?, 'local', NULL)",
            (row, output.content.sha256, output.content.size),
        )

    planned, record = _release(store, producer.receipt.request.id)

    assert (_object(output) in record.plan.objects) is (manifest == "own")
    assert (_object(output) in record.shared) is (manifest == "other")
