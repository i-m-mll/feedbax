"""A receipt can name a product the Store does not hold; the Store's walkers take only what it holds."""

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import INDEX_REF, NotKeptProduct, Product, decode_success_index, keeps
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef, InputMember, ProductRef
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import encode_dataset, publish_dataset
from feedbax.persistence.reachability import measure_store
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView, store_request
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.retirement import apply_retirement, plan_retirement, select_attempts
from feedbax.persistence.store_check import check_store
from scripts.proofs.effective_binding_witness import document_product, report_request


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
    request = store_request(store, encode_request(report_request(title), {"data": (InputMember(key="data", reference=reference),)}))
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


def test_the_walkers_take_the_descriptor_and_not_the_bytes(fixture):
    closure = ReceiptClosure(fixture.store).walk(
        StoreClosureRef(roots=(ReceiptRoot(receipt=fixture.reader.ref),), include_ancestry=True),
    )
    digests = {ref.sha256 for ref in closure}
    assert fixture.descriptor.sha256 in digests and fixture.dataset.sha256 not in digests

    assert check_store(fixture.store).findings == ()
    assert check_store(fixture.store, attempt="reader-01").findings == ()

    measured = measure_store(fixture.store, now=datetime.now(UTC), keep_superseded_days=0)
    assert measured.gaps == () and measured.eligible_digests == ()


def test_retiring_a_not_kept_result_removes_its_receipt(fixture):
    store = fixture.store
    selection = select_attempts(store, attempts=["reader-01", "producer-01"], selectors=("test",))
    planned = plan_retirement(store, selection)
    assert planned.refusals == ()
    apply_retirement(planned, planned.plan.id, reason="test", source="test")
    index = decode_success_index(store.read_ref(INDEX_REF))
    assert not index.attempts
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
    return SuccessView(fixture.store).keep(fixture.producer.ref)


def test_a_kept_receipt_is_the_same_attempt_and_its_not_kept_receipt_stays_committed(fixture):
    store = fixture.store
    title = "bound-before-keep"
    reference = ProductRef(request_id=fixture.producer.receipt.request.id, role="output")
    request = store_request(store, encode_request(report_request(title), {"data": (InputMember(key="data", reference=reference),)}))
    _, bound = SuccessView(store).bind(request)

    kept = _keep(fixture)

    not_kept = fixture.producer.receipt
    assert kept.receipt.supersedes == fixture.producer.ref
    assert kept.receipt.model_copy(update={"products": not_kept.products, "supersedes": not_kept.supersedes}) == not_kept
    assert all(isinstance(product, Product) for product in kept.receipt.products["output"])
    view = SuccessView(store)
    assert view.attempt_ref("producer-01") == kept.ref and view.authored_ref(not_kept.request.id) == kept.ref
    assert view.read_receipt(fixture.producer.ref) == not_kept
    assert SuccessView(store).keep(kept.ref) == kept

    summary = document_product(store, "summary", json.dumps({"kind": title}).encode())
    late = SuccessView(store).publish_bound(request, attempt="reader-02", products={"report": (summary,)}, bindings=bound)
    assert late.receipt.inputs["data"][0].selection.receipt == fixture.producer.ref

    assert check_store(store).findings == ()
    assert check_store(store, attempt="producer-01").findings == ()
    measured = measure_store(store, now=datetime.now(UTC), keep_superseded_days=1)
    assert measured.gaps == ()
    names = {root.name for root in measured.roots}
    assert {"success:producer-01", "superseded-success:producer-01"} <= names


def test_retiring_a_kept_result_removes_both_its_receipts(fixture):
    store = fixture.store
    kept = _keep(fixture)
    selection = select_attempts(store, attempts=["reader-01", "producer-01"], selectors=("test",))
    planned = plan_retirement(store, selection)
    assert planned.refusals == ()
    apply_retirement(planned, planned.plan.id, reason="test", source="test")
    index = decode_success_index(store.read_ref(INDEX_REF))
    assert not index.attempts and not index.supersession_times
    assert not store.object_path(fixture.producer.ref).exists() and not store.object_path(kept.ref).exists()
    assert check_store(store).findings == ()


def test_no_other_receipt_of_an_attempt_stays_committed(fixture):
    kept = _keep(fixture)
    other = kept.receipt.model_copy(update={"excluded": {"data": ("x",)}})
    assert not keeps(kept.receipt, fixture.producer.ref, other)
    assert not keeps(kept.receipt, kept.ref, fixture.producer.receipt)


def test_store_check_reports_a_supersession_time_for_a_receipt_the_index_does_not_commit(fixture):
    store = fixture.store
    _keep(fixture)
    assert check_store(store).findings == ()
    value = store.read_ref(INDEX_REF)
    stray = "ab" * 32
    (when,) = value["supersession_times"].values()
    times = {**value["supersession_times"], stray: when}
    assert store.compare_and_swap_ref(INDEX_REF, expected=value, replacement={**value, "supersession_times": times})
    (finding,) = check_store(store).findings
    assert (finding.code, finding.address) == ("uncommitted_supersession_time", stray)
