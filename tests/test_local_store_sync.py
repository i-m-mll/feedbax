from datetime import UTC, datetime, timedelta
import errno
from multiprocessing import get_context
import os
from pathlib import Path

import pytest
from tests.support.store_damage import writable_store_object

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import read_attempt_ref, success_content_ref
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import (
    InputMember,
    LastMember,
    NamedMember,
    ProductRef,
    SlotMember,
)
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults, attempt_ref_name, attempt_value
from feedbax.persistence.effective_success import PublicationConflict, SuccessView, run_ref_name, store_request
from feedbax.persistence.liveness import plan_collection
from tests.support.store_walk import held, store_gaps
from feedbax.persistence.store_sync import collect_success, collect_success_evidence, sync_store
from scripts.proofs.effective_binding_witness import document_product, report_request
from tests.support.hang import HANG_SECONDS


def _interrupt_after_clone(
    source_root: Path, destination_root: Path, closure: StoreClosureRef, marker: Path
) -> None:
    class InterruptedStore(ImmutableArtifactBlobProvider):
        def _clone_object_from(self, source, object_ref):
            if super()._clone_object_from(source, object_ref):
                marker.write_text(object_ref.model_dump_json())
                os._exit(74)
            return False

    sync_store(
        ImmutableArtifactBlobProvider(source_root),
        InterruptedStore(destination_root),
        closure,
        destination_ref="packets/ancestry",
    )


def test_recomputed_receipt_exports_after_an_old_format_and_interrupted_publication(tmp_path, monkeypatch):
    source = ImmutableArtifactBlobProvider(tmp_path / "source")
    destination = ImmutableArtifactBlobProvider(tmp_path / "destination")
    request = store_request(source, encode_request(report_request("current-format"), {}))
    product = document_product(source, "report", b'{"kind":"report"}')
    products = {"report": (product,)}
    original = SuccessView(source).publish(request, attempt="old", products=products)
    old_bytes = canonical_json_v2_bytes(original.receipt.model_dump(mode="json") | {
        "schema_version": "feedbax.proof.effective-success.v1",
    })
    old_ref = source.store_object(old_bytes)
    locator = run_ref_name(request.id)
    attempt = attempt_ref_name("old")
    held = read_attempt_ref(source.read_ref(attempt))
    assert source.compare_and_swap_ref(
        attempt, expected=held.model_dump(mode="json"), replacement=attempt_value(old_ref, held.accepted),
    )
    assert source.compare_and_swap_ref(
        locator, expected=source.read_ref(locator),
        replacement=StoreClosureRef(roots=(ReceiptRoot(receipt=old_ref),)).model_dump(mode="json"),
    )

    compare_and_swap = ImmutableArtifactBlobProvider.compare_and_swap_ref

    def interrupt_run_ref(store, name, **mutation):
        if name == locator:
            raise InterruptedError("Run ref publication interrupted")
        return compare_and_swap(store, name, **mutation)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(ImmutableArtifactBlobProvider, "compare_and_swap_ref", interrupt_run_ref)
        with pytest.raises(InterruptedError):
            SuccessView(source).publish_bound(request, attempt="new", products=products, bindings={})

    result = SuccessView(source).publish_bound(request, attempt="new", products=products, bindings={})
    assert source.get_object(old_ref) == old_bytes
    assert source.read_ref(locator) == StoreClosureRef(roots=(ReceiptRoot(receipt=result.ref),)).model_dump(mode="json")
    collected = collect_success(source, destination, result.ref, attempt="new", request_id=request.id)
    assert collected.receipt.products == products
    assert destination.get_object(success_content_ref(collected.receipt.products["report"][0].content)) == b'{"kind":"report"}'


@pytest.mark.real_process("A sync process interrupted midway must leave a Store that a later sync completes.")
def test_selected_receipt_sync_survives_interruption(tmp_path):
    source = ImmutableArtifactBlobProvider(tmp_path / "source")
    destination = ImmutableArtifactBlobProvider(tmp_path / "destination")
    producer = store_request(
        source, encode_request(report_request("sync-producer"), {})
    )
    kept, sibling, last = (
        document_product(source, name, f'{{"kind":"fixture","id":"{name}"}}'.encode())
        for name in ("kept", "sibling", "last")
    )
    original = SuccessView(source).publish(
        producer, attempt="producer-01", products={"products": (kept, sibling, last)}
    )
    consumer = store_request(
        source,
        encode_request(
            report_request("sync-consumer"),
            {
                "documents": tuple(
                    InputMember(
                        key=key,
                        reference=ProductRef(request_id=producer.id, role="products", select=rule),
                    )
                    for key, rule in (
                        ("first", NamedMember(member="kept")),
                        ("last", LastMember()),
                    )
                )
            },
        ),
    )
    report = document_product(source, "report", b'{"kind":"report"}')
    result = SuccessView(source).publish(
        consumer, attempt="consumer-01", products={"reports": (report, sibling)}
    )
    latest = SuccessView(source).publish(
        producer, attempt="producer-02", products={"products": (sibling,)}
    )
    assert SuccessView(source).authored(producer.id) == latest

    product = ProductRef(
        request_id=consumer.id, role="reports", select=NamedMember(member="report")
    )
    root = ReceiptRoot(receipt=result.ref, product=product)
    selected = StoreClosureRef(roots=(root,))
    report_ref = success_content_ref(report.content)
    selected_refs = (result.ref, consumer.object, *consumer.documents, report_ref)
    try:
        initial = sync_store(source, destination, selected, destination_ref="packets/selected")
    except OSError as error:
        if error.errno != errno.ENOTSUP:
            raise
        pytest.skip("test volume does not support copy-on-write cloning")
    assert (initial.cloned, initial.reused) == (len(selected_refs), 0)
    for ref in selected_refs:
        assert destination.get_object(ref) == source.get_object(ref)
    with pytest.raises(FileNotFoundError):
        destination.verify_object(original.ref)

    ancestry = StoreClosureRef(roots=(root,), include_ancestry=True)
    marker = tmp_path / "first-clone.json"
    child = get_context("spawn").Process(
        target=_interrupt_after_clone, args=(source.root, destination.root, ancestry, marker)
    )
    child.start()
    try:
        child.join(HANG_SECONDS)
        assert child.exitcode == 74
    finally:
        if child.is_alive():
            child.kill()
            child.join(HANG_SECONDS)
    first_clone = ContentObjectRef.model_validate_json(marker.read_bytes())
    assert first_clone not in selected_refs
    assert destination.get_object(first_clone) == source.get_object(first_clone)
    assert destination.read_ref("packets/ancestry") is None

    ancestor_refs = (
        original.ref,
        producer.object,
        *producer.documents,
        success_content_ref(kept.content),
        success_content_ref(last.content),
    )
    closure_refs = selected_refs + ancestor_refs
    retry = sync_store(source, destination, ancestry, destination_ref="packets/ancestry")
    assert (retry.cloned, retry.reused) == (len(ancestor_refs) - 1, len(selected_refs) + 1)
    for ref in closure_refs:
        assert destination.get_object(ref) == source.get_object(ref)
        src, dst = source.object_path(ref).stat(), destination.object_path(ref).stat()
        assert src.st_ino != dst.st_ino and src.st_nlink == dst.st_nlink == 1
        assert not (src.st_mode | dst.st_mode) & 0o222
    for ref in (latest.ref, success_content_ref(sibling.content)):
        with pytest.raises(FileNotFoundError):
            destination.verify_object(ref)

    carried = CommittedResults(destination)
    assert carried.attempt_refs() == {"producer-01": original.ref, "consumer-01": result.ref}
    assert carried.authored_ref(producer.id) is None and carried.authored_ref(consumer.id) is None
    original_report = source.object_path(report_ref)
    original_report.chmod(0o600)
    imported = sync_store(destination, source, "packets/ancestry", destination_ref="imported")
    assert imported.closure == ancestry
    assert imported.cloned == 0 and imported.reused == len(closure_refs)
    assert not original_report.stat().st_mode & 0o222
    assert {ref.sha256 for ref in closure_refs} <= held(destination)
    collection = plan_collection(destination, stated=None, now=datetime.now(UTC) + timedelta(days=30))
    assert not store_gaps(collection) and not collection.unreferenced and not collection.due

    report_path = destination.object_path(report_ref)
    report_bytes = source.get_object(report_ref)
    with writable_store_object(report_path):
        report_path.write_bytes(b"x" * len(report_bytes))
    with pytest.raises(ArtifactBlobIntegrityError, match=report_ref.sha256):
        sync_store(destination, source, "packets/ancestry", destination_ref="corrupt-source")
    assert source.read_ref("corrupt-source") is None
    repaired = sync_store(source, destination, ancestry, destination_ref="packets/repaired")
    assert repaired.cloned == 1
    assert destination.get_object(report_ref) == report_bytes

    sibling_ref = success_content_ref(sibling.content)
    with writable_store_object(source.object_path(sibling_ref)) as path:
        path.write_bytes(b"x" * sibling_ref.size_bytes)
    whole_receipt = StoreClosureRef(roots=(ReceiptRoot(receipt=result.ref),))
    with pytest.raises(ArtifactBlobIntegrityError):
        sync_store(
            source,
            destination,
            whole_receipt,
            destination_ref="packets/selected",
            expected=selected,
        )
    assert destination.read_ref("packets/selected") == selected.model_dump(mode="json")
    with pytest.raises(FileNotFoundError):
        destination.verify_object(sibling_ref)

    slot = ProductRef(request_id=producer.id, role="products", select=SlotMember(slot="model"))
    unsupported = StoreClosureRef(roots=(ReceiptRoot(receipt=original.ref, product=slot),))
    with pytest.raises(ValueError, match="Unsupported product selector 'slot'"):
        sync_store(source, destination, unsupported, destination_ref="packets/unsupported")
    assert destination.read_ref("packets/unsupported") is None

    tree = source.store_tree_members({"model": source.store_object(b"model tree member")})
    direct_tree = StoreClosureRef(roots=(tree,))
    result = sync_store(source, destination, direct_tree, destination_ref="packets/tree")
    assert (result.cloned, result.reused) == (2, 0)
    assert destination.get_tree(tree) == source.get_tree(tree)
    [member] = destination.get_tree(tree).files
    assert destination.get_object(member.object) == b"model tree member"


def test_collected_success_preserves_exact_receipts_and_destination_tips(tmp_path):
    source = ImmutableArtifactBlobProvider(tmp_path / "source")

    class InterruptedStore(ImmutableArtifactBlobProvider):
        def _clone_object_from(self, source, object_ref):
            if super()._clone_object_from(source, object_ref):
                raise InterruptedError("transfer interrupted after clone")
            return False

    destination = ImmutableArtifactBlobProvider(tmp_path / "destination")
    producer = store_request(
        source, encode_request(report_request("collect-producer"), {})
    )
    selected = document_product(source, "selected", b'{"kind":"selected"}')
    sibling = document_product(source, "sibling", b'{"kind":"other"}')
    exact = SuccessView(source).publish(
        producer, attempt="producer-1", products={"reports": (selected, sibling)},
    )
    consumer = store_request(source, encode_request(
        report_request("collect-consumer"),
        {"reports": (InputMember(reference=ProductRef(
            request_id=producer.id, role="reports", select=NamedMember(member="selected"),
        )),)},
    ))
    first = SuccessView(source).publish(
        consumer, attempt="consumer-1", products={"reports": (selected,)},
    )
    second = SuccessView(source).publish(
        consumer, attempt="consumer-2", products={"reports": (selected,)},
    )
    latest = SuccessView(source).publish(
        producer, attempt="producer-2", products={"reports": (sibling,)},
    )

    try:
        with pytest.raises(InterruptedError, match="transfer interrupted after clone"):
            collect_success(
                source, InterruptedStore(destination.root), second.ref,
                attempt="consumer-2", request_id=consumer.id,
            )
    except OSError as error:
        if error.errno != errno.ENOTSUP:
            raise
        pytest.skip("test volume does not support copy-on-write cloning")
    assert not CommittedResults(destination).attempt_refs()

    assert collect_success(source, destination, second.ref, attempt="consumer-2", request_id=consumer.id) == second
    installed = SuccessView(destination)
    assert installed.read_attempt("producer-1") == exact
    assert installed.read_attempt("producer-2") is None
    assert installed.authored(producer.id) is None
    assert installed.read_attempt("consumer-1") is None
    assert installed.authored(consumer.id) == second
    assert destination.get_object(second.ref) == source.get_object(second.ref)

    assert collect_success(source, destination, latest.ref, attempt="producer-2", request_id=producer.id) == latest
    assert collect_success_evidence(
        source, destination, exact.ref, attempt="producer-1", request_id=producer.id,
    ) == exact
    assert SuccessView(destination).authored(producer.id) == latest
    with pytest.raises(PublicationConflict, match="different authored success"):
        collect_success(source, destination, first.ref, attempt="consumer-1", request_id=consumer.id)
    assert SuccessView(destination).authored(consumer.id) == second
    assert not store_gaps(plan_collection(destination, stated=None))

    corrupted = ImmutableArtifactBlobProvider(tmp_path / "corrupted")
    sibling_ref = success_content_ref(sibling.content)
    with writable_store_object(source.object_path(sibling_ref)) as path:
        path.write_bytes(b"x" * sibling_ref.size_bytes)
    with pytest.raises(ArtifactBlobIntegrityError, match=sibling_ref.sha256):
        collect_success(source, corrupted, second.ref, attempt="consumer-2", request_id=consumer.id)
    assert not CommittedResults(corrupted).attempt_refs()
