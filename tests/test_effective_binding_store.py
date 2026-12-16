from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import json
from multiprocessing import get_context
import os
from pathlib import Path

import pytest
from tests.support.store_damage import writable_store_object

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults, attempt_ref_name
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.liveness import plan_collection
from tests.support.store_walk import store_gaps
from scripts.proofs.effective_binding_witness import prepare
from tests.support.hang import HANG_SECONDS


SUPPLIER = b'{"kind":"EvaluationRunManifest","id":"evaluation-1"}'
ANALYSIS = b'{"kind":"AnalysisRunManifest","id":"analysis-1"}'


def _interrupt_before_its_attempt_ref(root: Path, marker: Path, request, products) -> None:
    class InterruptedStore(ImmutableArtifactBlobProvider):
        def compare_and_swap_ref(self, name, *, expected, replacement):
            assert name == attempt_ref_name("interrupted")
            marker.write_text(json.dumps(replacement["receipt"]))
            os._exit(73)

    SuccessView(InterruptedStore(root)).publish(request, attempt="interrupted", products=products)


@pytest.mark.real_process("A spawned process interrupted before its attempt ref and a competing publisher must leave one commit point.")
def test_interruption_and_competing_publication_have_one_commit_point(tmp_path):
    root = tmp_path / "store"
    store = ImmutableArtifactBlobProvider(root)
    case = prepare(store, SUPPLIER, ANALYSIS)
    original_bytes = store.get_object(case.original.ref)
    original_request = store.get_object(case.original.receipt.request.object)
    before = CommittedResults(store).attempt_refs()
    marker = tmp_path / "interrupted-receipt.json"
    products = case.original.receipt.products
    process = get_context("spawn").Process(
        target=_interrupt_before_its_attempt_ref,
        args=(root, marker, case.rule, products),
    )
    process.start()
    try:
        process.join(HANG_SECONDS)
        assert process.exitcode == 73
    finally:
        if process.is_alive():
            process.kill()
            process.join(HANG_SECONDS)
    staged = ContentObjectRef.model_validate_json(marker.read_bytes())
    reopened = SuccessView(ImmutableArtifactBlobProvider(root))
    assert reopened.store.get_object(staged)
    assert CommittedResults(reopened.store).attempt_refs() == before
    assert reopened.authored(case.rule.id) == case.original
    with pytest.raises(ValueError):
        reopened.read_success(staged)

    other = SuccessView(ImmutableArtifactBlobProvider(root))
    race_started = datetime.now(UTC)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(reopened.publish, case.rule, attempt="candidate-01", products=products)
        second = workers.submit(other.publish, case.rule, attempt="candidate-02", products=products)
        results = {result.receipt.attempt: result for result in (first.result(), second.result())}
    latest = SuccessView(ImmutableArtifactBlobProvider(root))
    winner = latest.authored(case.rule.id)
    [earlier] = [result for result in results.values() if result != winner]
    assert winner.receipt.supersedes == earlier.ref and earlier.receipt.supersedes == case.original.ref
    assert latest.read_success(case.original.ref) == case.original
    assert latest.read_success(earlier.ref) == earlier
    with pytest.raises(ValueError):
        latest.publish(case.rule, attempt=case.original.receipt.attempt, products=products)

    when = CommittedResults(store).accepted(earlier.receipt.attempt)
    assert race_started <= when <= datetime.now(UTC)
    assert store.get_object(case.original.ref) == original_bytes
    assert store.get_object(case.original.receipt.request.object) == original_request

    cutoff = when + timedelta(days=14)
    before_cutoff = plan_collection(store, stated=None, now=cutoff - timedelta(microseconds=1))
    after_cutoff = plan_collection(store, stated=None, now=cutoff)
    assert not store_gaps(before_cutoff) and not store_gaps(after_cutoff)
    original = case.original.receipt.attempt
    assert original in {item.attempt for item in before_cutoff.waiting} - {item.attempt for item in before_cutoff.due}
    assert original in {item.attempt for item in after_cutoff.due}
    assert winner.receipt.attempt not in {item.attempt for item in (*after_cutoff.due, *after_cutoff.waiting)}


def test_corrupt_receipt_bytes_are_never_read_as_the_current_result(tmp_path):
    from feedbax.persistence.store_damage import read_damage

    store = ImmutableArtifactBlobProvider(tmp_path)
    case = prepare(store, SUPPLIER, ANALYSIS)
    with writable_store_object(store.object_path(case.original.ref)) as path:
        path.write_bytes(b"x" * case.original.ref.size_bytes)
    with pytest.raises(ArtifactBlobIntegrityError):
        SuccessView(store).authored(case.rule.id)
    recomputed = SuccessView(store).publish(
        case.rule, attempt="recomputed", products=case.original.receipt.products,
    )
    assert recomputed.receipt.supersedes == case.original.ref
    assert read_damage(store, case.original.ref.sha256) is not None
    assert SuccessView(store).authored(case.rule.id) == recomputed
