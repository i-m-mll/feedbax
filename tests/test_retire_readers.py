"""Retire names the surviving result that reads a retired one."""

from dataclasses import dataclass
import json

import pytest

from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import InputMember, ProductRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView, store_request
from feedbax.persistence.retirement import plan_retirement, select_attempts
from scripts.proofs.effective_binding_witness import document_product, report_request


@dataclass(frozen=True)
class Chain:
    store: ImmutableArtifactBlobProvider
    results: dict[str, PublishedSuccess]
    """A producer, its reader and that reader's reader, by attempt."""


def _publish(store: ImmutableArtifactBlobProvider, title: str, attempt: str, reads: PublishedSuccess | None) -> PublishedSuccess:
    inputs = {} if reads is None else {"data": (InputMember(
        key="data", reference=ProductRef(request_id=reads.receipt.request.id, role="output"),
    ),)}
    request = store_request(store, encode_request(report_request(title), inputs))
    product = document_product(store, "output", json.dumps({"kind": title}).encode())
    return SuccessView(store).publish(request, attempt=attempt, products={"output": (product,)})


@pytest.fixture
def chain(tmp_path) -> Chain:
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _publish(store, "linearisation", "producer", None)
    reader = _publish(store, "gain", "reader", producer)
    return Chain(store, {
        "producer": producer, "reader": reader, "reader-of-reader": _publish(store, "summary", "reader-of-reader", reader),
    })


def _plan(chain: Chain, attempts: list[str], **options):
    selection = select_attempts(chain.store, attempts=attempts, selectors=("test",))
    return plan_retirement(chain.store, selection, labels={"reader": "Lagged gain · gain"}, **options)


def test_the_refusal_names_the_surviving_reader_by_request_step_and_node(chain):
    planned = _plan(chain, ["producer"])
    details = {refusal.subject: refusal.detail for refusal in planned.refusals}
    reader = chain.results["reader"].receipt.request.id
    producer = chain.results["producer"].receipt.request.id
    assert details["success:reader"].startswith(f"The result of {reader} (Lagged gain · gain) reaches")
    assert producer in details["success:reader"]
    assert chain.results["reader-of-reader"].receipt.request.id in details["success:reader-of-reader"]
