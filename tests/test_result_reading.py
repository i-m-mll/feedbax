"""The reading of a result (`read_result`) over the states a result reaches, and `successor` over each pair of receipts
that one supersedes another in."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from types import SimpleNamespace

import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, OutputNotKept
from feedbax.contracts.effective_success import NotKeptProduct, Product, Succession, UncommittedReceipt, successor
from feedbax.contracts.request_refs import ContentRef
from feedbax.persistence.outputs import Bound, HostFacts, InScratch, InStore, Names, Read, read_result, resolve

REQUEST = "evaluate:" + "e" * 64


def _digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def kept(name: str) -> Product:
    return Product(
        name=name, content=ContentRef(sha256=_digest(name), size=1, media_type=DATASET_MEDIA_TYPE),
        descriptor={"descriptor_sha256": _digest(f"{name} descriptor")},
    )


def not_kept(name: str) -> NotKeptProduct:
    return NotKeptProduct.model_validate({
        "name": name, "content": kept(name).content, "descriptor": kept(name).descriptor, "kept": False,
        "descriptor_object": ContentObjectRef((_digest(f"{name} descriptor"), 1)),
    })


@dataclass(frozen=True)
class Receipt:
    """What the reading reads of a receipt."""

    attempt: str
    effective: str
    supersedes: ContentObjectRef | None
    products: dict
    request: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(id=REQUEST))


class Store:
    """Receipts, each attempt's newest, and the request's current one, as `SuccessView` states them; ``newest_only``,
    as `ResultView` does, which reads no receipt but an attempt's newest."""

    def __init__(self, *, newest_only: bool = False) -> None:
        self.newest_only = newest_only
        self.receipts: dict[str, tuple[ContentObjectRef, Receipt]] = {}
        self.attempts: dict[str, ContentObjectRef] = {}
        self.current: ContentObjectRef | None = None

    def publish(self, attempt: str, products: list, *, effective: str = "same") -> ContentObjectRef:
        """A run's receipt, which supersedes the request's current one."""
        return self._write(Receipt(attempt, effective, self.current, {"states": tuple(products)}))

    def restate(self, attempt: str, products: list) -> ContentObjectRef:
        """A release or Keep Result: the attempt's newest receipt with its products in another form."""
        newest = self.read_receipt(self.attempts[attempt])
        receipt = Receipt(attempt, newest.effective, self.attempts[attempt], {"states": tuple(products)})
        moves = self.current == self.attempts[attempt]
        ref = self._write(receipt, current=moves)
        return ref

    def _write(self, receipt: Receipt, *, current: bool = True) -> ContentObjectRef:
        ref = ContentObjectRef((_digest(repr(receipt)), 1))
        self.receipts[ref.sha256] = ref, receipt
        self.attempts[receipt.attempt] = ref
        if current:
            self.current = ref
        return ref

    # SuccessView
    def read_receipt(self, ref: ContentObjectRef) -> Receipt:
        receipt = self.receipts[ref.sha256][1]
        if self.newest_only and self.attempts[receipt.attempt] != ref:
            raise UncommittedReceipt("Receipt has no attempt in this committed Store generation")
        return receipt

    def held_receipt(self, ref: ContentObjectRef) -> Receipt | None:
        return self.receipts[ref.sha256][1] if ref.sha256 in self.receipts else None


    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        return self.attempts.get(attempt)

    def authored_ref(self, request: str) -> ContentObjectRef | None:
        return self.current


def one_attempt(store: Store) -> None:
    store.publish("a1", [kept("summary"), kept("target"), not_kept("force")])


def kept_then_released(store: Store) -> None:
    one_attempt(store)
    store.restate("a1", [kept("summary"), not_kept("target"), not_kept("force")])


def released_then_kept(store: Store) -> None:
    kept_then_released(store)
    store.restate("a1", [kept("summary"), not_kept("target"), kept("force")])


def later_attempt(store: Store) -> None:
    store.publish("a1", [kept("summary"), kept("target")])
    store.publish("a2", [kept("summary"), not_kept("force")])


def later_attempt_after_a_release(store: Store) -> None:
    store.publish("a1", [kept("summary"), kept("target")])
    store.restate("a1", [kept("summary"), not_kept("target")])
    store.publish("a2", [kept("summary"), not_kept("force")])


def run_again_then_release(store: Store) -> None:
    """[issue:dbe5055]: the result's newest receipt is a release that supersedes its own attempt's receipt."""
    store.publish("a1", [kept("summary"), kept("target"), not_kept("force")])
    store.publish("a2", [kept("summary"), kept("target")])
    store.restate("a2", [kept("summary"), not_kept("target")])
    store.restate("a1", [kept("summary"), not_kept("target"), not_kept("force")])


def run_on_other_inputs(store: Store) -> None:
    store.publish("a1", [kept("summary"), kept("target"), not_kept("force")])
    store.publish("a2", [kept("summary"), kept("target")], effective="other")


RESULTS = {
    "one attempt": (one_attempt, {"summary": ("a1", "kept"), "target": ("a1", "kept"), "force": ("a1", "not_kept")}),
    "kept then released": (
        kept_then_released, {"summary": ("a1", "kept"), "target": ("a1", "not_kept"), "force": ("a1", "not_kept")},
    ),
    "released then kept": (
        released_then_kept, {"summary": ("a1", "kept"), "target": ("a1", "not_kept"), "force": ("a1", "kept")},
    ),
    "later attempt": (later_attempt, {"summary": ("a2", "kept"), "force": ("a2", "not_kept"), "target": ("a1", "kept")}),
    "later attempt after a release": (
        later_attempt_after_a_release, {"summary": ("a2", "kept"), "force": ("a2", "not_kept"), "target": ("a1", "not_kept")},
    ),
    "run again, then release": (
        run_again_then_release, {"summary": ("a2", "kept"), "target": ("a2", "not_kept"), "force": ("a1", "not_kept")},
    ),
    "run on other inputs": (run_on_other_inputs, {"summary": ("a2", "kept"), "target": ("a2", "kept")}),
}


@pytest.mark.parametrize("newest_only", [False, True], ids=["SuccessView", "ResultView"])
@pytest.mark.parametrize("case", RESULTS)
def test_every_reader_reads_each_output_from_the_newest_attempt_that_made_it_in_that_attempts_newest_form(
    case, newest_only,
):
    """Caught: an output read from a receipt a release or Keep Result has superseded (kept after its bytes left the
    Store), from an attempt older than the newest that made it, or from a past result on other inputs; a walk that
    takes an attempt's own earlier receipt for another attempt ([issue:dbe5055])."""
    build, expected = RESULTS[case]
    store = Store(newest_only=newest_only)
    build(store)
    current = store.current
    assert current is not None
    reading = read_result(store, current)  # type: ignore[arg-type]
    found = {item.product.name: (item.attempt, item.state) for item in reading.items()}
    assert found == expected
    assert all(item.holder == store.attempts[item.attempt] for item in reading.items())
    attempt = store.read_receipt(current).attempt
    for older in (ref for ref, receipt in store.receipts.values() if receipt.attempt == attempt and not newest_only):
        assert {item.product.name: (item.attempt, item.state) for item in read_result(store, older).items()} == expected  # type: ignore[arg-type]

    scratch = HostFacts(scratch=frozenset(_digest(name) for name in expected))
    resolved = resolve(Read(REQUEST, "states", Names(tuple(expected))), store, scratch)  # type: ignore[arg-type]
    unheld = resolve(Read(REQUEST, "states", Names(tuple(expected))), store)  # type: ignore[arg-type]
    for name, read, held in zip(expected, unheld, resolved, strict=True):
        attempt, state = expected[name]
        if state == "kept":
            assert isinstance(read, Bound) and isinstance(read.where, InStore), (name, read)
        else:
            assert isinstance(read, OutputNotKept), (name, read)
            assert isinstance(held, Bound) and isinstance(held.where, InScratch), (name, held)
        bound = read if isinstance(read, Bound) else held
        assert isinstance(bound, Bound) and bound.evidence.receipt == store.attempts[attempt]  # type: ignore[union-attr]


def test_successor_tells_a_custody_receipt_from_another_attempt_of_the_result_and_from_a_past_result():
    """Caught: a release read as another attempt, or a run on other inputs read as the same result."""
    store = Store()
    run_again_then_release(store)
    first = store.publish("a3", [kept("summary")], effective="other")
    pairs = {
        (newer.attempt, store.read_receipt(newer.supersedes).attempt): successor(newer, store.read_receipt(newer.supersedes))
        for _, newer in store.receipts.values() if newer.supersedes is not None
    }
    assert pairs == {
        ("a2", "a1"): Succession.SAME_RESULT, ("a2", "a2"): Succession.CUSTODY, ("a1", "a1"): Succession.CUSTODY,
        ("a3", "a2"): Succession.PAST,
    }
    assert read_result(store, first).custody == ()  # type: ignore[arg-type]
    assert read_result(store, store.attempts["a2"]).custody == (store.read_receipt(store.attempts["a2"]).supersedes,)  # type: ignore[arg-type]
