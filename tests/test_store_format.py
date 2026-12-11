"""A Store's format: one ref per attempt and per current result, the conversion of a Store written with the success
index, and the costs of a publish and a lookup."""

from collections import Counter
import json
import os
from pathlib import Path

import pytest

from feedbax.contracts.effective_success import Product
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef, InputMember, ProductRef
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults, run_ref_name
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView, store_request
from feedbax.persistence.store_check import check_store
from feedbax.persistence.store_format import INDEX_REF, StoreFormatError
from feedbax.persistence.store_sync import collect_success_evidence, import_packet, sync_store
from feedbax.result_accounts import ResultView
from scripts.proofs.effective_binding_witness import report_request


def _product(store: ImmutableArtifactBlobProvider, kind: str) -> Product:
    ref = store.store_object(json.dumps({"kind": kind}).encode())
    return Product(name="summary", content=ContentRef(sha256=ref.sha256, size=ref.size_bytes, media_type="application/json"))


def _store_document(store: ImmutableArtifactBlobProvider, document: dict) -> None:
    (store.root / "store.json").write_bytes(artifact_custody._encode_store_document(document))


def _publish(store: ImmutableArtifactBlobProvider, title: str, attempt: str, inputs=None) -> PublishedSuccess:
    request = store_request(store, encode_request(report_request(title), inputs or {}))
    product = _product(store, f"{title}/{attempt}")
    return SuccessView(store).publish(request, attempt=attempt, products={"report": (product,)})


def _refs(root: Path) -> dict[str, dict]:
    refs = root / "refs"
    return {
        path.relative_to(refs).as_posix(): json.loads(path.read_bytes())
        for family in ("runs", "attempts") if (refs / family).is_dir()
        for path in sorted((refs / family).rglob("*")) if path.is_file()
    }


def _objects(root: Path) -> dict[str, tuple[int, int]]:
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (root / "objects").rglob("*") if path.is_file()
    }


def _reopened(root: Path) -> ImmutableArtifactBlobProvider:
    artifact_custody._opened.discard(root.resolve())
    return ImmutableArtifactBlobProvider(root)


def _results(tmp_path: Path) -> tuple[ImmutableArtifactBlobProvider, dict[str, PublishedSuccess]]:
    """A Store with a result and its reader, a rerun of the reader, a result collected from another Store without
    being made current, and one imported from a packet."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    producer = _publish(store, "producer", "producer-01")
    member = InputMember(key="data", reference=ProductRef(request_id=producer.receipt.request.id, role="report"))
    reader = _publish(store, "reader", "reader-01", {"data": (member,)})
    request = store_request(store, encode_request(report_request("reader"), {"data": (member,)}))
    product = _product(store, "rerun")
    rerun = SuccessView(store).publish(request, attempt="reader-02", products={"report": (product,)})

    other = ImmutableArtifactBlobProvider(tmp_path / "other")
    elsewhere = _publish(other, "elsewhere", "elsewhere-01")
    collected = collect_success_evidence(
        other, store, elsewhere.ref, attempt="elsewhere-01", request_id=elsewhere.receipt.request.id,
    )
    shared = _publish(other, "shared", "shared-01")
    packet = ImmutableArtifactBlobProvider(tmp_path / "packet")
    sync_store(other, packet, StoreClosureRef(roots=(ReceiptRoot(receipt=shared.ref),)), destination_ref="packets/x")
    import_packet(packet, store, packet_ref="packets/x", name="shared")
    return store, {
        "producer": producer, "reader": reader, "rerun": rerun, "collected": collected,
        "shared": SuccessView(store).read_success(shared.ref),
    }


def test_each_attempt_and_each_current_result_is_one_ref(tmp_path):
    """Caught: an attempt or a current result missing, or two, or a run ref an import wrote read as a result
    published here."""
    store, results = _results(tmp_path)
    refs = _refs(store.root)
    attempts = {name: value["receipt"] for name, value in refs.items() if name.startswith("attempts/")}
    assert attempts == {
        f"attempts/{result.receipt.attempt}": json.loads(result.ref.model_dump_json()) for result in results.values()
    }
    runs = {name: value for name, value in refs.items() if name.startswith("runs/")}
    request = results["rerun"].receipt.request.id
    assert runs.keys() == {
        run_ref_name(results[key].receipt.request.id) for key in ("producer", "rerun", "shared")
    }
    assert "imported" not in runs[run_ref_name(request)]
    assert runs[run_ref_name(results["shared"].receipt.request.id)]["imported"] is True
    view = SuccessView(store)
    assert view.authored(request) == results["rerun"]
    assert view.authored_ref(results["shared"].receipt.request.id) is None
    assert view.read_success(results["collected"].ref) == results["collected"]
    assert check_store(store).findings == ()


def _format_one(store: ImmutableArtifactBlobProvider) -> None:
    """Rewrite ``store`` as format 1 wrote it: the success index in place of the attempt refs, and run refs with no
    import mark."""
    results = CommittedResults(store)
    attempts = results.attempt_refs()
    runs = {path.name: json.loads(path.read_bytes()) for path in (store.root / "refs" / "runs").rglob("*") if path.is_file()}
    index = {
        "schema_version": "feedbax.effective_successes.v1",
        "attempts": {attempt: ref.model_dump(mode="json") for attempt, ref in attempts.items()},
        "authored": {request: value["roots"][0]["receipt"] for request, value in runs.items() if not value.get("imported")},
        "supersession_times": {
            ref.sha256: results.attempt(attempt).accepted.isoformat() for attempt, ref in attempts.items()
        },
    }
    for request, value in runs.items():
        if value.pop("imported", False):
            path = store._ref_path(run_ref_name(request))
            path.write_bytes(artifact_custody._encode_store_document(value))
    for path in (store.root / "refs" / "attempts").iterdir():
        path.unlink()
    (store.root / "refs" / "attempts").rmdir()
    (store.root / "refs" / "proof").mkdir()
    store._ref_path(INDEX_REF).write_bytes(artifact_custody._encode_store_document(index))
    _store_document(store, {"id": store.read_store_id()})


def test_a_store_written_with_the_success_index_is_converted_once_when_opened(tmp_path):
    """Caught: a conversion that loses an attempt, its acceptance time or a current result, reads an imported result
    as published here, touches an object, or leaves the index or an earlier format behind."""
    store, results = _results(tmp_path)
    expected = _refs(store.root)
    _format_one(store)
    objects = _objects(store.root)
    store_id = store.read_store_id()

    converted = _reopened(store.root)
    assert _refs(store.root) == expected
    assert json.loads((store.root / "store.json").read_bytes()) == {"format": 2, "id": store_id}
    assert not (store.root / "refs" / "proof").exists()
    assert _objects(store.root) == objects
    view = SuccessView(converted)
    assert view.authored(results["rerun"].receipt.request.id) == results["rerun"]
    assert view.read_success(results["reader"].ref) == results["reader"]
    assert check_store(converted).findings == ()


def test_a_result_view_converts_a_store_written_with_the_success_index(tmp_path):
    """Caught: a Studio read that opens a format-1 Store, as the job list does for each Host job's Store, crashing in
    the conversion instead of converting it and reading its results."""
    store, results = _results(tmp_path)
    _format_one(store)
    artifact_custody._opened.discard(store.root.resolve())

    view = ResultView(store.root)
    assert json.loads((store.root / "store.json").read_bytes())["format"] == 2
    assert view.attempt_ref("reader-01") == results["reader"].ref


def test_a_store_a_later_release_wrote_is_refused(tmp_path):
    """Caught: a Store in a format this release does not know opened as if it were its own."""
    store, _ = _results(tmp_path)
    before = _refs(store.root)
    _store_document(store, {"format": 3, "id": store.read_store_id()})
    with pytest.raises(StoreFormatError, match="format 3"):
        _reopened(store.root)
    assert _refs(store.root) == before


def _publish_cost(store: ImmutableArtifactBlobProvider, title: str) -> int:
    """Bytes written to the Store's files by one publish, counting what the journal appends. The retention index is
    left out: a published receipt is still rooted there, and rewriting it whole grows with the Store until the
    retention index is deleted."""
    def files() -> dict[str, int]:
        return {path.relative_to(store.root).as_posix(): path.stat().st_size for path in store.root.rglob("*") if path.is_file()}

    request = store_request(store, encode_request(report_request(title), {}))
    product = _product(store, title)
    before = files()
    SuccessView(store).publish(request, attempt=title, products={"report": (product,)})
    after = files()
    return sum(
        size - before.get(path, 0) if path == "journal" else size
        for path, size in after.items()
        if (before.get(path) != size or path not in before) and path != "retention/index.json"
    )


def _lookup_reads(store: ImmutableArtifactBlobProvider, request: str, monkeypatch) -> Counter[str]:
    """What a new view reads to answer one request's current result: refs, objects and directory listings."""
    reads: Counter[str] = Counter()
    read_ref, get_object, listdir, scandir = (
        ImmutableArtifactBlobProvider.read_ref, ImmutableArtifactBlobProvider.get_object, os.listdir, os.scandir,
    )

    def counted(kind, original):
        def call(*args, **kwargs):
            reads[kind] += 1
            return original(*args, **kwargs)
        return call

    with monkeypatch.context() as patch:
        patch.setattr(ImmutableArtifactBlobProvider, "read_ref", counted("ref", read_ref))
        patch.setattr(ImmutableArtifactBlobProvider, "get_object", counted("object", get_object))
        patch.setattr(os, "listdir", counted("listing", listdir))
        patch.setattr(os, "scandir", counted("listing", scandir))
        assert SuccessView(store).authored(request) is not None
    return reads


def test_a_publish_and_a_lookup_cost_the_same_however_many_results_the_store_holds(tmp_path, monkeypatch):
    """Caught: a publish that rewrites a table of every result, or a lookup that reads or lists other results."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    target = _publish(store, "target", "target-0000").receipt.request.id
    costs = {}
    held = 1
    for size in (50, 200, 800):
        while held < size:
            _publish(store, f"rest-{held:04}", f"rest-{held:04}")
            held += 1
        costs[size] = (_publish_cost(store, f"cost-{size:04}"), _lookup_reads(store, target, monkeypatch))
        held += 1
    assert costs[50] == costs[200] == costs[800], costs
