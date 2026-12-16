"""The Host's record of what a job reads: admission writes `JobInputs.reads` into `job_reads` once, the held-output
release, the order of ready jobs and the readers of a request read it, and a job's rows end with the job."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from feedbax.contracts.effective_success import ExcludedProduct
from feedbax.contracts.job_inputs import Edge, Excluded, JobInputs, encode
from feedbax.host.bindings import bindings, forget_superseded, record_reads
from feedbax.host.protocol import LIGHT_ENTRYPOINT
from feedbax.host.store import Store
from tests.support.job_inputs_table import EXCLUDED, OTHER, OWN, ROWS, Row, evaluate_request, payload_of
from tests.support.host_rows import job_rows


def _reader(row: Row) -> tuple[str, dict]:
    """The request and launch of a job of ``row``'s kind that reads ``row``'s inputs."""
    encoded = encode(row.kind, row.inputs)
    if row.kind == "evaluate":
        payload, request = evaluate_request(row, encoded.fields), OWN
    else:
        payload = payload_of(row.kind, encoded.fields)
        request = {"train": "train:" + "e" * 64, "light": "analyze:" + "e" * 64, None: "analyze:" + "f" * 64}[row.kind]
    entrypoint = LIGHT_ENTRYPOINT if row.kind == "light" else "feedbax.host.unmanaged"
    return request, {"warm_entrypoint": entrypoint, "payload": payload}


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_a_waiting_job_is_recorded_as_reading_each_producer_until_it_succeeds(tmp_path: Path, row: Row) -> None:
    """Caught: a pin whose selection the record omits (the Host would release or retire what a waiting job reads),
    or a succeeded job still counted as a reader."""
    store = Store(tmp_path / "host.sqlite")
    request, launch = _reader(row)
    launch["payload"]["manifest_root"] = str(tmp_path / "results")

    def job(job_id: str, request: str, launch: dict, state: str) -> None:
        job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, "p", "store", request, json.dumps(launch), "light", "{}", state),
        )

    with store.db:
        for edge in {item.job: item for item in row.inputs.all() if isinstance(item, Edge)}.values():
            job(edge.job, edge.producer, {"warm_entrypoint": "producer", "payload": {}}, "succeeded")
        job("reader", request, launch, "queued")
        for edge in encode(row.kind, row.inputs).edges:
            store.db.execute(
                "INSERT INTO edges(job, parent, request, publication, satisfied, authenticated_completion, binding) VALUES (?,?,?,'',1,?,?)",
                ("reader", edge.parent, edge.producer, edge.completion, json.dumps(edge.binding) if edge.binding is not None else None),
            )
        record_reads(store.db, "reader", request, launch)
    excluded = {producer for producer, origin in row.origins.items() if isinstance(origin, ExcludedProduct)}
    assert {request for (request,) in store.db.execute("SELECT request FROM job_reads WHERE job='reader'")} == row.reads | excluded

    with store.db:
        store.finished(store.get("reader"), {"outcome": "succeeded"})
    assert store.db.execute("SELECT count(*) FROM job_reads").fetchone()[0] == 0


READER = "analyze:" + "d" * 64


def _attempt(store: Store, job_id: str) -> None:
    """Admit a queued attempt of the reader request, as admission records it."""
    request = {"id": READER, "object": ["a" * 64, 10], "documents": []}
    with store.db:
        job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, "p", "store", READER, json.dumps({"warm_entrypoint": "x", "payload": {"operations": [{"request": request, "produces": {}}]}}), "compute", "{}", "queued"),
        )
        store.db.execute("INSERT INTO job_reads(job, request, store_id) VALUES (?, 'producer-request', 'store')", (job_id,))
        forget_superseded(store.db, "store", READER)


def _readers(store: Store) -> set[str]:
    return {job for (job,) in store.db.execute("SELECT job FROM job_reads")}


@pytest.mark.parametrize(
    ("outcome", "kept"),
    [("succeeded", False), ("blocked", False), ("not_chosen", False), ("failed", True), ("interrupted", True), ("stopped", True)],
)
def test_a_job_that_can_never_run_again_reads_nothing(tmp_path, outcome, kept):
    """Caught: a blocked or unchosen reader still holding what it read, in the held-output release or in the Store's
    collection roots, or a failed one letting it go before Dismiss."""
    store = Store(tmp_path / "host.sqlite")
    _attempt(store, "reader")
    with store.db:
        store.finished(store.get("reader"), {"outcome": outcome})
    assert (_readers(store) == {"reader"}) is kept
    assert ([binding.job for binding in bindings(store.db, "store")] == ["reader"]) is kept


def test_a_later_attempt_or_a_dismissal_ends_the_reads_of_an_attempt_that_ended(tmp_path):
    """Caught: every failed attempt of a reader still counted as one, or a live attempt's reads taken by the next."""
    store = Store(tmp_path / "host.sqlite")
    _attempt(store, "first")
    with store.db:
        store.finished(store.get("first"), {"outcome": "failed"})
    _attempt(store, "second")
    assert _readers(store) == {"second"}
    with store.db:
        store.finished(store.get("second"), {"outcome": "failed"})
    assert _readers(store) == {"second"}
    store.record_put("activity/seen/second", {})
    assert _readers(store) == set()
    _attempt(store, "third")
    with store.db:
        store.finished(store.get("third"), {"outcome": "failed"})
    _attempt(store, "fourth")
    assert _readers(store) == {"fourth"}


def test_a_failed_reader_of_an_exclusion_alone_holds_what_the_exclusion_names(tmp_path):
    """Caught: a light job that may run again and whose only input is a producer's stated absence dropped from the
    Store's collection roots, so that the excluded request and the Train receipt that excluded it can be collected."""
    store = Store(tmp_path / "host.sqlite")
    request, launch = "analyze:" + "e" * 64, {
        "warm_entrypoint": LIGHT_ENTRYPOINT,
        "payload": {
            "operations": [{"request": {"id": "analyze:" + "e" * 64, "object": ["e" * 64, 3], "documents": []}, "produces": {}}],
            "manifest_root": str(tmp_path / "results"),
        } | encode("light", JobInputs("light", None, {OTHER: Excluded(OTHER, EXCLUDED)})).fields,
    }
    with store.db:
        job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
            ("reader", "p", "store", request, json.dumps(launch), "light", "{}", "queued"),
        )
        record_reads(store.db, "reader", request, launch)
        store.finished(store.get("reader"), {"outcome": "failed"})
    (held,) = bindings(store.db, "store")
    assert held.job == "reader"
    assert EXCLUDED.cause.train in held.receipts
    assert EXCLUDED.request.object.sha256 in {item.object.sha256 for item in held.requests}


PRODUCER_REQUEST = "analyze:" + "a" * 64


@pytest.mark.parametrize(
    ("reads", "released"),
    [((("kept",),), False), ((("loose",),), True), ((("kept",), None), True), ((), False)],
    ids=["one reader of the kept output", "one reader of the released output", "a reader of all", "no reader"],
)
def test_a_reservation_is_released_by_what_its_readers_read(tmp_path, monkeypatch, reads, released):
    """Caught: a reserved producer of two outputs runs again for an output it no longer has that no reader reads
    ([issue:ac1bcff]), or is reused although a reader reads that output or does not say which it reads."""
    from feedbax.host import deferred_reuse

    store = Store(tmp_path / "host.sqlite")
    operation = {"request": {"id": PRODUCER_REQUEST, "object": ["a" * 64, 3], "documents": []}}
    producer = {"warm_entrypoint": LIGHT_ENTRYPOINT, "payload": {
        "manifest_root": str(tmp_path / "results"), "operations": [operation | {"produces": {"kept": True, "loose": False}}],
    }}
    insert = "INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)"
    with store.db:
        job_rows(store.db).execute(insert, ("producer", "p", "store", PRODUCER_REQUEST, json.dumps(producer), "light", "{}", "queued"))
        for n, items in enumerate(reads):
            request = "analyze:" + f"{n + 1:064x}"
            launch = {"warm_entrypoint": LIGHT_ENTRYPOINT, "payload": {"manifest_root": str(tmp_path / "results"), "operations": [
                {"request": {"id": request, "object": ["b" * 64, 3], "documents": []}, "produces": {"out": True}},
            ]}}
            job_rows(store.db).execute(insert, (f"reader-{n}", "p", "store", request, json.dumps(launch), "light", "{}", "queued"))
            store.db.execute(
                "INSERT INTO edges(job, parent, request, publication, satisfied) VALUES (?, 'producer', ?, '', 0)",
                (f"reader-{n}", PRODUCER_REQUEST),
            )
            edge = {"job_id": "producer", "request": PRODUCER_REQUEST, "items": items}
            record_reads(store.db, f"reader-{n}", request, launch, [edge])

    @dataclass(frozen=True)
    class Item:
        product: SimpleNamespace
        state: str

    reading = SimpleNamespace(items=lambda: iter([Item(SimpleNamespace(name="kept"), "kept"), Item(SimpleNamespace(name="loose"), "not_kept")]))
    monkeypatch.setattr(deferred_reuse, "read_result", lambda *args: reading)
    assert store.deferred._released(store.get("producer"), SimpleNamespace(ref=None), None) is released
