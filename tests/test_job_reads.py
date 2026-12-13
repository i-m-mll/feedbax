"""The Host's record of what a job reads: admission writes `JobInputs.reads` into `job_reads` once, the held-output
release, the order of ready jobs and the readers of a request read it, and a job's success deletes its rows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from feedbax.contracts.job_inputs import Edge, encode
from feedbax.host.bindings import record_reads
from feedbax.host.protocol import LIGHT_ENTRYPOINT
from feedbax.host.store import Store
from tests.support.job_inputs_table import OWN, ROWS, Row, evaluate_request, payload_of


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
        store.db.execute(
            "INSERT INTO jobs(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, "p", "store", request, json.dumps(launch), "light", "{}", state),
        )

    with store.db:
        for edge in {item.job: item for item in row.inputs.all() if isinstance(item, Edge)}.values():
            job(edge.job, edge.producer, {"warm_entrypoint": "producer", "payload": {}}, "succeeded")
        job("reader", request, launch, "queued")
        for edge in encode(row.kind, row.inputs).edges:
            store.db.execute(
                "INSERT INTO edges(job, parent, publication, satisfied, authenticated_completion, binding) VALUES (?,?,'',1,?,?)",
                ("reader", edge.parent, edge.completion, json.dumps(edge.binding) if edge.binding is not None else None),
            )
        record_reads(store.db, "reader", request, launch)
    assert {request for (request,) in store.db.execute("SELECT request FROM job_reads WHERE job='reader'")} == row.reads

    with store.db:
        store.finished(store.get("reader"), {"outcome": "succeeded"})
    assert store.db.execute("SELECT count(*) FROM job_reads").fetchone()[0] == 0
