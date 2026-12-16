"""Which requests' results a job that may still run names, and what those jobs name in their Store.

`JobInputs.named`, the producers a job reads or whose stated absence it reads, is written once, at admission, into the Host table `job_reads` (`record_reads`); the held-output
release, the order of ready jobs, the jobs a retirement reads and the readers of a reservation join it through
`readers`, and the Store's collection reads it through `bindings`. A job's rows end with the job (`forget_reads`):
when it succeeds, is reused, is blocked or is not chosen, when it is dismissed, and when a later attempt of its request
is admitted (`forget_superseded`), which reads what it did. So a read of a request's readers costs its live jobs and
the newest attempt of each reader that ended without success.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import sqlite3
from typing import Any

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import RequestObject
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.job_inputs import EdgeRow, Excluded, JobInputs, Pinned, decode, kind_of
from feedbax.host.job_requests import operation_of, requests_column, sole_request
from feedbax.host.protocol import LIGHT_ENTRYPOINT

DISMISSED_PREFIX = "activity/seen/"
"""The Host record that Dismiss writes for a settled job."""

LIVE = "('queued','assigned','running','stopping')"
"""SQL: the states of a job that is queued or running."""


def readers(request: str, reader: str = "reader") -> str:
    """SQL: a join of the jobs ``reader`` (a table alias) that read the output of ``request`` (an SQL expression),
    from `job_reads`, whose rows are the jobs that may still run: no other test of a reader's state is needed."""
    return (
        f"job_reads {reader}_read JOIN jobs {reader} ON {reader}.id = {reader}_read.job "
        f"AND {reader}_read.request = {request}"
    )


def record_reads(
    db: sqlite3.Connection, job: str, request: str, launch: dict[str, Any], edges: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Write the requests whose results the job ``job`` names (`JobInputs.named`) into `job_reads`, once its edges are
    written, each with the items the job reads of it: the union of those its submitted ``edges`` to the request name,
    or null for all of them when one of its reads of the request names none or is not on an edge."""
    decoded = inputs(db, job, request, launch)
    named: dict[str, frozenset[str] | None] = {
        item.producer: None for item in decoded.all() if isinstance(item, Pinned | Excluded)
    }
    for edge in edges:
        producer = edge.get("request")
        if producer is None or (before := named.get(producer, frozenset())) is None:
            continue
        stated = edge.get("items")
        named[producer] = None if stated is None else before | frozenset(stated)
    db.executemany(
        "INSERT INTO job_reads(job, request, store_id, items) SELECT ?, ?, store_id, ? FROM jobs WHERE id = ?",
        [
            (job, read, json.dumps(sorted(items)) if (items := named.get(read)) is not None else None, job)
            for read in sorted(decoded.named)
        ],
    )


def read_items(db: sqlite3.Connection, store_id: str | None, request: str) -> frozenset[str] | None:
    """The items of ``request`` that the jobs that may still run read, in the Store ``store_id``: the union of what
    each names, or None when one reads all of them."""
    named: set[str] = set()
    for (items,) in db.execute(
        "SELECT job_reads.items FROM job_reads INDEXED BY job_reads_by_request WHERE request = ? AND store_id IS ?",
        (request, store_id),
    ):
        if items is None:
            return None
        named.update(json.loads(items))
    return frozenset(named)


def forget_reads(db: sqlite3.Connection, job: str) -> None:
    """Delete the reads of the job ``job``, which can no longer run: it succeeded, was reused, was blocked, was not
    chosen or was dismissed."""
    db.execute("DELETE FROM job_reads WHERE job = ?", (job,))


def forget_superseded(db: sqlite3.Connection, store_id: str, request: str) -> None:
    """Delete the reads of each attempt of ``request`` in the Store ``store_id`` that has ended and has a later
    attempt, which reads what it read."""
    db.execute(
        f"""DELETE FROM job_reads WHERE job IN (
            SELECT earlier.id FROM job_requests asked INDEXED BY job_requests_by_request CROSS JOIN jobs earlier ON earlier.id = asked.job
            WHERE asked.request = ?1 AND earlier.store_id = ?2 AND earlier.state NOT IN {LIVE} AND EXISTS (
                SELECT 1 FROM job_requests other INDEXED BY job_requests_by_request CROSS JOIN jobs later ON later.id = other.job
                WHERE other.request = ?1 AND later.store_id = earlier.store_id AND later.seq > earlier.seq
            )
        )""",
        (request, store_id),
    )


_EDGES = """SELECT edges.job, edges.parent, edges.request, edges.authenticated_completion,
       CASE WHEN edges.satisfied THEN edges.binding END, producer.outcome
    FROM edges JOIN job_requests producer ON producer.job = edges.parent AND producer.request = edges.request"""
"""SQL: each edge of a job, with the request of its producer it waits for and that request's outcome, and the binding
the Host wrote once it was satisfied."""


def _edge_row(parent: str, producer: str, completion: int, binding: str | None) -> EdgeRow:
    return EdgeRow(parent, producer, bool(completion), json.loads(binding) if binding is not None else None)


def job_inputs(request: str, launch: dict[str, Any], edges: Sequence[EdgeRow]) -> JobInputs:
    """The inputs of a job of ``request`` with ``launch`` and ``edges``."""
    payload = launch["payload"]
    return decode(kind_of(request, launch.get("warm_entrypoint"), payload, LIGHT_ENTRYPOINT), payload, edges)


def inputs(db: sqlite3.Connection, job: str, request: str, launch: dict[str, Any]) -> JobInputs:
    """The inputs of the job ``job``, from its launch and its edges."""
    return job_inputs(request, launch, [
        _edge_row(parent, producer, completion, binding)
        for _, parent, producer, completion, binding, _ in db.execute(
            f"{_EDGES} WHERE edges.job=? ORDER BY edges.parent", (job,),
        )
    ])


def bindings(db: sqlite3.Connection, store_id: str) -> list[JobBinding]:
    """Each job of the Store ``store_id`` that is live or reads a request in `job_reads`, with its request and what
    its inputs hold in the Store, and the receipt of each producer its edges name that succeeded. A job that ended and
    reads nothing holds nothing: it never runs again, and what a later attempt reads is bound at its admission. Nor
    does a job from before a conversion of the Store (`feedbax.host.conversions`), submitted before its record and
    with a request the record does not list as unchanged, which nothing decodes: its reads are deleted when it is
    marked, and a Train it stopped resumes from the plan and the Store. Two statements, whose rows are those jobs and
    their edges."""
    jobs = db.execute(
        f"""SELECT job.id, {requests_column("job.id")}, job.state, json_extract(job.data, '$.label'), job.launch, job.seq
            FROM jobs job WHERE job.store_id = ? AND job.state IN {LIVE} AND NOT job.before_conversion
            UNION
            SELECT job.id, {requests_column("job.id")}, job.state, json_extract(job.data, '$.label'), job.launch, job.seq
            FROM jobs job WHERE job.id IN (SELECT job FROM job_reads WHERE store_id = ?) AND NOT job.before_conversion
            ORDER BY 6""",
        (store_id, store_id),
    ).fetchall()
    edges: dict[str, list[EdgeRow]] = {job: [] for job, *_ in jobs}
    succeeded: dict[str, list[ContentObjectRef]] = {job: [] for job, *_ in jobs}
    for job, parent, producer, completion, binding, outcome in db.execute(
        f"{_EDGES} WHERE edges.job IN (SELECT value FROM json_each(?)) ORDER BY edges.job, edges.parent",
        (json.dumps(sorted(edges)),),
    ):
        edges[job].append(_edge_row(parent, producer, completion, binding))
        if outcome is not None and (receipt := json.loads(outcome).get("receipt")) is not None:
            succeeded[job].append(ContentObjectRef.model_validate(receipt))
    found = []
    for job, requests, state, label, launch, _ in jobs:
        request = sole_request({"id": job, "requests": requests})
        launch = json.loads(launch)
        decoded = job_inputs(request, launch, edges[job])
        holds = decoded.holds
        holds.request(_request(request, launch["payload"]))
        for receipt in succeeded[job]:
            holds.receipt(receipt)
        found.append(JobBinding(
            job=job, request=request, state=state, label=label, reads=tuple(sorted(decoded.reads)),
            requests=tuple(holds.requests[key] for key in sorted(holds.requests)),
            objects=tuple(holds.objects[key] for key in sorted(holds.objects)),
            receipts=tuple(holds.receipts[key] for key in sorted(holds.receipts)),
            publications=tuple(holds.publications[key] for key in sorted(holds.publications)),
        ))
    return found


def _request(request: str, payload: dict[str, Any]) -> RequestObject:
    """The job's own request object: a Train's with its documents, an Evaluate's, or a light job's."""
    if (bound := payload.get("canonical_request")) is not None:
        return RequestObject(id=request, object=bound["request"], documents=bound.get("documents", ()))
    return RequestObject.model_validate(operation_of(payload, request)["request"])
