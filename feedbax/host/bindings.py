"""Which jobs may still run, which requests' outputs a job reads, and what the jobs that may still run name in their
Store.

`may_run` and `read_requests` are the only statements of these two rules; the held-output release, the order of
ready jobs, the jobs a retirement reads and `bindings` are written on them.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import sqlite3
from typing import Any

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import RequestObject
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.job_inputs import EdgeRow, JobInputs, decode, kind_of
from feedbax.host.protocol import LIGHT_ENTRYPOINT

DISMISSED_PREFIX = "activity/seen/"
"""The Host record that Dismiss writes for a settled job."""

LIVE = "('queued','assigned','running','stopping')"
"""SQL: the states of a job that is queued or running."""
_EITHER = "('queued','assigned','running','stopping','failed','stopped','interrupted','blocked')"


def may_run(job: str) -> str:
    """SQL: the job ``job`` (a table alias) may still run. It is queued, assigned, running or stopping; or it ended
    without success, no later job of its request in its Store succeeded, and it was not dismissed.

    The first clause names every state it admits, so that a read of one Store's jobs that may run is answered from
    the index on Store and state."""
    return f"""({job}.state IN {_EITHER} AND (
        {job}.state IN {LIVE}
        OR (
            NOT EXISTS (
                SELECT 1 FROM jobs later
                WHERE later.store_id = {job}.store_id AND later.request = {job}.request AND later.seq > {job}.seq
                AND later.state IN ('succeeded', 'reused')
            )
            AND NOT EXISTS (SELECT 1 FROM records WHERE key = '{DISMISSED_PREFIX}' || {job}.id)
        )
    ))"""


def read_requests(job: str) -> str:
    """SQL: the requests whose outputs the job ``job`` (a table alias) reads: the request of each job its edges
    name, and each request whose receipt its delivery pins in ``retained``."""
    return f"""SELECT producer.request FROM edges JOIN jobs producer ON producer.id = edges.parent
        WHERE edges.job = {job}.id
        UNION SELECT key FROM json_each({job}.launch, '$.payload.retained')"""


def reads(job: str, request: str) -> str:
    """SQL: the job ``job`` (a table alias) reads the output of ``request`` (an SQL expression)."""
    return f"{request} IN ({read_requests(job)})"


_EDGES = """SELECT edges.job, edges.parent, producer.request, edges.authenticated_completion,
       CASE WHEN edges.satisfied THEN edges.binding END, producer.outcome
    FROM edges JOIN jobs producer ON producer.id = edges.parent"""
"""SQL: each edge of a job, with its producer's request and outcome, and the binding the Host wrote once it was
satisfied."""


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
    """Each job of the Store ``store_id`` that may still run, with its request and what its inputs hold in the Store,
    and the receipt of each producer its edges name that succeeded. Two statements, whose rows are the jobs that may
    run and their edges."""
    jobs = db.execute(
        f"""SELECT job.id, job.request, job.state, json_extract(job.data, '$.label'), job.launch,
               (SELECT json_group_array(request) FROM ({read_requests('job')}))
            FROM jobs job WHERE job.store_id = ? AND {may_run('job')} ORDER BY job.seq""",
        (store_id,),
    ).fetchall()
    edges: dict[str, list[EdgeRow]] = {job: [] for job, *_ in jobs}
    succeeded: dict[str, list[ContentObjectRef]] = {job: [] for job, *_ in jobs}
    for job, parent, producer, completion, binding, outcome in db.execute(
        f"{_EDGES} WHERE edges.job IN (SELECT value FROM json_each(?)) ORDER BY edges.job, edges.parent",
        (json.dumps(sorted(edges)),),
    ):
        edges[job].append(_edge_row(parent, producer, completion, binding))
        if outcome is not None and (receipt := json.loads(outcome).get("store_success")) is not None:
            succeeded[job].append(ContentObjectRef.model_validate(receipt))
    found = []
    for job, request, state, label, launch, read in jobs:
        launch = json.loads(launch)
        holds = job_inputs(request, launch, edges[job]).holds
        holds.request(_request(request, launch["payload"]))
        for receipt in succeeded[job]:
            holds.receipt(receipt)
        found.append(JobBinding(
            job=job, request=request, state=state, label=label, reads=tuple(sorted(set(json.loads(read)))),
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
    return RequestObject.model_validate(payload["request"])
