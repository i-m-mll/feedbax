"""What a job answers, as the Host's rows state it: the requests of `job_requests` beside a job's row."""

from collections.abc import Mapping
import json
import sqlite3


def requests_column(job: str = "jobs.id") -> str:
    """SQL: the requests the job whose id is ``job`` (an SQL expression) answers, as a JSON array named ``requests``."""
    return f"(SELECT json_group_array(request) FROM job_requests WHERE job = {job}) AS requests"


JOB = f"jobs.*, {requests_column()}"
"""SQL: a job's row with the requests it answers, which `sole_request` reads."""

ANSWERED = """CASE WHEN r.outcome IS NULL THEN j.state IN ('succeeded', 'reused')
    ELSE json_type(r.outcome, '$.error') IS NULL END"""
"""SQL: whether the request of the `job_requests` row ``r`` of the job ``j`` was answered: by its own outcome, or by
its job's when it has none."""


def sole_request(row: sqlite3.Row | Mapping) -> str:
    """The request of a job that answers one, from its row with `requests`: a Train, an Evaluate, a Synthesize, a
    Report, a reservation for reuse, and every job admitted with one. A job that answers several is a defect here."""
    requests = row["requests"]
    found = json.loads(requests) if isinstance(requests, str) else list(requests)
    if len(found) != 1:
        raise ValueError(f"Job {row['id']} answers {len(found)} requests where one was expected.")
    return found[0]


def operation_of(payload: Mapping, request: str) -> Mapping:
    """The operation of the light launch ``payload`` (`feedbax.host.light_jobs.LightDelivery`, as stored) that answers
    ``request``."""
    for operation in payload["operations"]:
        if operation["request"]["id"] == request:
            return operation
    raise ValueError(f"The light job does not answer {request}.")


def produces_of(payload: Mapping, request: str) -> Mapping:
    """What the launch ``payload`` states the run of ``request`` makes: its light operation's, or a managed launch's
    own."""
    return operation_of(payload, request)["produces"] if "operations" in payload else payload.get("produces") or {}
