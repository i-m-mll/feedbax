"""Builders shared by the tests of session rehearsal."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from functools import partial
from pathlib import Path
from uuid import uuid4

from tests.support.application_registry import new_application_registry_bundle
from feedbax.jobs import JobService
from feedbax.orchestration.session import (
    KeepOpen,
    SessionAuthorization,
    SessionDriver,
    SessionRequest,
)
from feedbax.planner.project_plan import RunKey
from tests.support.session_venue import ENVIRONMENT, evidence, verify_authorization

PROJECT = "reaching"


TRAIN = RunKey("default", "train", "default")


EVALUATE = RunKey("default", "baseline", "default")


ISSUER_KEY = b"fixture issuing key for the local rehearsal"


def _driver(root, provider):
    return SessionDriver(root, provider, verify_authorization=partial(verify_authorization, key=ISSUER_KEY))


def _request(provider, *, maximum=120_000):
    return SessionRequest(
        id=uuid4(), target=provider.target, resources={"compute": 1}, environment=ENVIRONMENT,
        lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=maximum,
    )


def _authorization(request, **changes):
    fields = {
        "operator": "local-operator", "method": "test-issuer", "request_digest": request.digest,
        "expires_at_ms": time.time_ns() // 1_000_000 + 150_000,
        "ceiling_microusd": request.maximum_microusd,
    } | changes
    return SessionAuthorization(**fields, evidence=evidence(fields, ISSUER_KEY))


def _jobs(client):
    return JobService(client, new_application_registry_bundle())


def terminal_without_rpc(database: Path, *, count: int = 2):
    """The venue Host's job rows once ``count`` of them have an outcome, read from its database; None before. The
    database exists before the Host has created its tables."""
    if not database.exists():
        return None
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone() is None:
            return None
        rows = db.execute("SELECT id, state, outcome FROM jobs ORDER BY seq").fetchall()
    return rows if len(rows) == count and all(row[2] is not None for row in rows) else None
