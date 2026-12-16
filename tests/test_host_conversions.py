"""The Host settles a Store's conversion before every call that names the Store, and marks the rows from before it
(`feedbax.host.conversions`)."""

import inspect
from contextlib import closing
from datetime import datetime, timedelta
from hashlib import sha256
import json
import sqlite3

import pytest

from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.contracts.effective_success import RequestObject
from feedbax.host import conversions, daemon, ladder, protocol
from tests.support.inline_host import inline_host_at
from feedbax.host.bindings import bindings
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.request_restatement import SET_ASIDE_REF, Conversion, _record, read_conversion
from feedbax.persistence.retirement import plan_set_aside
from feedbax.host.store import Store

NAMES_NO_STORE = {
    "after", "attempt", "compute", "default", "edge", "filters", "held_store", "id", "include_launch", "job", "job_id",
    "job_ids", "key", "keys", "launch_states", "light", "limit", "live_store_id", "mode", "project", "reading", "receipt",
    "record", "request", "requests", "service", "session_id", "states", "store_id", "token", "update", "value",
}
"""Parameters of the Host's calls that name no Store by its path. `held_store`, `live_store_id` and `store_id` name a
Store by its key. A key alone is enough only where the Host's answer is not read against the Store; a call that is
(`bindings`, `hold_output`) also takes the Store's path."""

UNSETTLED = {("address_requests", "addresses")}
"""Parameters that name a Store's path and that the Host answers from its own record, opening no Store."""

ANSWERED_BY_THE_HOST = {
    "acknowledge_collection", "adopt_session", "claim_session_close", "job_frame", "job_log", "recover_session_close",
    "retire_runtime", "session_epoch", "warm",
}
"""Calls the Host answers itself, with no argument that names a Store."""

SAMPLES = {
    protocol.StoreRoot: "/store",
    protocol.StoreAt: ["/store", []],
    protocol.AdmissionItems: [{"job": {"launch": {"payload": {"manifest_root": "/store"}}}}, {"job": None}],
}


def test_every_call_that_names_a_store_by_its_path_settles_it():
    """Caught: a Host call whose arguments name a Store by its path reaches the Store with its conversion unsettled,
    because its parameter is not typed as naming a Store (a new call, or a new parameter of one)."""
    calls = set(daemon._READS) | protocol.WRITES
    assert {call for call in calls if getattr(Store, call, None) is None} == ANSWERED_BY_THE_HOST
    unknown = []
    for call in sorted(calls - ANSWERED_BY_THE_HOST):
        naming = dict(daemon._store_parameters(call))
        for name in inspect.signature(getattr(Store, call)).parameters:
            if name == "self":
                continue
            if name in naming:
                assert daemon._named_roots(call, {name: SAMPLES[naming[name]]}) == {"/store"}, (call, name)
            elif name not in NAMES_NO_STORE and (call, name) not in UNSETTLED:
                unknown.append((call, name))
    assert not unknown, f"type each parameter that names a Store by its path as protocol.StoreRoot: {unknown}"


# Which rows a conversion's settling marks as from before it


def _request(name: str) -> str:
    return f"analyze:{sha256(name.encode()).hexdigest()}"


def _converted(root, *, unchanged: str) -> tuple[ImmutableArtifactBlobProvider, datetime]:
    """A Store whose conversion restated ``unchanged`` under its own id, restated another under a new one, and set
    aside one object; and when its record was written."""
    root.mkdir()
    store = ImmutableArtifactBlobProvider(root)
    aside = store.store_object(b"set aside")
    store.compare_and_swap_ref(SET_ASIDE_REF, expected=None, replacement=StoreClosureRef(roots=(aside,)).model_dump(mode="json"))
    _record(store, Conversion(ids={unchanged: unchanged, _request("restated"): _request("new")}, held=(aside,)))
    return store, read_conversion(store).at


def _job(
    db: sqlite3.Connection, store: ImmutableArtifactBlobProvider, name: str, state: str, submitted: datetime | None,
    request: str,
) -> None:
    """A job of ``request`` in ``state``, which reads one request and whose own request object the Store holds as
    bytes that decode as no request, as an encoding the current code does not read."""
    store_id = store.read_store_id()
    launch = {"argv": [], "payload": {"request": RequestObject(
        id=request, object=store.store_object(name.encode()), documents=(),
    ).model_dump(mode="json")}}
    with db:
        db.execute(
            """INSERT INTO jobs(id, project, store_id, request, launch, slot, data, state, submitted_at_ms)
               VALUES (?, 'p', ?, ?, ?, 'compute', '{}', ?, ?)""",
            (name, store_id, request, json.dumps(launch), state,
             None if submitted is None else int(submitted.timestamp() * 1000)),
        )
        db.execute("INSERT INTO job_reads(job, request, store_id) VALUES (?, ?, ?)", (name, _request("producer"), store_id))


def _marked(db: sqlite3.Connection) -> dict[str, tuple[bool, int]]:
    """Each job's mark and its number of reads."""
    return {job: (bool(marked), reads) for job, marked, reads in db.execute(
        "SELECT id, before_conversion, (SELECT count(*) FROM job_reads WHERE job = jobs.id) FROM jobs ORDER BY id",
    )}


@pytest.fixture
def host(tmp_path):
    store = Store(tmp_path / "host.sqlite")
    with closing(store.db):
        yield store.db


def test_unlisted_ended_jobs_from_before_the_conversion_are_marked(host, tmp_path):
    """Caught: a stopped or failed job submitted before the conversion, whose request the record does not list
    because it never committed, keeps its reads and stays among the jobs that may still run."""
    store, at = _converted(tmp_path / "results", unchanged=_request("unchanged"))
    key = store.read_store_id()
    _job(host, store, "stopped", "stopped", at - timedelta(days=1), _request("stopped"))
    _job(host, store, "failed", "failed", None, _request("failed"))
    assert conversions.settle_conversion(host, store.root) == 0
    assert _marked(host) == {"failed": (True, 0), "stopped": (True, 0)}
    assert bindings(host, key) == []


def test_later_and_unchanged_jobs_are_kept_when_settled_again(host, tmp_path):
    """Caught: settling, or settling again once the Host's records are emptied, turns a job admitted after the
    conversion, or one whose request the conversion left unchanged, into history."""
    unchanged = _request("unchanged")
    store, at = _converted(tmp_path / "results", unchanged=unchanged)
    key = store.read_store_id()
    _job(host, store, "later", "failed", at + timedelta(seconds=1), _request("later"))
    _job(host, store, "same", "failed", at - timedelta(days=1), unchanged)
    for _ in range(2):
        assert conversions.settle_conversion(host, store.root) == 0
        assert _marked(host) == {"later": (False, 1), "same": (False, 1)}
        assert {binding.job for binding in bindings(host, key)} == {"later", "same"}
        with host:
            host.execute("DELETE FROM conversions")


def test_step_18_settles_a_store_settled_by_request_lists_again(tmp_path):
    """Caught: a Host whose record already settled a Store by the record's lists of requests keeps its unlisted
    stopped job unmarked after the upgrade."""
    store, at = _converted(tmp_path / "results", unchanged=_request("unchanged"))
    database = tmp_path / "host.sqlite"
    with closing(Store(database).db) as db:
        _job(db, store, "stopped", "stopped", at - timedelta(days=1), _request("stopped"))
        assert conversions.settle_conversion(db, store.root) == 0
        with db:
            db.execute("UPDATE jobs SET before_conversion=0")
            db.execute(f"PRAGMA user_version={ladder.STEPS.index(ladder._step_18)}")
    with closing(Store(database).db) as db:
        assert db.execute("SELECT count(*) FROM conversions").fetchone()[0] == 0
        conversions.settle_conversion(db, store.root)
        assert _marked(db) == {"stopped": (True, 0)}


def test_retiring_what_a_conversion_set_aside_is_refused_only_by_a_later_job(host, tmp_path):
    """Caught: a stopped job from before the conversion, whose request cannot be walked in the converted Store,
    refuses the retirement of what it set aside; or one submitted after it no longer does."""
    store, at = _converted(tmp_path / "results", unchanged=_request("unchanged"))
    key = store.read_store_id()
    _job(host, store, "earlier", "stopped", at - timedelta(days=1), _request("earlier"))
    conversions.settle_conversion(host, store.root)
    assert not [refusal for refusal in plan_set_aside(store, bindings=bindings(host, key)).refusals
                if refusal.subject.startswith("job:")]
    _job(host, store, "later", "stopped", at + timedelta(seconds=1), _request("later"))
    refused = [refusal for refusal in plan_set_aside(store, bindings=bindings(host, key)).refusals
               if refusal.subject.startswith("job:")]
    assert [(refusal.subject, refusal.detail.startswith("cannot be walked")) for refusal in refused] == [("job:later", True)]


def test_a_store_with_no_unfinished_job_is_settled_before_the_first_call_that_names_it_by_key(tmp_path):
    """Caught: the Host answers `bindings` for a converted Store, whose Host rows are all ended, before settling its
    conversion, because the call names the Store by its key alone; its jobs from before the conversion then stay
    among the jobs that may still run, and root the Store."""
    store, at = _converted(tmp_path / "results", unchanged=_request("unchanged"))
    key = store.read_store_id()
    home = tmp_path / "host"
    home.mkdir(mode=0o700)
    with closing(Store(home / "host.sqlite").db) as db:
        _job(db, store, "stopped", "stopped", at - timedelta(days=1), _request("stopped"))
        _job(db, store, "failed", "failed", at - timedelta(days=2), _request("failed"))
        with db:
            db.execute("UPDATE jobs SET outcome=json_object('outcome', state)")
            db.execute("INSERT INTO conversions(store_id, record) VALUES (?, 'as the old rule left it')", (key,))
            db.execute(f"PRAGMA user_version={ladder.STEPS.index(ladder._step_18)}")
    with inline_host_at(home) as host:
        assert host.bindings(key, str(store.root)) == []
    with closing(sqlite3.connect(home / "host.sqlite")) as db:
        assert _marked(db) == {"failed": (True, 0), "stopped": (True, 0)}
