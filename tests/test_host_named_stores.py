"""Every parameter of a Host call that names a Store by its path is typed as naming one, which the daemon reads to
tell a keyed read from one that derives what it returns from a Store (`feedbax.host.daemon._is_keyed`)."""

import inspect

from feedbax.host import daemon, protocol
from feedbax.host.store import Store

NAMES_NO_STORE = {
    "after", "aged", "attempt", "attempts", "compute", "default", "edge", "edges_of", "filters", "held_store", "id",
    "include_launch", "job", "job_id", "job_ids", "key", "keys", "launch_states", "light", "limit", "live_store_id",
    "mode", "project", "projects", "reading", "receipt", "record", "request", "requests", "service", "session_id",
    "states", "store_id", "token", "update", "value",
}
"""Parameters of the Host's calls that name no Store by its path. `held_store`, `live_store_id` and `store_id` name a
Store by its key. A key alone is enough only where the Host's answer is not read against the Store; a call that is
(`bindings`, `hold_output`) also takes the Store's path."""

ANSWERED_FROM_THE_RECORD = {("address_requests", "addresses")}
"""Parameters that name a Store's path and that the Host answers from its own record, opening no Store."""

ANSWERED_BY_THE_HOST = {
    "acknowledge_collection", "adopt_session", "claim_session_close", "job_frame", "job_log", "ping",
    "recover_session_close", "retire_runtime", "session_epoch", "session_status", "shutdown", "warm",
}
"""Calls the Host answers itself, with no argument that names a Store."""

SAMPLES = {
    protocol.StoreRoot: "/store",
    protocol.StoreAt: ["/store", []],
    protocol.AdmissionItems: [{"job": {"launch": {"payload": {"manifest_root": "/store"}}}}, {"job": None}],
}


def test_every_parameter_that_names_a_store_by_its_path_is_typed_as_naming_one():
    """Caught: a Host call whose arguments name a Store by its path, with the parameter not typed as naming a Store (a
    new call, or a new parameter of one), so the daemon answers it on a keyed reader as if it read no Store."""
    calls = set(protocol.OPERATIONS)
    assert {call for call in calls if getattr(Store, call, None) is None} == ANSWERED_BY_THE_HOST
    unknown = []
    for call in sorted(calls - ANSWERED_BY_THE_HOST):
        naming = dict(daemon._store_parameters(call))
        for name in inspect.signature(getattr(Store, call)).parameters:
            if name == "self":
                continue
            if name in naming:
                assert daemon._named_roots(call, {name: SAMPLES[naming[name]]}) == {"/store"}, (call, name)
            elif name not in NAMES_NO_STORE and (call, name) not in ANSWERED_FROM_THE_RECORD:
                unknown.append((call, name))
    assert not unknown, f"type each parameter that names a Store by its path as protocol.StoreRoot: {unknown}"
