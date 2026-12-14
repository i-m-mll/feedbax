"""Reach a Host that a test starts or serves, by the product's `feedbax.process_state.reach`, within the hang limit."""

from __future__ import annotations

import threading
from pathlib import Path

from feedbax.process_state import Failed, Kind, Ready, Start, reach
from feedbax.host.protocol import JsonObject
from tests.support.hang import HANG_SECONDS


def reached(kind: Kind[JsonObject], *, start: Start | None, log: Path | None = None) -> JsonObject:
    """The identity of the Host of `kind` once it answers. A Host that is absent, exits unanswered, or does not answer
    within the hang limit fails the test; `log` names where to look."""
    outcome: list = []
    thread = threading.Thread(target=lambda: outcome.append(reach(kind, start=start)), daemon=True)
    thread.start()
    thread.join(HANG_SECONDS)
    if not outcome:
        raise AssertionError(f"The Host did not answer within {HANG_SECONDS} s; see {log}.")
    match outcome[0]:
        case Ready(identity=identity):
            return identity
        case Failed(status=status):
            raise AssertionError(f"The Host exited at start with status {status}; see {log}.")
        case other:
            raise AssertionError(f"The Host is {other}; see {log}.")
