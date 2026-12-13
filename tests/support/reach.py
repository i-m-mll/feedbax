"""Reach a Host that a test starts or serves, by the product's `feedbax.process_state.reach`, within the hang limit."""

from __future__ import annotations

import threading
from pathlib import Path

from feedbax.host import HostClient
from feedbax.process_state import Answer, Failed, Kind, Ready, Start, reach
from feedbax.host.protocol import JsonObject
from tests.support.hang import HANG_SECONDS


def answering(root: Path) -> Kind[JsonObject]:
    """The Host at `root`, ready once it replies to `ping` at all: a venue's Host refuses a `ping` without its session,
    and that refusal is its answer."""
    client = HostClient(root, interpreter=None)

    def answer(on_wait) -> Answer[JsonObject] | None:
        reply = client.answer(on_wait)
        return None if reply is None else Answer(reply)

    return Kind("Host", root / "host.lock", answer, lambda reply: True)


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
