"""The refused line of a ticket stream is read by the Rust shell by fault string and by Python as a refusal."""

import asyncio
import json

from feedbax.contracts.refusal import BackendExited, FeedbaxDiffers, ProjectInvalid, Refused, ServiceStopping, WindowMustReconnect, declared_refusals
from feedbax.desktop.control import TICKET_CODES, ticket_refused, ticket_state
from feedbax.desktop.transport import _refused_last

# The faults desktop/src-tauri/src/opening.rs deserializes, spelled there.
RUST_FAULTS = {
    "lock_stale", "sync_failed", "no_feedbax", "feedbax_differs", "host_differs", "not_found", "project_invalid",
    "backend_failed", "backend_exited", "stopping", "host_did_not_start", "host_disconnected", "host_unanswered",
}


def test_every_fault_the_shell_reads_is_a_declared_code():
    assert TICKET_CODES == RUST_FAULTS
    assert RUST_FAULTS <= declared_refusals().keys()


def test_a_refusal_crosses_the_line_with_its_members():
    sent = [
        Refused(FeedbaxDiffers(feedbax="/studio/feedbax")),
        Refused(BackendExited(status=3, log="/logs/backend.log")),
        Refused(ProjectInvalid(detail="bad folder")),
        Refused(ServiceStopping()),
    ]
    for refused in sent:
        line = json.loads(json.dumps(ticket_state(refused)))
        assert line["state"] == "refused" and "code" not in line
        assert line["fault"] == refused.refusals[0].code
        assert ticket_refused(line).refusals == refused.refusals
    assert ticket_state(sent[0])["feedbax"] == "/studio/feedbax"


def test_a_refusal_outside_the_ticket_set_reaches_the_shell_with_its_text():
    refused = Refused(WindowMustReconnect())
    assert refused.refusals[0].code not in TICKET_CODES

    async def opening():
        raise refused
        yield {}

    (line,) = asyncio.run(_collect(_refused_last(opening())))
    assert line["state"] == "refused" and line["fault"] == "window_must_reconnect"
    assert line["text"] == refused.refusals[0].line()
    assert ticket_refused(line).refusals == refused.refusals


async def _collect(states):
    return [state async for state in states]
