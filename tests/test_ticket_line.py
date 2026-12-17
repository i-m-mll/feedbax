"""The refused line of a ticket stream is read by the Rust shell by its fault and by Python as a refusal."""

import json

from feedbax.contracts.refusal import BackendExited, FeedbaxDiffers, ProjectInvalid, Refused, ServiceStopping
from feedbax.desktop.control import ticket_refused, ticket_state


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
