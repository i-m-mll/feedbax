"""Forward a project command to the project's backend, through the Service of the addressed home."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys

from feedbax.bin.project_commands import CommandOutput, client_environment

COMMAND_ROUTE = "/api/commands"
_TICKET_SECONDS = 600
"""How long the Service may stay silent while it prepares the project's environment, which uv may take minutes for."""


def forward(name: str, argv: Sequence[str], *, home: Path | None, project: Path, json: bool) -> int:
    """Run ``feedbax <name> <argv>`` in the backend of the project at ``project``, print what it writes, and return
    its exit code."""
    import httpx

    from feedbax.desktop.connection import SessionRefused, open_window
    from feedbax.desktop.control import TicketRefused, call_control
    from feedbax.desktop.release import SERVICE_PROTOCOL, addressed_home
    from feedbax.desktop.service import ServiceFailed, StudioNotRunning, service_at

    output = CommandOutput(name, json=json)
    cwd = Path.cwd()
    where = str(cwd / project)

    def refuse(code: str, detail: str) -> int:
        output.error(code, detail, path=where, address=where)
        return 2

    def relay(state: str) -> None:
        if not json:
            print(f"feedbax {name}: Studio is {state} the project's backend.", file=sys.stderr)

    def busy() -> None:
        if not json:
            print(f"feedbax {name}: Studio is busy; waiting.", file=sys.stderr)

    try:
        with service_at(addressed_home(home), on_busy=busy) as control:
            protocol = call_control(control, "health")["protocol"]
            if protocol != SERVICE_PROTOCOL:
                return refuse(
                    "protocol_differs",
                    f"the Studio Service speaks protocol {protocol}; this command speaks {SERVICE_PROTOCOL}.",
                )
            with open_window(
                control, {"project_path": where}, client=f"feedbax {name}", timeout=_TICKET_SECONDS, on_state=relay,
            ) as window:
                response = window.client.post(
                    COMMAND_ROUTE, json={"argv": [name, *argv], "cwd": str(cwd), "environment": client_environment()},
                    timeout=httpx.Timeout(60, read=None),
                )
    except StudioNotRunning as error:
        return refuse("studio_not_running", str(error))
    except ServiceFailed as error:
        return refuse("service_failed", str(error))
    except TicketRefused as error:
        return refuse(f"ticket_{error.fault}", f"Studio refused the project: {error.fault}.")
    except (SessionRefused, httpx.HTTPError, OSError) as error:
        return refuse("studio_unreachable", f"Studio did not answer: {error}")
    if response.status_code != 200:
        return refuse("command_failed", f"the project's backend answered HTTP {response.status_code}: {response.text}")
    result = response.json()
    sys.stdout.write(result["stdout"])
    sys.stderr.write(result["stderr"])
    return result["exit_code"]
