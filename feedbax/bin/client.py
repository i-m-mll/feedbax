"""Forward a project command to the project's backend, through the Service of the addressed home."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import json
from pathlib import Path
import sys

from feedbax.bin.project_commands import CommandOutput, client_environment

COMMAND_ROUTE = "/api/commands"


def forward(name: str, argv: Sequence[str], *, home: Path | None, project: Path, json: bool) -> int:
    """Run ``feedbax <name> <argv>`` in the backend of the project at ``project``, print what it writes, and return
    its exit code."""
    import httpx

    from feedbax.desktop.connection import SessionRefused, open_window
    from feedbax.contracts.refusal import Refused, ServiceStopping
    from feedbax.desktop.control import TICKET_SILENCE_SECONDS
    from feedbax.desktop.release import addressed_home
    from feedbax.desktop.service import ServiceFailed, StudioNotRunning, await_install, service_at

    output = CommandOutput(name, json=json)
    cwd = Path.cwd()
    where = str(cwd / project)
    addressed = addressed_home(home)

    def refuse(refusal) -> int:
        from feedbax.contracts.refusal import Place

        return output.refused(refusal.within(Place(file=where)))

    states: list[str] = []

    def notice(text: str) -> None:
        if not json:
            print(f"feedbax {name}: {text}", file=sys.stderr)

    def relay(state: str) -> None:
        states.append(state)
        notice(f"Studio is {state} the project's backend.")

    def send() -> int | str:
        """The command's exit code once it has printed what the command wrote, or why the backend did not give one."""
        states.clear()
        service = service_at(addressed, on_busy=lambda: notice("Studio is busy; waiting."))
        with open_window(
            service.control, {"project_path": where}, client=f"feedbax {name}", timeout=TICKET_SILENCE_SECONDS,
            on_state=relay,
        ) as window, window.client.stream(
            "POST", COMMAND_ROUTE,
            json={"argv": [name, *argv], "cwd": str(cwd), "environment": client_environment()},
            timeout=httpx.Timeout(60, read=None),
        ) as response:
            if response.status_code != 200:
                return f"the project's backend answered HTTP {response.status_code}: {response.read().decode()}"
            return _relayed(response.iter_lines())

    def settled() -> int | str:
        """What `send` returns, reading the Service's state again when the Service it reached stopped before giving
        it a window, and once more when an installer was replacing the installed one."""
        while True:
            try:
                return send()
            except Refused as refused:
                if not any(isinstance(item, ServiceStopping) for item in refused.refusals):
                    raise
            except (FileNotFoundError, ConnectionRefusedError):
                pass
            except StudioNotRunning:
                if not await_install(addressed.paths, lambda: notice("Studio is installing an update; waiting.")):
                    raise

    try:
        response = settled()
    except (StudioNotRunning, ServiceFailed, Refused, TimeoutError, SessionRefused, httpx.HTTPError, OSError) as error:
        response = error
    if isinstance(response, int):
        return response
    from feedbax.contracts.refusal import Place

    return output.refused(_refusal(response, states).within(Place(file=where)))


def _refusal(answer: BaseException | str, states: list[str]):
    """Why the command has no exit code from the project's backend: what reaching it raised, or what the backend
    answered in its place."""
    from feedbax.contracts import refusal
    from feedbax.contracts.refusal import Refused
    from feedbax.desktop.control import TICKET_SILENCE_SECONDS
    from feedbax.desktop.service import ServiceFailed, StudioNotRunning

    match answer:
        case StudioNotRunning():
            return refusal.StudioNotRunning(detail=str(answer))
        case ServiceFailed():
            return refusal.ServiceFailed(detail=str(answer))
        case Refused():
            return answer.refusals[0]
        case TimeoutError() if states:
            return refusal.TicketWaiting(state=states[-1], seconds=TICKET_SILENCE_SECONDS)
        case BaseException():
            return refusal.StudioUnreachable(detail=str(answer))
        case str():
            return refusal.CommandFailed(detail=answer)


def _relayed(lines: Iterator[str]) -> int | str:
    """Print each line the command route streams as it arrives; the command's exit code, or why there is none."""
    streams = {"stdout": sys.stdout, "stderr": sys.stderr}
    for line in lines:
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            return f"the project's backend answered in a form this command does not read: {line[:200]}"
        if "exit_code" in event:
            return event["exit_code"]
        stream = streams[event["stream"]]
        stream.write(event["text"])
        stream.flush()
    return "the project's backend ended before the command did; Studio's log says why."
