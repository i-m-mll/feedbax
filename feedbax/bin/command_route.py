"""The command route: a client's ``feedbax`` command line, run in this backend on the state it holds.

The reply streams what the command writes as it writes it, one JSON object per line: ``{"stream": "stdout" |
"stderr", "text": ...}`` for each line the command writes, then ``{"exit_code": n}``. Each line that is ready when the
reply is next sent goes in the same chunk. A command refused writes its
refusals to stderr and ends with exit code 2 (`CommandOutput.refused`); anything else it raises is a defect, written
as its ref and ending with exit code 1, its traceback in Studio's log under the ref. A reply that ends without an exit
code is a backend that ended before the command did.

The backend entries register it, since the commands sit above the web application.
"""

import json
from collections.abc import Iterator
from io import TextIOBase
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from typing import TYPE_CHECKING, Literal

from feedbax.bin.client import COMMAND_ROUTE
from feedbax.bin.project_commands import CommandOutput, run_project_command, wants_json
from feedbax.contracts.base import StrictModel
from feedbax.contracts.refusal import Place, Refused, ValueNotValid, defect_ref
from feedbax.phases import by_request

if TYPE_CHECKING:
    from fastapi import FastAPI

class CommandRequest(StrictModel):
    argv: list[str]
    """The command's name, then its arguments, as the client was given them."""
    cwd: Path
    """The client's working directory, against which relative paths in ``argv`` resolve."""
    environment: dict[str, str] = {}
    """The client's values of the variables a command reads (`CLIENT_VARIABLES`)."""


type _Event = tuple[Literal["stdout", "stderr"], str] | int
"""A line a command wrote to a stream, or its exit code."""


class _LineStream(TextIOBase):
    """A stream that hands each complete line written to it to ``events``, and what is left when it closes."""

    def __init__(self, name: Literal["stdout", "stderr"], events: SimpleQueue[_Event]) -> None:
        self._name = name
        self._events = events
        self._pending = ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        *lines, self._pending = (self._pending + text).split("\n")
        for line in lines:
            self._events.put((self._name, line + "\n"))
        return len(text)

    def close(self) -> None:
        if self._pending:
            self._events.put((self._name, self._pending))
            self._pending = ""
        super().close()


def _chunks(events: SimpleQueue[_Event]) -> Iterator[str]:
    """The reply, a chunk each time the command has written something since the last: each line that is ready by then
    goes in the one chunk, since each chunk is a crossing from the response's thread to the event loop and back."""
    done = False
    while not done:
        ready = [events.get()]
        while not isinstance(ready[-1], int) and not events.empty():
            ready.append(events.get_nowait())
        done = isinstance(ready[-1], int)
        yield "".join(
            json.dumps({"exit_code": event} if isinstance(event, int) else {"stream": event[0], "text": event[1]}) + "\n"
            for event in ready
        )


def register_command_route(app: "FastAPI") -> None:
    from fastapi import Request
    from fastapi.responses import StreamingResponse

    @app.post(COMMAND_ROUTE)
    def run_command(body: CommandRequest, request: Request) -> StreamingResponse:
        if not body.cwd.is_absolute():
            raise Refused(ValueNotValid(at=Place(pointer="/cwd")))
        events: SimpleQueue[_Event] = SimpleQueue()
        stdout, stderr = _LineStream("stdout", events), _LineStream("stderr", events)

        def run() -> None:
            code = 1
            try:
                code = run_project_command(
                    request.app.state, body.argv, cwd=body.cwd, environment=body.environment,
                    stdout=stdout, stderr=stderr,
                )
            except BaseException as error:
                code = CommandOutput(body.argv[0] if body.argv else "", json=wants_json(body.argv[1:]), stderr=stderr).defect(
                    defect_ref(error, f"the command {body.argv[:1]}"),
                )
            finally:
                stdout.close()
                stderr.close()
                events.put(code)

        Thread(target=by_request(run), name=f"command {body.argv[:1]}", daemon=True).start()
        return StreamingResponse(_chunks(events), media_type="application/x-ndjson")
