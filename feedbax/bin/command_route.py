"""The command route: a client's ``feedbax`` command line, run in this backend on the state it holds.

The reply streams what the command writes as it writes it, one JSON object per line: ``{"stream": "stdout" |
"stderr", "text": ...}`` for each line the command writes, then ``{"exit_code": n}``. A reply that ends without an
exit code is a command that failed in the backend.

The backend entries register it, since the commands sit above the web application.
"""

import json
import logging
from collections.abc import Iterator
from io import TextIOBase
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from typing import TYPE_CHECKING, Literal

from feedbax.bin.client import COMMAND_ROUTE
from feedbax.bin.project_commands import run_project_command
from feedbax.contracts.base import StrictModel

if TYPE_CHECKING:
    from fastapi import FastAPI

_LOG = logging.getLogger(__name__)


class CommandRequest(StrictModel):
    argv: list[str]
    """The command's name, then its arguments, as the client was given them."""
    cwd: Path
    """The client's working directory, against which relative paths in ``argv`` resolve."""
    environment: dict[str, str] = {}
    """The client's values of the variables a command reads (`CLIENT_VARIABLES`)."""


type _Event = tuple[Literal["stdout", "stderr"], str] | int | None
"""A line a command wrote to a stream, its exit code, or None when it raised."""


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


def register_command_route(app: "FastAPI") -> None:
    from fastapi import HTTPException, Request
    from fastapi.responses import StreamingResponse

    @app.post(COMMAND_ROUTE)
    def run_command(body: CommandRequest, request: Request) -> StreamingResponse:
        if not body.cwd.is_absolute():
            raise HTTPException(422, "The working directory must be absolute.")
        events: SimpleQueue[_Event] = SimpleQueue()
        stdout, stderr = _LineStream("stdout", events), _LineStream("stderr", events)

        def run() -> None:
            code = None
            try:
                code = run_project_command(
                    request.app.state, body.argv, cwd=body.cwd, environment=body.environment,
                    stdout=stdout, stderr=stderr,
                )
            except BaseException:
                _LOG.exception("The command %s failed.", body.argv[:1])
            finally:
                stdout.close()
                stderr.close()
                events.put(code)

        def lines() -> Iterator[str]:
            while not isinstance(event := events.get(), int | None):
                stream, text = event
                yield json.dumps({"stream": stream, "text": text}) + "\n"
            if event is not None:
                yield json.dumps({"exit_code": event}) + "\n"

        Thread(target=run, name=f"command {body.argv[:1]}", daemon=True).start()
        return StreamingResponse(lines(), media_type="application/x-ndjson")
