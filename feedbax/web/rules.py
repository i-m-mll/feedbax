"""The rules process: Studio's answers that are a function of their request alone, served apart from the Service.

The Service compiles projects on several threads, and any Python it runs waits for the interpreter lock behind them.
A draw of a Task's structure changes is a pure function of the task and the changes, so it is answered here, from its
request, by a process that holds no project, Store or session and keeps nothing between requests.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from importlib.resources import files
import json
import os
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp

from feedbax.contracts.studio_trials import (
    StudioTrialStructureDraw, StudioTrialStructureDrawn, StudioTrialStructureRefused, StudioTrialStructureRequest,
    StudioTrialTaskStructure,
)
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.task_structure import AddMember, SetSpan
from feedbax.tasks.structure import restructured_stored, shown_task
from feedbax.web.origin import StudioOrigin

STRUCTURE_ROUTE = "/structure"
_HEALTH_ROUTE = "/health"
_SAMPLE = "point-mass-reaching/documents/delayed-reaches-task.json"


def draw_structure(body: StudioTrialStructureRequest) -> StudioTrialStructureDraw:
    """The task the authoring read shows once ``body.changes`` are stored, or the Problem that refuses them."""
    start = body.structure
    after = restructured_stored(body.changes, start.task, start.stored, start.spellings)
    if isinstance(after, tuple):
        return StudioTrialStructureDraw(StudioTrialStructureRefused(kind="refused", problems=list(after)))
    return StudioTrialStructureDraw(StudioTrialStructureDrawn(kind="drawn", task=shown_task(after, start.scoped)))


async def _structure(request: Request) -> Response:
    try:
        body = StudioTrialStructureRequest.model_validate_json(await request.body())
    except ValidationError as error:
        return JSONResponse({"detail": diagnostic_detail(error)}, status_code=422)
    return Response(draw_structure(body).model_dump_json(by_alias=True), media_type="application/json")


async def _health(_: Request) -> Response:
    return PlainTextResponse("ready")


def warm() -> None:
    """Parse and draw a request for the shipped Delayed reaches task, so that a page's first draw does not pay for the
    parser's first use of each kind of value."""
    document = json.loads(files("feedbax.examples").joinpath(_SAMPLE).read_text())
    stored = StoredTaskDocument.model_validate(document["payload"])
    sample = StudioTrialStructureRequest(
        structure=StudioTrialTaskStructure(task=stored.lower(first=True), stored=stored),
        changes=[
            SetSpan(op="set_span", signal="goal", cell="hold-cue", first_epoch="hold", last_epoch="hold"),
            AddMember(op="add", member="variable", name="sample"),
        ],
    )
    draw_structure(StudioTrialStructureRequest.model_validate_json(sample.model_dump_json(by_alias=True)))


def create_rules_app(origins: frozenset[str]) -> ASGIApp:
    """The rules application, answering pages of ``origins`` across ports and refusing every other site."""
    app = Starlette(routes=[
        Route(STRUCTURE_ROUTE, _structure, methods=["POST"]),
        Route(_HEALTH_ROUTE, _health, methods=["GET"]),
    ])
    cors = CORSMiddleware(app, allow_origins=sorted(origins), allow_methods=["POST"], allow_headers=["content-type"])
    return StudioOrigin(cors, origins=origins)


@contextmanager
def rules_process(origins: Iterable[str], *, timeout: float = 60) -> Iterator[str]:
    """Run the rules process for pages of ``origins`` while the context lasts, yielding its origin once it answers.

    It ends with this process however this one ends, and its address is this process's for as long as it lives.
    """
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        fd = listener.fileno()
        command = [
            sys.executable, "-B", "-m", "feedbax.web.rules", "--fd", str(fd), "--owner", str(os.getpid()),
            *(argument for each in sorted(origins) for argument in ("--origin", each)),
        ]
        process = subprocess.Popen(command, pass_fds=(fd,))
        try:
            _wait_until_answered(origin, process, timeout)
            yield origin
        finally:
            process.terminate()
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _wait_until_answered(origin: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"The rules process exited with status {code} before it answered.")
        try:
            with urlopen(origin + _HEALTH_ROUTE, timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, ConnectionError, TimeoutError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(f"The rules process did not answer at {origin} within {timeout:.0f} s.")
        time.sleep(0.05)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    from feedbax.host.platform import end_with

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True, help="serve on this inherited listening socket")
    parser.add_argument("--owner", type=int, required=True, help="exit when this process exits")
    parser.add_argument("--origin", action="append", required=True, help="answer pages of this origin")
    args = parser.parse_args(argv)
    end_with(args.owner)
    warm()
    uvicorn.run(create_rules_app(frozenset(args.origin)), fd=args.fd, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
