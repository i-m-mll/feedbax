"""The read of a project after an update, so that what an update made unusable (`feedbax.keeping`) is made before a
window or a command asks for it, and the use of each project, by which the Service chooses those to read."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
import logging
import time
from threading import Event
from typing import TYPE_CHECKING

from feedbax.contracts.base import StrictModel
from feedbax.contracts.refusal import Refused, RevisionChanged
from feedbax.desktop.last_use import UsedProject
from feedbax.desktop.transport import READ_AGAIN, _streamed
from feedbax.keeping import noted
from feedbax.planner.compile_session import unasked, wait_for_quiet

if TYPE_CHECKING:
    from starlette.datastructures import State

    from feedbax.desktop.transport import DesktopTransport

_LOG = logging.getLogger("uvicorn.error")


class _ReadAgain(StrictModel):
    project_id: str
    ticket: str
    """The ticket with which the Service opened the project, which no window will exchange."""


def read_again(state: State, project_id: str, ended: Callable[[], bool] = lambda: False) -> None:
    """Compile every step of the project and read its results, as `feedbax status` does, and return once both are kept.

    Nobody asked for it: each step, and each result of a step, waits until the process makes nothing that a window or a command asked for, it
    admits no run, and a read that arrives meanwhile shares the project's compile and goes first. It starts over, on
    what is already made, when the project's files change, and stops between steps once ``ended``."""
    started, steps = time.monotonic(), 0
    with unasked(ended):
        while True:
            wait_for_quiet(ended)
            if ended():
                return
            try:
                progress = state.project_folders.plan_progress(project_id, revision=None)
                revision = progress.prepared.revision
                # A step at a time, and then the whole, which adds only what a read of every step reads besides.
                for wanted in (*({at} for at in progress.order), None):
                    wait_for_quiet(ended)
                    if ended():
                        return
                    state.project_plan.read(project_id, revision=revision, steps=wanted, exact=True)
                    steps += wanted is not None
            except Refused as refused:
                if isinstance(refused.refusals[0], RevisionChanged):
                    continue
                raise
            break
    if (compiles := state.project_folders.compiles) is not None:
        compiles.writer.wait()
    _LOG.info("Read %d steps of %s again after an update in %.1f s.", steps, project_id, time.monotonic() - started)


def used_projects(state: State) -> list[dict]:
    """The last use of each project this backend knows to have been used, as the Service records it."""
    projects = []
    for project, used in state.project_uses.last().items():
        try:
            location = state.project_folders.locations.named(project)
        except (OSError, ValueError, Refused):
            continue
        projects.append(UsedProject(path=location.path, inode=location.inode, used=used).model_dump(mode="json"))
    return projects


def register_read_again(transport: DesktopTransport) -> None:
    app = transport.app

    @app.post(READ_AGAIN, include_in_schema=False)
    async def read(request: _ReadAgain):
        """Answer at once, with signs of life until the read is done, then ``{"state": "read"}``."""
        transport.spend_ticket(request.ticket)

        async def states() -> AsyncGenerator[dict]:
            ended = Event()
            # Released before the answer ends, so that the Service can then ask whether the backend is unused.
            with transport.use.held():
                try:
                    await asyncio.to_thread(read_again, app.state, request.project_id, ended.is_set)
                finally:
                    ended.set()
                    noted()
            yield {"state": "read"}

        return _streamed(states())
