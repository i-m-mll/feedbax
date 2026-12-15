"""What the Service asks a backend about the projects it uses: which were used and when, and to read one again after an
update, so that what an update made unusable (`feedbax.keeping`) is made before a window or a command asks for it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
import logging
import time
from threading import Event
from typing import TYPE_CHECKING

from feedbax.contracts.base import StrictModel
from feedbax.contracts.refusal import Refused, RevisionChanged
from feedbax.desktop.control import CONTROL_ROUTE
from feedbax.desktop.in_use import UsedProject
from feedbax.desktop.transport import _streamed
from feedbax.keeping import noted
from feedbax.planner.compile_session import unasked, wait_for_quiet

if TYPE_CHECKING:
    from fastapi import FastAPI
    from starlette.datastructures import State

_LOG = logging.getLogger("uvicorn.error")


class _ReadAgain(StrictModel):
    project_id: str


def read_again(state: State, project_id: str, ended: Callable[[], bool] = lambda: False) -> None:
    """Compile every step of the project and read its results, as `feedbax status` does, so that both are kept.

    Nobody asked for it: each step waits until the process makes nothing that a window or a command asked for, it
    admits no run, and a read that arrives meanwhile shares the project's compile and goes first. It starts over, on
    what is already made, when the project's files change, and stops between steps once ``ended``."""
    started, steps = time.monotonic(), 0
    with unasked():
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
    _LOG.info("Read %d steps of %s again after an update in %.1f s.", steps, project_id, time.monotonic() - started)


def register_read_again(app: FastAPI) -> None:
    """Serve ``in-use`` and ``read-again`` on the control socket."""

    @app.get(CONTROL_ROUTE + "/in-use", include_in_schema=False)
    def in_use() -> dict:
        named = app.state.project_folders.locations.named
        projects = []
        for project, used in app.state.project_uses.last().items():
            try:
                location = named(project)
            except (OSError, ValueError, Refused):
                continue
            projects.append(UsedProject(path=location.path, inode=location.inode, used=used).model_dump(mode="json"))
        return {"projects": projects}

    @app.post(CONTROL_ROUTE + "/read-again", include_in_schema=False)
    async def read(request: _ReadAgain):
        """Answer at once, with signs of life until the read is done, then ``{"state": "read"}``."""
        async def states() -> AsyncGenerator[dict]:
            ended = Event()
            try:
                await asyncio.to_thread(read_again, app.state, request.project_id, ended.is_set)
            finally:
                ended.set()
                noted()
            yield {"state": "read"}

        return _streamed(states())
