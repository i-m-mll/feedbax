"""Private background Activity commands and live window presence."""

from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, Depends, FastAPI, Header
from pydantic import PositiveInt, TypeAdapter, ValidationError

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_inputs import ProjectName
from feedbax.desktop.control import CONTROL_ROUTE
from feedbax.contracts.jobs import JobStatus
from feedbax.contracts.refusal import ActivityReleaseDiffers, Refused
from feedbax.feeds import Cursor
from feedbax.host import HostClient
from feedbax.host.protocol import LIVE_STATES, HostCursor, StopMode
from feedbax.job_status import (
    host_absent, host_cursor, is_studio_job, job_status, recorded_result, recorded_view, result_intact, wire_cursor,
)


class _WindowPresence(StrictModel):
    pid: PositiveInt
    project: ProjectName | None
    ready: bool


class _StopAll(StrictModel):
    mode: StopMode


def _cursor(sent: object) -> Cursor | None:
    """The Host cursor the menu bar sent. A value that is not one is none, and the reply gives the current cursor."""
    try:
        return host_cursor(_HOST_CURSOR.validate_python(sent))
    except ValidationError:
        return None


_HOST_CURSOR = TypeAdapter(HostCursor)


def background_activity(
    host: HostClient, after: Cursor | None,
) -> tuple[Cursor | None, list[str], tuple[str, str, str, JobStatus] | None]:
    """Read active attempts and new terminal Activity rows without starting the Host or counting as its use.

    Reads the live jobs, the events after `after`, and the rows of the terminal events among them, so its work
    follows those and not the Host's finished jobs or history. A cursor the Host cannot answer from is answered
    with the current one and no row."""
    try:
        snapshot = host.jobs_snapshot(states=sorted(LIVE_STATES), start_host=False, background=True)
    except Refused as error:
        if host_absent(error):
            return after, [], None
        raise
    active = [row["id"] for row in snapshot["jobs"] if is_studio_job(row)]
    cursor = host_cursor(snapshot["cursor"])
    if after is None or after == cursor:
        return cursor, active, None
    page = host.events(wire_cursor(after), start_host=False, background=True)
    if "read_again" in page:
        return cursor, active, None
    events = [
        event for event in page["events"] if event["cursor"] <= cursor.position and event["kind"] == "terminal"
    ]
    ended = {event["job_id"] for event in events}
    terminal = {
        row["id"]: row
        for row in (
            host.jobs_snapshot(job_ids=tuple(ended), start_host=False, background=True)["jobs"]
            if ended else ()
        )
        if is_studio_job(row) and row["state"] in {"succeeded", "failed"}
    }
    for event in events:
        if (row := terminal.get(event["job_id"])) is None:
            continue
        status, _ = job_status(
            row, result=(
                row["state"] != "succeeded" or recorded_result(recorded_view(row), row, result_intact)
            ),
        )
        if status in {JobStatus.SUCCEEDED, JobStatus.FAILED}:
            return (
                Cursor(cursor.instance, event["cursor"]), active,
                (row["id"], row["project"], row["data"]["label"], status),
            )
    return Cursor(cursor.instance, min(cursor.position, page["cursor"]["position"])), active, None


def register_activity(app: FastAPI, release: str, host: HostClient) -> None:
    prefix = f"{CONTROL_ROUTE}/activity"
    gui: _WindowPresence | None = None
    last_report = 0.0
    open_until = 0.0
    intent = 0

    def check_release(x_feedbax_release: str | None = Header(None)) -> None:
        if x_feedbax_release != release:
            raise Refused(ActivityReleaseDiffers())

    router = APIRouter(prefix=prefix, dependencies=[Depends(check_release)], include_in_schema=False)

    def current_gui() -> _WindowPresence | None:
        return gui if time.monotonic() - last_report < 3 else None

    @router.get("")
    async def read(after: str | None = None):
        """``after`` is the JSON of a cursor this route returned, which the menu bar keeps without reading."""
        sent = None if after is None else json.loads(after)
        cursor, active, terminal = await asyncio.to_thread(background_activity, host, _cursor(sent))
        window = current_gui()
        notice = None
        if terminal is not None:
            job, project, name, status = terminal
            notice = {"id": job, "project": project, "name": name, "status": status}
        return {
            "after": sent,
            "cursor": wire_cursor(cursor),
            "count": len(active),
            "terminal": notice,
            "window": window.model_dump(include={"pid", "project"}) if window is not None else None,
        }

    @router.post("/stop")
    async def stop(body: _StopAll):
        _, active, _ = await asyncio.to_thread(background_activity, host, None)
        stopped = await asyncio.to_thread(host.stop, active, body.mode) if active else []
        return [{"job_id": item["job_id"], "error": item.get("error")} for item in stopped]

    @router.post("/open")
    async def open_activity():
        nonlocal open_until, intent
        intent += 1
        open_until = time.monotonic() + 20
        return {"pid": gui.pid if gui is not None else None}

    @router.post("/window")
    async def window_report(body: _WindowPresence):
        nonlocal gui, last_report
        gui, last_report = body, time.monotonic()
        return {"open": intent if body.ready and last_report < open_until else None}

    @router.post("/ack/{opened}")
    async def acknowledge(opened: int):
        nonlocal open_until
        if opened == intent:
            open_until = 0.0
        return {}

    app.include_router(router)
