"""Private background Activity commands and live window presence."""

from __future__ import annotations

import asyncio
from collections import deque
import json
from threading import Event, Lock
import time
from typing import Any, NamedTuple

from fastapi import APIRouter, Depends, FastAPI, Header
from pydantic import PositiveInt, TypeAdapter, ValidationError

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_inputs import ProjectName
from feedbax.desktop.control import CONTROL_ROUTE
from feedbax.contracts.jobs import JobStatus
from feedbax.contracts.refusal import ActivityReleaseDiffers, Refused
from feedbax.feeds import Changed, Cursor, Follower
from feedbax.host import HostClient
from feedbax.host.protocol import LIVE_STATES, EventPage, HostCursor, StopMode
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


class Notice(NamedTuple):
    """A Studio run that succeeded or failed, at the Host event that ended it."""

    position: int
    job: str
    project: str
    name: str
    status: JobStatus


_NOTICES = 256
"""Notices held for the menu bar, which takes one a read; with more unread, the oldest are dropped."""
_PROBE_SECONDS = 0.5
"""How long after it found no Host the follower looks for one again."""
_LIVE_KINDS = frozenset({"progress", "phase"})
"""The event kinds that neither admit nor end a job, and that a running job makes many of."""


class BackgroundActivity:
    """The Host's live Studio jobs and the runs that ended, held from its events; no read here calls the Host.

    One `Follower`, started by the first `read`, lists the live jobs and then reads only the rows of the jobs an event
    admits, ends or otherwise changes. It neither starts the Host nor counts as its use. With no Host there are no live
    jobs, and they are listed again once there is one. It follows from the cursor of the first `read`, so a run that
    ended while the Service was not running is noticed too."""

    def __init__(self, host: HostClient) -> None:
        """Follow through ``host``, a client of this object's own, which `close` closes."""
        self._host = host
        self._lock = Lock()
        self._closing = Event()
        self._follower: Follower | None = None
        self._listed = False
        self._live: set[str] = set()
        self._cursor: Cursor | None = None
        self._notices: deque[Notice] = deque(maxlen=_NOTICES)

    def read(self, after: Cursor | None) -> tuple[Cursor | None, int, Notice | None]:
        """The number of live jobs, and the first notice after ``after`` with its cursor, or with none the cursor held.
        A cursor of another Host database gets no notice."""
        with self._lock:
            if self._follower is None and not self._closing.is_set():
                self._cursor = after
                self._follower = Follower(self._changes, after, retry_limit=5.0, name="background-activity")
                self._follower.start()
            held = self._cursor
            if held is None:
                return after, len(self._live), None
            if after is not None and after.instance == held.instance:
                for notice in self._notices:
                    if notice.position > after.position:
                        return Cursor(held.instance, notice.position), len(self._live), notice
            return held, len(self._live), None

    def live(self) -> list[str]:
        with self._lock:
            return sorted(self._live)

    def close(self) -> None:
        """Stop following, interrupting a call the Host has not answered."""
        with self._lock:
            self._closing.set()
            follower = self._follower
        self._host.close()
        if follower is not None:
            follower.close()

    def _changes(self, after: Cursor | None, wait: float) -> Changed:
        try:
            if not self._listed:
                return Changed(frozenset(), self._list())
            page = self._host.events(wire_cursor(after), wait=wait, start_host=False, background=True)
            if "read_again" in page:
                with self._lock:
                    self._listed, self._cursor = False, None
                return Changed(frozenset(), host_cursor(page["cursor"]))
            return self._apply(page)
        except Refused as error:
            if not self._closing.is_set():
                if not host_absent(error):
                    raise
                with self._lock:
                    self._listed = False
                    self._live.clear()
                self._closing.wait(_PROBE_SECONDS)
            return Changed(frozenset(), after or _NOWHERE)

    def _list(self) -> Cursor:
        """Read the live jobs, and give the cursor to follow from: the one held, unless the Host cannot answer from it."""
        snapshot = self._host.jobs_snapshot(states=sorted(LIVE_STATES), start_host=False, background=True)
        head = host_cursor(snapshot["cursor"])
        with self._lock:
            held = self._cursor
            if held is None or held.instance != head.instance or held.position > head.position:
                self._notices.clear()
                self._cursor = held = head
            self._live = {str(row["id"]) for row in snapshot["jobs"] if is_studio_job(row)}
            self._listed = True
            return held

    def _apply(self, page: EventPage) -> Changed:
        changed = {event["job_id"] for event in page["events"] if event["kind"] not in _LIVE_KINDS}
        rows = {
            str(row["id"]): row
            for row in (
                self._host.jobs_snapshot(job_ids=sorted(changed), start_host=False, background=True)["jobs"]
                if changed else ()
            )
            if is_studio_job(row)
        }
        notices = [
            notice for event in page["events"]
            if event["kind"] == "terminal" and (row := rows.get(event["job_id"])) is not None
            and (notice := _notice(event["cursor"], row)) is not None
        ]
        cursor = host_cursor(page["cursor"])
        with self._lock:
            self._live -= changed
            self._live |= {job for job, row in rows.items() if row["state"] in LIVE_STATES}
            self._notices.extend(notices)
            self._cursor = cursor
        return Changed(frozenset(changed), cursor)


_NOWHERE = Cursor("", 0)


def _notice(position: int, row: dict[str, Any]) -> Notice | None:
    """The notice of the run of ``row``, which ended at ``position``, when it failed or its result is intact."""
    if row["state"] not in {"succeeded", "failed"}:
        return None
    status, _ = job_status(
        row, result=row["state"] != "succeeded" or recorded_result(recorded_view(row), row, result_intact),
    )
    if status not in {JobStatus.SUCCEEDED, JobStatus.FAILED}:
        return None
    return Notice(position, row["id"], row["project"], row["data"]["label"], status)


def register_activity(app: FastAPI, release: str, host: HostClient, activity: BackgroundActivity) -> None:
    """Serve the menu bar from ``activity``; only Stop All calls ``host``."""
    prefix = f"{CONTROL_ROUTE}/activity"
    gui: _WindowPresence | None = None
    last_report = 0.0
    open_until = 0.0
    intent = 0

    async def check_release(x_feedbax_release: str | None = Header(None)) -> None:
        if x_feedbax_release != release:
            raise Refused(ActivityReleaseDiffers())

    router = APIRouter(prefix=prefix, dependencies=[Depends(check_release)], include_in_schema=False)

    def current_gui() -> _WindowPresence | None:
        return gui if time.monotonic() - last_report < 3 else None

    @router.get("")
    async def read(after: str | None = None):
        """``after`` is the JSON of a cursor this route returned, which the menu bar keeps without reading."""
        sent = None if after is None else json.loads(after)
        cursor, count, terminal = activity.read(_cursor(sent))
        window = current_gui()
        notice = None
        if terminal is not None:
            notice = {
                "id": terminal.job, "project": terminal.project, "name": terminal.name, "status": terminal.status,
            }
        return {
            "after": sent,
            "cursor": wire_cursor(cursor),
            "count": count,
            "terminal": notice,
            "window": window.model_dump(include={"pid", "project"}) if window is not None else None,
        }

    @router.post("/stop")
    async def stop(body: _StopAll):
        active = activity.live()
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
