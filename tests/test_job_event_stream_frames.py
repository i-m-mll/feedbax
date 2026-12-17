"""The frames of the job event stream are the contract records a window reads, spelled by their aliases."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

from feedbax.contracts.jobs import (
    GuardViolated, JobOutcome, JobStatus, StudioActivityJob, StudioEventWatermark, StudioJobEvent,
    StudioJobEventHistory, StudioMachinesChanged, StudioVenueStream,
)
from feedbax.contracts.train_guard import GuardValue, GuardViolation
from feedbax.feeds import Cursor, Journal
from feedbax.jobs import ActivityEntry
from feedbax.web.api.jobs import job_events
from feedbax.web.services.job_activity import HostEvent
from feedbax.web.services.project_plan import MACHINES, VENUES, VenuesMoved
from tests.support.hang import HANG_SECONDS

PROJECT = "project"
VENUE = StudioVenueStream(session_id=uuid4(), stream_id="stream")


class _Venues:
    """A machines owner whose journal moves when the test says, with one venue event for the project."""

    followed_version = 3

    def __init__(self) -> None:
        self.journal = Journal("machines", 8)
        self.event = _failed_by_guard("venue-job", venue=VENUE)
        self.showing = asyncio.Event()

    @contextmanager
    def shown(self):
        self.showing.set()
        yield

    def venue_history(self, stream, *, after, through, projects):
        return StudioJobEventHistory(cursor=through, events=[self.event])


def _failed_by_guard(job: str, *, venue: StudioVenueStream | None = None) -> StudioJobEvent:
    guard = GuardViolation(
        holds="train_loss < 0", from_=2, through=9, update=4, replicate=0,
        values=(GuardValue(metric="train_loss", label="Train loss", value=1.5),),
    )
    return StudioJobEvent(
        cursor=1, job_id=job, project_id=PROJECT, request_id="train:" + "0" * 64, kind="terminal", data={},
        venue=venue, activity=StudioActivityJob(
            job_id=job, project_id=PROJECT, request_id="train:" + "0" * 64, kind="train", run_key="train",
            stage_id="train", scenario_id="default", label="Train", coordinates={}, status=JobStatus.FAILED,
            submitted_at_ms=0, ended_at_ms=1, allowed_actions=[],
            outcome=JobOutcome(outcome="failed", error=GuardViolated(guard=guard)),
        ),
    )


def _frame(text: str) -> tuple[str | None, str]:
    fields = dict(line.split(": ", 1) for line in text.strip().split("\n"))
    return fields.get("event"), fields["data"]


async def _frames(journal: Journal, remote: _Venues, after: str | None, count: int, *, move: bool) -> list[str]:
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        journal=journal, remote_runs=remote,
        project_uses=SimpleNamespace(held=lambda folders: contextmanager(lambda: (yield))()),
    )))
    response = await job_events(request, after=after, project=[PROJECT], machines=True)  # type: ignore[arg-type]
    frames = response.body_iterator
    got: list[str] = []
    try:
        if move:
            first = asyncio.ensure_future(anext(frames))
            await asyncio.wait_for(remote.showing.wait(), HANG_SECONDS)
            remote.journal.append({MACHINES, VENUES}, {VENUES: VenuesMoved({(VENUE.session_id, VENUE.stream_id): 0}, {
                (VENUE.session_id, VENUE.stream_id): 1,
            })})
            got.append(await asyncio.wait_for(first, HANG_SECONDS))
        while len(got) < count:
            got.append(await asyncio.wait_for(anext(frames), HANG_SECONDS))
    finally:
        await frames.aclose()
    return got


def test_every_frame_of_the_stream_validates_against_its_contract_by_alias():
    """Caught: a frame written under a field's Python name (a guard's ``from_`` for ``from``), which a window refuses,
    so that the job it reports as failed by a guard never shows its failure."""
    journal = Journal("backend", 8)
    start = journal.cursor
    journal.append(("job:job",), {"job:job": HostEvent(Cursor("host", 1), ActivityEntry(
        {"cursor": 1, "job_id": "job", "project": PROJECT, "requests": ["train:" + "0" * 64], "kind": "terminal",
         "data": {}, "time": 0.0},
        _failed_by_guard("job").activity,
    ))})

    async def read() -> tuple[list[str], list[str]]:
        live = await _frames(journal, _Venues(), f"{start.instance}:{start.position}", 3, move=True)
        again = await _frames(journal, _Venues(), None, 1, move=False)
        return live, again

    live, again = asyncio.run(read())
    kinds = {}
    for text in live + again:
        kind, data = _frame(text)
        kinds.setdefault(kind, []).append(data)
    assert set(kinds) == {None, "machines_changed", "venue_event", "read_again"}, kinds
    contract = {
        None: StudioJobEvent, "venue_event": StudioJobEvent, "machines_changed": StudioMachinesChanged,
        "read_again": StudioEventWatermark,
    }
    for kind, frames in kinds.items():
        for data in frames:
            contract[kind].model_validate_json(data, by_alias=True, by_name=False)
    for kind in (None, "venue_event"):
        (data,) = kinds[kind]
        assert '"from":2' in data and "from_" not in data
