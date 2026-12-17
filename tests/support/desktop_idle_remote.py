"""Builders shared by the tests of desktop idle remote."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import pytest

from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.orchestration.session import (
    ProviderResource,
    SessionAuthorization,
    SessionDriver,
    SessionLaunch,
    SessionRecord,
    SessionRequest,
)
from feedbax.orchestration.session_jobs import ApprovedSessionRuns
from feedbax.web.services.remote_runs import StudioVenue, StudioVenueQuote
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider

PROFILE = "idle"


def _launch(target: str, ends_in_ms: int | None = None) -> SessionLaunch:
    """``ends_in_ms``: the session's authorized end, from now (negative: already past); by default far away."""
    now = time.time_ns() // 1_000_000
    request = SessionRequest(
        id=uuid4(), target=target, resources={"compute": 1}, environment=ENVIRONMENT,
        lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=100_000, profile=PROFILE,
    )
    authorization = SessionAuthorization(
        request_digest=request.digest, operator="local", method="fixture", evidence="fixture",
        expires_at_ms=now + 120_000, ceiling_microusd=request.maximum_microusd,
    )
    if ends_in_ms is None:
        return SessionLaunch(
            request=request, authorization=authorization, adoption_sha256="b" * 64, acquired_at_ms=now, hourly_microusd=1,
        )
    hour_ms = 3_600_000
    return SessionLaunch(
        request=request, authorization=authorization, adoption_sha256="b" * 64,
        acquired_at_ms=now + ends_in_ms - hour_ms, hourly_microusd=request.maximum_microusd,
    )


class Controller:
    """A session driver's state, written as another process would write it."""

    def __init__(self, root: Path) -> None:
        self.provider = LocalVenueProvider(root.parent / "venues")
        self.driver = SessionDriver(root, self.provider, verify_authorization=lambda _: None)
        ApprovedSessionRuns(self.driver, lambda *_: pytest.fail("nothing attaches"))
        self.target = self.provider.target

    def record(
        self, phase: Literal["opening", "open", "closing", "closed"], *,
        machine: Literal["on", "exited", "gone"] | None = None, ends_in_ms: int | None = None,
    ) -> UUID:
        """``machine``: the session has a machine that its provider lists running (``on``), lists stopped for good
        (``exited``), or no longer has (``gone``); the last two read as off. No Host runs on it. ``ends_in_ms``: see
        `_launch`."""
        launch = _launch(self.target, ends_in_ms)
        venue = ProviderResource(id=launch.request.id.hex, intent=launch.intent, kind="venue") if machine else None
        if venue is not None and machine != "gone":
            self.provider._write_resource(venue)
            if machine == "on":
                (self.provider.directory(venue) / "realization.json").touch()
            else:
                self.provider.exited(venue)
        record = SessionRecord(launch=launch, phase=phase, venue=venue)
        self.write(record)
        return record.launch.request.id

    def venue(self) -> tuple[SessionTargetProfile, StudioVenue]:
        profile = SessionTargetProfile(
            kind="session", id=PROFILE, label="Idle machine", driver=self.target,
            resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=90_000,
        )
        return profile, StudioVenue(
            self.driver, ENVIRONMENT, lambda *_: pytest.fail("no Host is reached"), 90,
            lambda request: StudioVenueQuote(self.provider.hourly_microusd(request)),
        )

    def write(self, record: SessionRecord) -> None:
        with self.driver.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO sessions(id, state, token) VALUES (?, ?, 'token')",
                (str(record.launch.request.id), record.model_dump_json()),
            )

    def close(self, session: UUID) -> None:
        (record,) = (record for record in self.driver.records() if record.launch.request.id == session)
        self.write(record.model_copy(update={"phase": "closed"}))

    def opening(
        self, *, submitted: bool = False, failure: str | None = None, recorded_ending_in_ms: int | None = None,
    ) -> UUID:
        """``recorded_ending_in_ms``: the opening's session is also recorded, open, ending then (see `_launch`)."""
        launch = _launch(self.target, recorded_ending_in_ms)
        if recorded_ending_in_ms is not None:
            self.write(SessionRecord(launch=launch, phase="open"))
        session = str(launch.request.id)
        approval = {"request": launch.request.model_dump(mode="json"), "authorization": {}, "hourly_microusd": 1}
        with self.driver.connection() as db:
            db.execute(
                "INSERT INTO session_delegations(session, token, request, submission, failure) VALUES (?, ?, ?, ?, ?)",
                (session, session, json.dumps({"run_keys": [{"variant": "main", "step": "train", "row": "row"}]}),
                 "{}" if submitted else None, failure),
            )
            db.execute(
                "INSERT INTO session_openings(session, approval, adoption_token) VALUES (?, ?, 'token')",
                (session, json.dumps(approval)),
            )
        return launch.request.id
