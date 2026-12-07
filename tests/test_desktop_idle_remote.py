"""A deferred stop of Studio waits for remote sessions, whichever process recorded them."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Literal
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.contracts.jobs import RemoteQuoteRequest, StudioMachineQuoteRow, StudioSavedTrainKey
from feedbax.desktop.__main__ import _register_stop
from feedbax.orchestration.session import SessionAuthorization, SessionDriver, SessionLaunch, SessionRecord, SessionRequest
from feedbax.orchestration.session_jobs import ApprovedSessionRuns
from feedbax.web.app import create_app
from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
from tests.test_desktop_project_open import _desktop_clients

PROFILE = "idle"


def _launch(target: str) -> SessionLaunch:
    now = time.time_ns() // 1_000_000
    request = SessionRequest(
        id=uuid4(), target=target, resources={"compute": 1}, environment=ENVIRONMENT,
        lifecycle=KeepOpen(), maximum_microusd=100_000,
    )
    authorization = SessionAuthorization(
        request_digest=request.digest, operator="local", method="fixture", evidence="fixture",
        expires_at_ms=now + 120_000, ceiling_microusd=request.maximum_microusd,
    )
    return SessionLaunch(
        request=request, authorization=authorization, adoption_sha256="b" * 64, acquired_at_ms=now, hourly_microusd=1,
    )


class Controller:
    """A session driver's state, written as another process would write it."""

    def __init__(self, root: Path) -> None:
        provider = LocalVenueProvider(root.parent / "venues")
        self.driver = SessionDriver(root, provider, verify_authorization=lambda _: None)
        ApprovedSessionRuns(self.driver, lambda *_: pytest.fail("nothing attaches"))
        self.target = provider.target

    def record(self, phase: Literal["opening", "open", "closing", "closed"]) -> UUID:
        record = SessionRecord(launch=_launch(self.target), phase=phase)
        self.write(record)
        return record.launch.request.id

    def write(self, record: SessionRecord) -> None:
        with self.driver.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO sessions(id, state, token) VALUES (?, ?, 'token')",
                (str(record.launch.request.id), record.model_dump_json()),
            )

    def close(self, session: UUID) -> None:
        (record,) = (record for record in self.driver.records() if record.launch.request.id == session)
        self.write(record.model_copy(update={"phase": "closed"}))

    def opening(self, *, submitted: bool = False, failure: str | None = None) -> UUID:
        launch = _launch(self.target)
        session = str(launch.request.id)
        approval = {"request": launch.request.model_dump(mode="json"), "authorization": {}, "hourly_microusd": 1}
        with self.driver.connection() as db:
            db.execute(
                "INSERT INTO session_delegations(session, token, request, submission) VALUES (?, ?, '{}', ?)",
                (session, session, "{}" if submitted else None),
            )
            db.execute(
                "INSERT INTO session_openings(session, approval, adoption_token, failure) VALUES (?, ?, 'token', ?)",
                (session, json.dumps(approval), failure),
            )
        return launch.request.id


def test_live_sessions_are_read_from_the_recorded_state_without_a_composed_venue(tmp_path):
    """Mistake: a session opened, opening, closing or approved-but-unopened reads as idle, so a deploy restarts
    Studio under it; or a settled one keeps Studio from ever being replaced."""
    controller = Controller(tmp_path / "controller")
    remote = StudioRemoteRuns((), (), attest=lambda *_: pytest.fail("nothing is approved"),
                              controllers=(tmp_path / "controller",))
    assert remote.live_sessions() == ()
    live = {
        controller.record("opening"), controller.record("open"), controller.record("closing"), controller.opening(),
    }
    controller.record("closed")
    controller.opening(submitted=True)
    controller.opening(failure="The machine refused initialization.")
    assert set(remote.live_sessions()) == live


def test_a_machine_being_approved_is_live(tmp_path):
    """Mistake: a restart during the owner's Touch ID approval of a machine reads as idle."""
    provider = LocalVenueProvider(tmp_path / "venues")
    driver = SessionDriver(tmp_path / "controller", provider, verify_authorization=lambda _: None)
    venue = StudioVenue(driver, ENVIRONMENT, lambda *_: pytest.fail("nothing opens"), 90,
                        lambda request: StudioVenueQuote(provider.hourly_microusd(request)))
    profile = SessionTargetProfile(
        kind="session", id=PROFILE, label="Idle machine", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(), maximum_microusd=90_000,
    )
    seen: list[tuple[UUID, ...]] = []

    def attest(quote, request):
        seen.append(remote.live_sessions())
        return SessionAuthorization(
            request_digest=request.digest, operator="local", method="fixture", evidence="fixture",
            expires_at_ms=quote.expires_at_ms, ceiling_microusd=quote.ceiling_microusd,
        )

    remote = StudioRemoteRuns((profile,), (venue,), attest=attest)
    row = StudioMachineQuoteRow(key=StudioSavedTrainKey(variant="default", step="train", row="default"), label="Train", axes={})
    quote = remote.quote_machine(RemoteQuoteRequest(project="p", target=PROFILE, rows=[row], environment=None))
    assert remote.live_sessions() == ()
    assert remote.attest(quote.id, "p")
    assert seen == [(quote.id,)]
    assert remote.live_sessions() == (quote.id,), "an approved machine not yet staged is live"


@pytest.mark.real_process(
    "Studio's service stop, deferred, leaves a real idle Host and the service running while a recorded session is"
    " open, and stops once it is closed."
)
def test_a_deferred_stop_waits_for_an_open_remote_session(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    controller = Controller(tmp_path / "controller")
    session = controller.record("open")
    remote = StudioRemoteRuns((), (), attest=lambda *_: pytest.fail("nothing is approved"),
                              controllers=(tmp_path / "controller",))
    (tmp_path / "projects").mkdir()
    app = create_app(
        projects_dir=tmp_path / "projects", desktop_release=Path(sys.executable).resolve().parent.parent,
        remote_runs=remote,
    )
    _, control, _ = _desktop_clients(app)
    server = SimpleNamespace(should_exit=False)
    _register_stop(app, server)
    host = private_host.ping()["pid"]
    with TestClient(app):
        deferred = control.post("/_desktop/stop", json={"disposition": "defer"})
        assert deferred.status_code == 200, deferred.text
        assert deferred.json()["status"] == "deferred"
        assert deferred.json()["jobs"]["remote"] == [str(session)]
        assert not server.should_exit and private_host.ping()["pid"] == host
        controller.close(session)
        stopped = control.post("/_desktop/stop", json={"disposition": "defer"})
        assert stopped.json()["status"] == "ready_to_stop", stopped.text
        assert server.should_exit
