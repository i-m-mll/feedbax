"""A deferred stop of Studio waits for remote sessions, whichever process recorded them."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.contracts.jobs import RemoteQuoteRequest, StudioMachineQuoteRow, StudioSavedTrainKey
from feedbax.desktop.__main__ import Retirement, _register_stop
from feedbax.desktop.release import ServiceRuntime
from feedbax.desktop.remote_control import register_remote_runs_control
from feedbax.desktop.transport import ScriptedWindows
from feedbax.host import HostClient
from feedbax.orchestration.session import SessionAuthorization, SessionDriver, recorded_live_sessions
from feedbax.web.app import create_app
from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
from tests.support.desktop_project_open import desktop_clients
from tests.support.desktop_idle_remote import Controller, PROFILE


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


@pytest.mark.parametrize("phase", ["opening", "open", "closing"])
def test_a_recorded_session_past_its_authorized_end_is_not_live(tmp_path, phase):
    """Mistake: a session whose machine its venue removed at its end stays live in the records for good, so every
    install and stop of Studio waits for it, or one before its end stops holding them."""
    root = tmp_path / "controller"
    controller = Controller(root)
    remote = StudioRemoteRuns((), (), attest=lambda *_: pytest.fail("nothing is approved"), controllers=(root,))
    before = controller.record(phase, ends_in_ms=60_000)
    controller.opening(recorded_ending_in_ms=-1)
    controller.record(phase, ends_in_ms=-1)
    controller.record(phase, ends_in_ms=-1, gone=True)
    assert set(remote.live_sessions()) == {before}, "past its end, a session is not live, nor is its unopened approval"


@pytest.mark.parametrize("phase", ["opening", "open", "closing"])
def test_a_recorded_session_is_live_up_to_its_authorized_end_at_the_time_asked(tmp_path, phase):
    """Mistake: the end is read from the present instead of the time the reader supplies, so a reader that asks about
    another time (an installer's staged release, a test) gets the present's answer."""
    root = tmp_path / "controller"
    controller = Controller(root)
    session = controller.record(phase, ends_in_ms=60_000)
    (record,) = controller.driver.records()
    end = record.launch.ends_at_ms
    assert [live.request.id for live in recorded_live_sessions(root, end - 1)] == [session]
    assert recorded_live_sessions(root, end) == ()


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
    " being opened, even with its machine read as off, and stops once only an open session read as off remains."
)
def test_a_deferred_stop_waits_for_a_session_being_opened(private_host, tmp_path, monkeypatch):
    """Mistake: one off reading of a machine that is booting hides it, and a deploy restarts Studio while it bills;
    or an open session whose machine is gone keeps Studio from ever being replaced."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    controller = Controller(tmp_path / "controller")
    booting = controller.record("opening", gone=True)
    controller.record("open", gone=True)
    profile, venue = controller.venue()
    remote = StudioRemoteRuns((profile,), (venue,), attest=lambda *_: pytest.fail("nothing is approved"))
    (tmp_path / "projects").mkdir()
    app = create_app(projects_dir=tmp_path / "projects", remote_runs=remote)
    register_remote_runs_control(app, remote, lambda: app.state.job_service)
    _, control, _ = desktop_clients(app)
    server = SimpleNamespace(should_exit=False)
    service = ServiceRuntime(Path(sys.executable), Path("uv"), None, Path(sys.executable).resolve().parent.parent, None)

    def live_sessions() -> list[str]:
        """The home backend's answer, as the Service asks it."""
        return control.get("/_desktop/remote-runs/live-sessions").json()["sessions"]

    _register_stop(app, server, ScriptedWindows(), Retirement(HostClient(private_host.root, interpreter=None), service, live_sessions))
    host = private_host.ping()["pid"]
    with TestClient(app):
        remote.observe(app.state.job_service)
        state = remote.state()
        assert state is not None
        assert [machine.session.state for machine in state.machines] == ["off", "off"], "both machines read as off"
        deferred = control.post("/_desktop/stop", json={"disposition": "defer"})
        assert deferred.status_code == 200, deferred.text
        assert deferred.json()["status"] == "deferred"
        assert deferred.json()["jobs"]["remote"] == [str(booting)]
        assert not server.should_exit and private_host.ping()["pid"] == host
        controller.close(booting)
        stopped = control.post("/_desktop/stop", json={"disposition": "defer"})
        assert stopped.json()["status"] == "ready_to_stop", stopped.text
        assert server.should_exit
