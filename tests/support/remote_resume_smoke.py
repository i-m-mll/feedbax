"""Builders shared by the tests of remote resume smoke."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

CEILING_MICROUSD = 400_000


@dataclass(frozen=True)
class VenueGate:
    """The smoke's gate on loopback machines: a publication gate whose holds name one machine's venue."""

    directory: Path

    def hold(self, session: UUID, update: int) -> None:
        venue = self.directory / session.hex
        venue.mkdir(exist_ok=True)
        (venue / f"hold-{update}").touch()

    def release(self, session: UUID) -> None:
        for hold in (self.directory / session.hex).glob("hold-*"):
            hold.unlink()


def loopback_owner(root: Path, *, host_environment: dict[str, str] | None = None):
    """The app's owner of remote runs, with one profile of loopback machines on This Mac, approving with Studio's
    Touch ID approval; the owner, its provider, its profile, its approval and the reason of each Touch ID prompt.
    ``host_environment`` adds to each machine's Host environment."""
    import sys

    from feedbax.contracts.execution_target import SessionTargetProfile
    from feedbax.desktop.attestation import DesktopApproval
    from feedbax.orchestration.session import KeepOpen, SessionDriver
    from feedbax.orchestration.session_jobs import SessionJobs
    from feedbax.orchestration.venue_jobs import VenueJobs
    from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
    from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
    from tests.support.store_transport import loopback_store

    prompts: list[str] = []

    def touch_id(_launcher, challenge, reason):
        prompts.append(reason)
        return challenge

    approval = DesktopApproval(root / "studio-approval.json", root / "launcher", native_proof=touch_id)
    provider = LocalVenueProvider(root / "provider", host_environment=host_environment)
    driver = SessionDriver(root / "controller", provider, verify_authorization=approval.verify)
    transport = loopback_store(root / "transfer", root / "ssh").endpoint.connection

    def venue_jobs(driver, session_id):
        directory = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            transport, python=sys.executable, cwd=Path.cwd(), host_root=directory / "host",
            projects_root=directory / "projects", stores_root=directory / "stores",
        ))

    profile = SessionTargetProfile(
        kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=CEILING_MICROUSD,
    )
    owner = StudioRemoteRuns(
        (profile,), (StudioVenue(driver, ENVIRONMENT, venue_jobs, 600, lambda _: StudioVenueQuote(provider.rate)),),
        attest=approval, spending=approval,
    )
    approval.spend = owner.session_spend
    return owner, provider, profile, approval, prompts
