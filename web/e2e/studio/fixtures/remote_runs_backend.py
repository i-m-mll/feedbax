"""Run the real Studio with a disposable venue and test attester."""

import os
import sys
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from time import monotonic, sleep

from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.contracts.refusal import ProviderNotAnswering, Refused
from feedbax.desktop.release import AppPaths
from feedbax.orchestration.session import ProviderBill, SessionDriver, SessionOpeningFailed
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support.browser_seed_actions import NonSeed
from tests.support.session_rehearsal import ISSUER_KEY, _authorization
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider, verify_authorization
from tests.support.store_transport import loopback_store
from web.e2e.studio.fixtures.studio_service import run


class RehearsalVenue(LocalVenueProvider):
    def review_quote(self, request):
        if (self.root.parent / "provider-unreachable").exists():
            raise Refused(ProviderNotAnswering(provider="The provider"))
        return StudioVenueQuote(self.hourly_microusd(request))

    def inventory(self):
        deadline = monotonic() + 14
        while (self.root.parent / "queue-gate").exists():
            if monotonic() >= deadline:
                raise TimeoutError("The fixture did not release the queue gate.")
            sleep(.05)
        return super().inventory()

    def realize(self, resource, launch, *, adoption_token, controller_token, opening):
        opening("starting_host")
        deadline = monotonic() + 14
        while (self.root.parent / "opening-gate").exists():
            if monotonic() >= deadline:
                raise TimeoutError("The fixture did not release the opening gate.")
            sleep(.05)
        if (self.root.parent / "opening-refusal").exists():
            raise SessionOpeningFailed("The worker service could not be started.")
        return super().realize(
            resource, launch, adoption_token=adoption_token, controller_token=controller_token, opening=opening,
        )

    def machine_observation(self, resource):
        observation = super().machine_observation(resource)
        meter = self.root.parent / "meter"
        if meter.exists() and observation.state == "on":
            return observation.model_copy(update={"bill": ProviderBill(microusd=int(meter.read_text()), billed_ms=1_000)})
        return observation


ENTRY = "web.e2e.studio.fixtures.remote_runs_backend"


def desktop_app():
    from web.e2e.studio.fixtures.studio_service import desktop_app

    home = Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve()
    root = AppPaths.resolve(instance_root=home).state / "studio-e2e-remote"
    provider = RehearsalVenue(root / "venues")
    driver = SessionDriver(root / "controller", provider, verify_authorization=partial(verify_authorization, key=ISSUER_KEY))
    profile = SessionTargetProfile(
        kind="session", id="rehearsal", label="Rehearsal Machine", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=120_000,
    )
    connection = loopback_store(root / "stores", root / "ssh", download_gate=root / "download-gate").endpoint.connection

    def jobs(driver, session_id):
        state = driver.record(session_id)
        assert state.venue is not None
        venue = provider.directory(state.venue)
        return SessionJobs(driver, session_id, venue_jobs=VenueJobs(
            connection, python=sys.executable, cwd=Path.cwd(), host_root=venue / "host",
            projects_root=venue / "projects", stores_root=venue / "stores",
            worker_environment={"JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "0"},
        ))

    def attest(quote, request):
        return _authorization(request, expires_at_ms=quote.expires_at_ms, ceiling_microusd=quote.ceiling_microusd)

    transport = desktop_app(remote_runs=StudioRemoteRuns(
        (profile,), (StudioVenue(driver, ENVIRONMENT, jobs, 90, provider.review_quote),), attest=attest,
        refresh_seconds=.05, provider_retry_seconds=.5,
    ))
    app = transport.app
    application = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        try:
            async with application(app):
                yield
        finally:
            for state in driver.records():
                if state.phase != "open":
                    continue
                host = driver.attach(state.launch.request.id)
                running = host.session_status()["live_jobs"]
                if running:
                    host.stop(running, "force")
                    deadline = monotonic() + 8
                    while host.session_status()["live_jobs"]:
                        if monotonic() >= deadline:
                            raise TimeoutError("The isolated venue still has live workers.")
                        sleep(.05)
            for resource in provider.inventory():
                provider.remove(resource)

    app.router.lifespan_context = lifespan
    return transport


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a Studio whose remote runs use an isolated venue")}


if __name__ == "__main__":
    run(ENTRY)
