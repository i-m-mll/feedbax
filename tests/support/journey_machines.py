"""The journey's machines: rows run on a loopback venue Host of the local venue provider and collected into the
project's Store as Studio collects them, through the owner's quote, approval and observation."""

from __future__ import annotations

import logging
import sys
import traceback
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from uuid import uuid4

from feedbax.contracts.execution_target import SessionTargetProfile
from feedbax.contracts.jobs import StudioSavedMachineQuoteRequest, StudioSavedTrainKey
from feedbax.jobs import JobService
from feedbax.orchestration.session import KeepOpen, SessionAuthorization, SessionDriver
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.targets import TargetRegistry
from feedbax.orchestration.venue_history import VenueHistory
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.web.services.remote_runs import ProjectRemoteRuns, StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.host import wait_until
from tests.support.journey import Journey
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider, evidence, open_approved, verify_authorization
from tests.support.store_transport import loopback_store

ISSUER_KEY = b"fixture issuing key for the journey's machines"


class CountedProvider(LocalVenueProvider):
    """The local venue provider, counting the machines it opens."""

    opened = 0

    def acquire(self, launch):
        self.opened += 1
        return super().acquire(launch)


class Machines:
    """The owner's machines for one journey: quote, approve and open rows on a loopback venue, and collect what they
    make into the journey's Store."""

    def __init__(self, journey: Journey, root: Path, stack: ExitStack, *, host_environment: dict[str, str] | None = None):
        self.journey = journey
        self.provider = CountedProvider(root / "provider", host_environment=host_environment)
        self.driver = SessionDriver(
            root / "controller", self.provider, verify_authorization=partial(verify_authorization, key=ISSUER_KEY),
        )
        self.transport = loopback_store(root / "transfer", root / "ssh").endpoint.connection
        self.profile = SessionTargetProfile(
            kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=self.provider.target,
            resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=720_000,
        )
        stack.callback(lambda: [self.provider.remove(resource) for resource in self.provider.inventory()])
        self.stack = stack
        self._start()
        self.unresolved: list[str] = []
        handler = _Unresolved(self.unresolved)
        logging.getLogger("uvicorn.error").addHandler(handler)
        stack.callback(logging.getLogger("uvicorn.error").removeHandler, handler)

    def _start(self) -> None:
        """Start the owner's Service over the controller's recorded state, as Studio starts."""
        self.owner = StudioRemoteRuns(
            (self.profile,),
            (StudioVenue(self.driver, ENVIRONMENT, self._venue_jobs, 600, lambda _: StudioVenueQuote(self.provider.rate)),),
            attest=lambda quote, request: _authorization(request, expires_at_ms=quote.expires_at_ms),
        )
        self.remote = ProjectRemoteRuns(self.owner)
        self.folders = ProjectFolderService(self.journey.projects, application_registries())
        self.local = JobService(self.journey.host, new_application_registry_bundle())
        self.plans = ProjectPlanService(self.folders, self.local, self.remote)
        self.stack.callback(self.owner.stop_collection)
        self.stack.callback(self.remote.stop_following)
        self.stack.callback(self.plans.close)

    def restart(self) -> None:
        """Stop the owner's Service, abandoning any collection it is making, and start it again."""
        self.owner.stop_collection()
        self.remote.stop_following()
        self.plans.close()
        self._start()

    def _venue_jobs(self, driver, session_id):
        directory = self.provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            self.transport, python=sys.executable, cwd=str(Path.cwd()), host_root=str(directory / "host"),
            projects_root=str(directory / "projects"), stores_root=str(directory / "stores"),
        ))

    def keys(self, *steps: str, row: str | None = None):
        reviewed = self.folders.read_plan(self.journey.folder.name, revision=None)
        return reviewed, tuple(
            run.key for run in reviewed.plan.runs if run.key.step in steps and (row is None or run.key.row == row)
        )

    def quote(self, *steps: str, row: str | None = None, until: int | None = None, continues: str | None = None):
        """The owner's quote for running ``steps`` on a machine, or with ``continues`` for the Resume of that attempt
        of the one Train row; it raises when the selection is refused."""
        reviewed, keys = self.keys(*steps, row=row)
        view = self.plans.read(self.journey.folder.name, revision=reviewed.revision)
        return self.remote.quote(view, StudioSavedMachineQuoteRequest(
            revision=reviewed.revision, target=self.profile.id, until=until, continues=continues,
            run_keys=[StudioSavedTrainKey.model_validate(key, from_attributes=True) for key in keys],
        ), self.local)

    def delegate(
        self, *steps: str, row: str | None = None, until: int | None = None, continues: str | None = None,
    ) -> list[str]:
        """Quote, approve and open a machine for ``steps``, as the owner does, then collect what it makes; the jobs it
        ran."""
        return self.collect(self.approve(*steps, row=row, until=until, continues=continues))

    def approve(self, *steps: str, row: str | None = None, until: int | None = None, continues: str | None = None):
        """Quote and approve a machine for ``steps``, as the owner does; the session."""
        quote = self.quote(*steps, row=row, until=until, continues=continues)
        assert self.remote.approve(self.folders, self.journey.folder.name, quote.id)
        self.remote.acknowledge_opening(quote.id)
        return quote.id

    def finalizing(self, session) -> None:
        """Observe until a job of ``session`` has entered its finalizing phase on the machine."""

        def entered() -> bool | None:
            self.owner.advance_openings()
            self.owner.observe(self.local)
            observed = VenueHistory(self.driver).observation(session)
            return True if observed is not None and any(
                (job["phase"] or {}).get("phase") == "finalizing" for job in observed[2]["jobs"]
            ) else None

        wait_until(entered)

    def open(self, *steps: str, row: str | None = None) -> list[str]:
        """Open a machine for ``steps`` without a quote, as an approval that the Plan no longer offers does: a row
        that has a current result here runs again on the machine. Then collect it."""
        return self.collect(self.start(*steps, row=row))

    def start(self, *steps: str, row: str | None = None):
        """Open a machine for ``steps`` without a quote, as `open` does, and deliver them; the session."""
        reviewed, keys = self.keys(*steps, row=row)
        request = TargetRegistry((self.profile,), (self.provider,)).session_request(
            self.profile.id, session_id=uuid4(), environment=ENVIRONMENT,
        )
        open_approved(
            self.driver, self._venue_jobs, self.folders, reviewed, keys, request=request,
            authorization=_authorization(request, expires_at_ms=time.time_ns() // 1_000_000 + 600_000),
        )
        return request.id

    def ended(self, session) -> list[str]:
        """Observe until every job of ``session`` has ended on its machine, collected or not: an attempt that failed
        before it published has nothing to collect. The jobs it ran."""

        def done() -> list[str] | None:
            self.owner.advance_openings()
            self.owner.observe(self.local)
            state = self.owner.state()
            machines = [] if state is None else [machine for machine in state.machines if machine.session.id == session]
            if not machines or not machines[0].jobs or any(job.ended_at_ms is None for job in machines[0].jobs):
                return None
            return [job.job_id for job in machines[0].jobs]

        jobs = wait_until(done)
        assert jobs is not None
        return jobs

    def collect(self, session) -> list[str]:
        """Observe until every job of ``session`` has ended on its machine and been collected here. Fails at the first
        collection pass that ends unresolved, which the owner's collector only logs, and retries without end."""

        def collected() -> list[str] | None:
            self.owner.advance_openings()
            self.owner.observe(self.local)
            assert not self.unresolved, ("collection unresolved", self.unresolved[0])
            state = self.owner.state()
            if state is None:
                return None
            machines = [machine for machine in state.machines if machine.session.id == session]
            if not machines or not machines[0].jobs:
                return None
            jobs = [job.job_id for job in machines[0].jobs]
            held = {job for history in self.owner._history.values() for job in history.custody(session)}
            return jobs if set(jobs) <= held and not self.owner._collecting else None

        try:
            jobs = wait_until(collected)
        except AssertionError as error:
            failure = str(error)
        else:
            assert jobs is not None
            return jobs
        # The failure's frames hold these machines: what they read is let go here, as a passing test lets it go.
        for name in ("folders", "plans", "local", "remote", "owner"):
            delattr(self, name)
        raise AssertionError(failure)


class _Unresolved(logging.Handler):
    """The text of each collection pass the owner's collector logs as unresolved."""

    def __init__(self, found: list[str]):
        super().__init__(logging.ERROR)
        self.found = found

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("Result collection is unresolved") and record.exc_info:
            self.found.append("".join(traceback.format_exception_only(record.exc_info[1])).strip())


def _authorization(request, *, expires_at_ms):
    fields = {
        "operator": "local-operator", "method": "test-issuer", "request_digest": request.digest,
        "expires_at_ms": expires_at_ms, "ceiling_microusd": request.maximum_microusd,
    }
    return SessionAuthorization(**fields, evidence=evidence(fields, ISSUER_KEY))
