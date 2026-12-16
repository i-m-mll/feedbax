from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import Callable, Iterable
from contextlib import ExitStack, asynccontextmanager, suppress
from datetime import timedelta
from functools import partial
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from feedbax._secure_fs import directory_operation, end_directory_operation
from feedbax.contracts.studio_api import StudioErrorReport
from feedbax.examples import load_shipped_examples
from feedbax.host import HostClient, jax_cache
from feedbax.host.client import default_root
from feedbax.host.io import private_directory
from feedbax.jobs import DEFAULT_AUTOMATIC_RUN, AutomaticRun, JobService
from feedbax.kept_store_reads import KeptStoreReads
from feedbax.orchestration.targets import TargetRegistry
from feedbax.planner.compile_session import answering
from feedbax.application.composition import compose_application
from feedbax.validity.admission import LONG_RUN_THRESHOLD, QUICK_RECEIPT_DURATION
from feedbax.project_environment import PackageAvailability, running_environment
from feedbax.project_location import ProjectFolderLocation

from feedbax.web.api import (
    components,
    execution,
    help,
    jobs,
    projects,
)
from feedbax.home import CACHE_VARIABLE, studio_data_root
from feedbax.process_state import ProjectUses
from feedbax.web import start_phases
from feedbax.web.boundary import RefusalBoundary, request_failed_contract
from feedbax.web.families import family_refused
from feedbax.web.services.backend_journal import backend_journal
from feedbax.web.services.job_activity import JobActivity
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.web.services.result_keeping import ResultKeeping
from feedbax.web.services.store_collection import StoreCollection
from feedbax.web.services.side_runs import SideRuns
from feedbax.web.services.remote_runs import ProjectRemoteRuns, RemoteRunsOwner, StudioRemoteRuns

service_log = logging.getLogger("uvicorn.error")


async def _maintain_remote_runs(advance: Callable[[], None], failure: str, interval: float) -> None:
    while True:
        try:
            await asyncio.to_thread(advance)
        except Exception:
            service_log.exception(failure)
        await asyncio.sleep(interval)


class _Answering:
    """Make each HTTP request, until its response starts, one directory operation and a request being answered
    (`answering`): a streamed body holds no directory between its reads and does not hold the background compile."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        with ExitStack() as answered:
            answered.enter_context(answering())

            async def started(message: Message) -> None:
                if message["type"] == "http.response.start":
                    end_directory_operation()
                    answered.close()
                await send(message)

            with directory_operation():
                await self.app(scope, receive, started)


def create_app(
    *,
    projects_dir: Path | None = None,
    targets: TargetRegistry | None = None,
    remote_runs: RemoteRunsOwner | None = None,
    automatic_run: AutomaticRun = DEFAULT_AUTOMATIC_RUN,
    quick_duration: timedelta = QUICK_RECEIPT_DURATION,
    rules: str | None = None,
    host: HostClient | None = None,
    recorded_folders: Callable[[], Iterable[ProjectFolderLocation]] = tuple,
) -> FastAPI:
    """Serve Studio; ``rules`` is the origin of the rules process the Interface asks for structure draws.
    ``recorded_folders`` reads the folders the backend's record lists, each opened when a request names its project.
    Without ``host``, Studio uses the Host of the home the process names, and a Host it starts there ends with this
    process."""
    project_root = projects_dir if projects_dir is not None else studio_data_root() / "projects"

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        start_phases.mark("imports")
        app.state.bootstrap_state = await compose_application()
        start_phases.mark("registry")
        app.state.journal = backend_journal()
        cache = Path(named) if (named := os.environ.get(CACHE_VARIABLE)) else None
        app.state.project_folders = folders = ProjectFolderService(
            project_root, app.state.bootstrap_state.bundle,
            load_examples=load_shipped_examples,
            packages=PackageAvailability.of(
                app.state.bootstrap_state.bundle.package_sources, app.state.bootstrap_state.failures,
                running_environment(),
            ),
            recorded_folders=recorded_folders,
            compile_cache=cache / "compiled" if cache is not None else None,
            journal=app.state.journal,
        )
        app.state.job_service = JobService(
            host if host is not None else HostClient(interpreter=Path(sys.executable), owner=os.getpid()), app.state.bootstrap_state.bundle,
            targets=targets,
            automatic_run=automatic_run, quick_duration=quick_duration,
            kept_reads=KeptStoreReads(cache / "store-reads", folders.compiles.code_key, folders.compiles.writer)
            if cache is not None and folders.compiles is not None else None,
            open_project=folders.opened_with_store,
        )
        app.state.job_activity = JobActivity(app.state.job_service, app.state.journal)
        remote = ProjectRemoteRuns(remote_runs) if remote_runs is not None else None
        app.state.remote_runs = remote
        app.state.project_plan = ProjectPlanService(
            app.state.project_folders, app.state.job_service, remote, app.state.job_activity,
        )
        app.state.side_runs = SideRuns(
            app.state.project_folders, app.state.job_service, app.state.long_run_threshold,
        )
        app.state.result_keeping = ResultKeeping(
            app.state.project_folders, app.state.project_plan, app.state.job_service, app.state.long_run_threshold,
        )
        app.state.store_collection = StoreCollection(app.state.project_folders, app.state.job_service)
        # The process that owns the remote runs advances them; a backend that reaches them through the Service asks.
        owner = remote_runs if isinstance(remote_runs, StudioRemoteRuns) else None
        maintenance = () if owner is None else (
            asyncio.create_task(_maintain_remote_runs(
                owner.advance_openings, "Could not advance approved machines.", owner.refresh_seconds,
            )),
            asyncio.create_task(_maintain_remote_runs(
                partial(owner.observe, app.state.job_service),
                "Could not refresh the machine activity.", owner.refresh_seconds,
            )),
        )
        start_phases.mark("lifespan")
        try:
            yield
        finally:
            for task in maintenance:
                task.cancel()
            for task in maintenance:
                with suppress(asyncio.CancelledError):
                    await task
            if remote is not None:
                remote.stop_following()
            if owner is not None:
                await asyncio.to_thread(owner.stop_collection)
            # A check may be waiting on the Host: closing the client ends the wait, and the check ends without a word.
            app.state.project_plan.stop()
            app.state.job_service.host.close()
            await asyncio.to_thread(app.state.project_plan.close)
            await asyncio.to_thread(app.state.project_folders.close)
            await asyncio.to_thread(app.state.job_activity.close)

    app = FastAPI(
        title="Feedbax Web API",
        version="0.1.0",
        description="API for Feedbax model construction and training",
        lifespan=_lifespan,
        exception_handlers={RequestValidationError: request_failed_contract},
    )
    app.add_middleware(_Answering)
    app.add_middleware(RefusalBoundary, refuse=family_refused)
    app.state.rules = rules
    app.state.project_uses = ProjectUses()
    # Read at each submission. An app that serves a home's settings file reads it there (`register_preferences`).
    app.state.long_run_threshold = lambda: LONG_RUN_THRESHOLD

    app.include_router(components.router, prefix="/api/components", tags=["components"])
    @app.get("/api/health")
    async def health():
        return {"status": "ready"}

    @app.post("/api/studio/errors", status_code=204)
    async def studio_error(report: StudioErrorReport) -> None:
        service_log.error("Studio error %s %s", report.ref, report.model_dump_json(exclude_defaults=True))

    app.include_router(jobs.router)
    app.include_router(projects.router)
    app.include_router(execution.router, prefix="/api/execution", tags=["execution"])
    app.include_router(help.router)

    return app


def create_studio_app(
    *,
    remote_runs: RemoteRunsOwner | None = None,
    rules: str | None = None,
    host: HostClient | None = None,
    recorded_folders: Callable[[], Iterable[ProjectFolderLocation]] = tuple,
) -> FastAPI:
    """Start a Studio Service on the same JAX cache as the workers it submits to."""
    jax_cache.install(jax_cache.directory_for_host(private_directory(default_root())))
    return create_app(
        remote_runs=remote_runs, rules=rules, host=host, recorded_folders=recorded_folders,
    )
