from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import Callable
from contextlib import ExitStack, asynccontextmanager, suppress
from datetime import timedelta
from functools import partial
from pathlib import Path
from threading import Event, Thread

from fastapi import FastAPI
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from feedbax._secure_fs import directory_operation, end_directory_operation
from feedbax.contracts.studio_api import StudioErrorReport
from feedbax.examples import load_shipped_examples
from feedbax.host import HostClient, jax_cache
from feedbax.host.client import default_root
from feedbax.host.io import private_directory
from feedbax.jobs import DEFAULT_AUTOMATIC_RUN, AutomaticRun, JobService, SessionSubmission
from feedbax.orchestration.targets import TargetRegistry
from feedbax.planner.compile_session import answering
from feedbax.application.composition import compose_application
from feedbax.validity.admission import QUICK_RECEIPT_DURATION
from feedbax.project_environment import PackageAvailability, running_environment
from feedbax.project_folder import ProjectFolderLocation

from feedbax.web.api import (
    components,
    domains,
    execution,
    figures,
    folders,
    graphs,
    help,
    inspection,
    jobs,
    penzai,
    projects,
    statistics,
    trajectories,
)
from feedbax.home import COMPILE_CACHE_VARIABLE, studio_data_root
from feedbax.web.launcher import StudioLauncher
from feedbax.web.services.desktop_jobs import StudioJobLifecycle
from feedbax.web.services.job_activity import JobActivity
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.web.services.side_runs import SideRuns
from feedbax.web.services.remote_runs import ProjectRemoteRuns, RemoteRunsOwner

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
    desktop_release: Path | None = None,
    projects_dir: Path | None = None,
    targets: TargetRegistry | None = None,
    submit_session: SessionSubmission | None = None,
    remote_runs: RemoteRunsOwner | None = None,
    automatic_run: AutomaticRun = DEFAULT_AUTOMATIC_RUN,
    quick_duration: timedelta = QUICK_RECEIPT_DURATION,
    launcher: StudioLauncher | None = None,
    rules: str | None = None,
    host: HostClient | None = None,
    opened_folders: tuple[tuple[Path, int | None], ...] = (),
    opened_location: Callable[[str], ProjectFolderLocation | None] | None = None,
) -> FastAPI:
    """Serve Studio; ``launcher`` holds the project folders opened in place, wherever they lie, and opens more, and
    ``rules`` is the origin of the rules process the Interface asks for structure draws. Without ``host``, Studio uses
    the Host of the home the process names, and a Host it starts there ends with this process."""
    project_root = projects_dir if projects_dir is not None else studio_data_root() / "projects"

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        app.state.bootstrap_state = await compose_application()
        app.state.project_folders = ProjectFolderService(
            project_root, operations=app.state.bootstrap_state.bundle.operations,
            components=app.state.bootstrap_state.bundle.components,
            functions=app.state.bootstrap_state.bundle.expression_functions,
            python_tasks=app.state.bootstrap_state.bundle.python_tasks,
            training_methods=app.state.bootstrap_state.bundle.training_methods,
            synthesis_methods=app.state.bootstrap_state.bundle.synthesis_methods,
            figure_templates=app.state.bootstrap_state.bundle.figure_templates,
            load_examples=load_shipped_examples,
            packages=PackageAvailability.of(
                app.state.bootstrap_state.bundle.package_sources, app.state.bootstrap_state.failures,
                running_environment(),
            ),
            opened_location=opened_location,
            compile_cache=Path(cache) if (cache := os.environ.get(COMPILE_CACHE_VARIABLE)) else None,
        )
        opened = []
        for folder, inode in opened_folders:
            try:
                opened.append(app.state.project_folders.open_native_folder(folder, inode)[1].project_id)
            except (OSError, ValueError):
                service_log.warning("Could not open %s in place.", folder, exc_info=True)
        app.state.job_service = JobService(
            host if host is not None else HostClient(interpreter=Path(sys.executable), owner=os.getpid()), app.state.bootstrap_state.bundle,
            targets=targets, submit_session=submit_session,
            automatic_run=automatic_run, quick_duration=quick_duration,
        )
        app.state.job_activity = JobActivity(app.state.job_service)
        remote = ProjectRemoteRuns(remote_runs) if remote_runs is not None else None
        app.state.remote_runs = remote
        app.state.project_plan = ProjectPlanService(
            app.state.project_folders, app.state.job_service,
            remote.project_attempts if remote is not None else None,
            remote.opening_rows if remote is not None else None,
        )
        app.state.side_runs = SideRuns(app.state.project_folders, app.state.job_service)
        if desktop_release is not None:
            app.state.desktop_jobs = StudioJobLifecycle(app.state.job_service, desktop_release, remote_runs)
        maintenance = () if remote is None else (
            asyncio.create_task(_maintain_remote_runs(
                partial(remote.advance_openings, app.state.project_folders), "Could not advance approved machines.",
                remote.refresh_seconds,
            )),
            asyncio.create_task(_maintain_remote_runs(
                partial(remote.observe, app.state.project_folders, app.state.job_service),
                "Could not refresh the machine activity.", remote.refresh_seconds,
            )),
        )
        # Shutdown does not wait for this daemon thread: closing the Host client ends a call in flight, and closing the
        # compile sessions answers the compile it waits for.
        stopped = Event()
        Thread(
            target=app.state.project_plan.read_ahead, args=(opened, stopped), name="plan-read-ahead", daemon=True,
        ).start()
        try:
            yield
        finally:
            stopped.set()
            for task in maintenance:
                task.cancel()
            for task in maintenance:
                with suppress(asyncio.CancelledError):
                    await task
            if remote is not None:
                await asyncio.to_thread(remote.stop_collection)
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
    )
    app.add_middleware(_Answering)
    app.state.project_folders = ProjectFolderService(project_root, load_examples=load_shipped_examples)
    app.state.launcher = launcher
    app.state.rules = rules

    app.include_router(graphs.router, prefix="/api/graphs", tags=["graphs"])
    app.include_router(components.router, prefix="/api/components", tags=["components"])
    app.include_router(domains.router, prefix="/api/domains", tags=["domains"])
    app.include_router(penzai.router, prefix="/api/penzai", tags=["penzai"])
    @app.get("/api/health")
    async def health():
        return {"status": "ready"}

    @app.post("/api/studio/errors", status_code=204)
    async def studio_error(report: StudioErrorReport) -> None:
        service_log.error("Studio error %s %s", report.ref, report.model_dump_json(exclude_defaults=True))

    app.include_router(jobs.router)
    if launcher is not None:
        app.include_router(folders.router)
    app.include_router(projects.router)
    app.include_router(execution.router, prefix="/api/execution", tags=["execution"])
    app.include_router(inspection.router, prefix="/api/inspection", tags=["inspection"])
    app.include_router(
        trajectories.router,
        prefix="/api/trajectories",
        tags=["trajectories"],
    )
    app.include_router(
        statistics.router,
        prefix="/api/trajectories",
        tags=["statistics"],
    )

    app.include_router(figures.router, prefix="/api/figures", tags=["figures"])
    app.include_router(help.router)

    return app


def create_studio_app(
    *,
    desktop_release: Path | None = None,
    remote_runs: RemoteRunsOwner | None = None,
    launcher: StudioLauncher | None = None,
    rules: str | None = None,
    host: HostClient | None = None,
    opened_folders: tuple[tuple[Path, int | None], ...] = (),
    opened_location: Callable[[str], ProjectFolderLocation | None] | None = None,
) -> FastAPI:
    """Start a Studio Service on the same JAX cache as the workers it submits to."""
    jax_cache.install(jax_cache.directory_for_host(private_directory(default_root())))
    return create_app(
        desktop_release=desktop_release, remote_runs=remote_runs, launcher=launcher,
        rules=rules, host=host, opened_folders=opened_folders, opened_location=opened_location,
    )
