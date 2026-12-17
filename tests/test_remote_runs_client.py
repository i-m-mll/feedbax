"""A project backend's requests reach the app's owner of machines with their text intact."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import pytest
from fastapi import FastAPI

from feedbax.contracts.refusal import Refused
from feedbax.contracts.jobs import RemoteQuoteRequest, StudioMachineQuoteRow, StudioSavedTrainKey
from feedbax.desktop.remote_client import RemoteRunsClient
from feedbax.desktop.remote_control import register_remote_runs_control
from feedbax.host import HostClient
from feedbax.job_requests import JobConflict
from feedbax.jobs import JobService
from feedbax.orchestration.session import SessionError
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.web.services.remote_runs import ProjectRemoteRuns
from feedbax.web.boundary import RefusalBoundary
from feedbax.web.families import family_refused
from tests.support.application_registry import application_registries
from tests.support.hang import HANG_SECONDS
from tests.support.uvicorn_thread import serving

LABEL = "Hold adversary · A, random window · 20261207"


class _EchoOwner:
    """Refuses every quote with the label it received."""

    def quote_machine(self, body: RemoteQuoteRequest):
        raise JobConflict(body.rows[0].label)


def test_a_quote_carries_a_non_ascii_label_to_the_owner():
    app = FastAPI()
    app.add_middleware(RefusalBoundary, refuse=family_refused)
    register_remote_runs_control(app, _EchoOwner())
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short, serving(app, uds=str(address := Path(short) / "s.sock")):
        request = RemoteQuoteRequest(
            project="project", target="machine", environment=None,
            rows=[StudioMachineQuoteRow(key=StudioSavedTrainKey(variant="default", step="train", row="default"), label=LABEL, axes={})],
        )
        with pytest.raises(Refused) as refused:
            RemoteRunsClient(address).quote_machine(request)
    (conflict,) = refused.value.refusals
    assert (conflict.code, conflict.detail) == ("job_conflict", LABEL)


def test_a_project_plan_starts_while_the_owner_of_machines_does_not_answer(tmp_path):
    """Caught: a backend's start waits on the owner of machines, and fails when it answers slower than a call's limit."""
    answering = Event()

    class Silent:
        refresh_seconds = 1.0

        def state(self, after=None):
            answering.wait()
            raise SessionError("Studio's machines are unavailable to this project.")

    bundle = application_registries()
    started: list[ProjectPlanService] = []
    starting = Thread(target=lambda: started.append(ProjectPlanService(
        ProjectFolderService(tmp_path, bundle), JobService(HostClient(interpreter=None), bundle),
        ProjectRemoteRuns(Silent()),
    )), daemon=True)
    starting.start()
    starting.join(HANG_SECONDS)
    answering.set()
    (service,) = started
    service.close()
