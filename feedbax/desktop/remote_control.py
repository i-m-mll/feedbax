"""The app's one owner of remote runs, served to environment backends over the app's control socket."""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Literal
from uuid import UUID

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter

from feedbax.contracts.base import StrictModel
from feedbax.contracts.jobs import (
    RemoteQuoteRequest, RemoteRunsState, StopMode, StudioActivityJob, StudioJobEventHistory, StudioJobStopItem,
    StudioMachineQuote, StudioSpendingChange, StudioVenueStream,
)
from feedbax.desktop.control import CONTROL_ROUTE, _LocalConnection
from feedbax.host import HostError
from feedbax.jobs import JobConflict, JobNotFound, JobService
from feedbax.orchestration.session import ProviderUnreachable, SessionError
from feedbax.orchestration.session_jobs import Delegation
from feedbax.project_folder import ProjectFolder
from feedbax.web.services.remote_runs import RemoteRunsOwner

ROUTE = CONTROL_ROUTE + "/remote-runs"
_Fault = Literal["conflict", "not_found", "session", "unreachable", "host"]


class _Quote(StrictModel):
    quote: UUID
    project: str


class _Stage(StrictModel):
    quote: UUID
    delegation: Delegation


class _Opening(StrictModel):
    quote: UUID


class _Stop(StrictModel):
    job_ids: list[str]
    mode: StopMode


class _Resume(StrictModel):
    job_id: str
    token: str


class _Job(StrictModel):
    job_id: str


class _Close(StrictModel):
    session_id: UUID


class _Spending(StrictModel):
    change: StudioSpendingChange


class _History(StrictModel):
    stream: StudioVenueStream
    after: int
    through: int
    projects: list[str]


def _fault(error: Exception) -> tuple[_Fault, str] | None:
    match error:
        case JobNotFound():
            return "not_found", str(error)
        case JobConflict():
            return "conflict", str(error)
        case ProviderUnreachable():
            return "unreachable", str(error)
        case SessionError():
            return "session", str(error)
        case HostError():
            return "host", f"{error.code}\n{error}"
    return None


def register_remote_runs_control(app: FastAPI, owner: RemoteRunsOwner, local: Callable[[], JobService]) -> None:
    """Serve ``owner``'s commands on the control socket; ``local`` is the app backend's own Jobs."""

    def answer(command: Callable[[], Any]) -> Any:
        try:
            return command()
        except (JobNotFound, JobConflict, SessionError, HostError) as error:
            fault = _fault(error)
            assert fault is not None
            return JSONResponse({"fault": fault[0], "detail": fault[1]}, status_code=409)

    @app.get(ROUTE + "/state", include_in_schema=False)
    def state(after: int | None = None):
        document = owner.state(after)
        return Response(status_code=204) if document is None else document

    @app.post(ROUTE + "/quote", include_in_schema=False)
    def quote(body: RemoteQuoteRequest):
        return answer(lambda: owner.quote_machine(body))

    @app.post(ROUTE + "/staged", include_in_schema=False)
    def staged(body: _Quote):
        return answer(lambda: owner.staged(body.quote, body.project))

    @app.post(ROUTE + "/attest", include_in_schema=False)
    def attest(body: _Quote):
        return answer(lambda: owner.attest(body.quote, body.project))

    @app.post(ROUTE + "/stage", include_in_schema=False)
    def stage(body: _Stage):
        return answer(lambda: owner.stage(body.quote, body.delegation))

    @app.post(ROUTE + "/acknowledge-opening", include_in_schema=False)
    def acknowledge_opening(body: _Opening):
        return answer(lambda: owner.acknowledge_opening(body.quote))

    @app.post(ROUTE + "/stop", include_in_schema=False)
    def stop(body: _Stop):
        return answer(lambda: owner.stop(body.job_ids, body.mode))

    @app.post(ROUTE + "/resume", include_in_schema=False)
    def resume(body: _Resume):
        return answer(lambda: owner.resume(local(), body.job_id, body.token))

    @app.post(ROUTE + "/acknowledge", include_in_schema=False)
    def acknowledge(body: _Job):
        return answer(lambda: owner.acknowledge(local(), body.job_id))

    @app.post(ROUTE + "/close", include_in_schema=False)
    def close(body: _Close):
        return answer(lambda: owner.close(body.session_id))

    @app.post(ROUTE + "/spending", include_in_schema=False)
    def change_spending(body: _Spending):
        return answer(lambda: owner.change_spending(body.change))

    @app.post(ROUTE + "/history", include_in_schema=False)
    def history(body: _History):
        return answer(lambda: owner.venue_history(
            body.stream, after=body.after, through=body.through, projects=body.projects,
        ))


_RAISE: dict[_Fault, Callable[[str], Exception]] = {
    "not_found": JobNotFound,
    "conflict": JobConflict,
    "unreachable": ProviderUnreachable,
    "session": SessionError,
    "host": lambda detail: HostError(*detail.split("\n", 1)),
}
_STOPPED = TypeAdapter(list[StudioJobStopItem])


class RemoteRunsClient:
    """The app's owner of remote runs, as an environment backend reaches it."""

    def __init__(self, control: Path, *, refresh_seconds: float = 0.75) -> None:
        self.control = control
        self.refresh_seconds = refresh_seconds
        self._lock = Lock()
        self._state: RemoteRunsState | None = None
        self._fetched = float("-inf")

    def _call(self, action: str, body: StrictModel | None = None, *, timeout: float = 30) -> Any:
        connection = _LocalConnection(self.control, timeout=timeout)
        try:
            connection.request(
                "POST" if body is not None else "GET", f"{ROUTE}/{action}",
                body=body.model_dump_json() if body is not None else None,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            data = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise SessionError("Studio's machines are unavailable to this project.") from error
        finally:
            connection.close()
        if response.status == 204:
            return None
        reply = json.loads(data)
        if response.status == 409 and isinstance(reply, dict) and reply.get("fault") in _RAISE:
            raise _RAISE[reply["fault"]](reply["detail"])
        if response.status >= 400:
            raise SessionError(f"Studio's machines refused this request (HTTP {response.status}).")
        return reply

    def state(self, after: int | None = None) -> RemoteRunsState | None:
        with self._lock:
            current, fetched = self._state, self._fetched
        if current is None or monotonic() - fetched >= self.refresh_seconds / 2:
            known = current.version if current is not None else None
            raw = self._call(f"state?after={known}" if known is not None else "state")
            if raw is not None:
                current = RemoteRunsState.model_validate(raw)
            assert current is not None
            with self._lock:
                self._state, self._fetched = current, monotonic()
        return None if current.version == after else current

    def quote_machine(self, body: RemoteQuoteRequest) -> StudioMachineQuote:
        return StudioMachineQuote.model_validate(self._call("quote", body, timeout=120))

    def staged(self, quote_id: UUID, project: str) -> bool:
        return self._call("staged", _Quote(quote=quote_id, project=project)) is True

    def attest(self, quote_id: UUID, project: str) -> bool:
        # The owner waits for the person's approval.
        return self._call("attest", _Quote(quote=quote_id, project=project), timeout=600) is True

    def stage(self, quote_id: UUID, delegation: Delegation) -> None:
        self._call("stage", _Stage(quote=quote_id, delegation=delegation), timeout=120)

    def acknowledge_opening(self, quote_id: UUID) -> None:
        self._call("acknowledge-opening", _Opening(quote=quote_id))

    def stop(self, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
        return _STOPPED.validate_python(self._call("stop", _Stop(job_ids=list(job_ids), mode=mode)))

    def resume(self, local: JobService, job_id: str, token: str) -> StudioActivityJob | None:
        raw = self._call("resume", _Resume(job_id=job_id, token=token), timeout=120)
        return StudioActivityJob.model_validate(raw) if raw is not None else None

    def acknowledge(self, local: JobService, job_id: str) -> StudioActivityJob | None:
        raw = self._call("acknowledge", _Job(job_id=job_id))
        return StudioActivityJob.model_validate(raw) if raw is not None else None

    def close(self, session_id: UUID) -> None:
        self._call("close", _Close(session_id=session_id), timeout=120)

    def change_spending(self, change: StudioSpendingChange) -> None:
        # The owner waits for the person's Touch ID.
        self._call("spending", _Spending(change=change), timeout=600)

    def venue_history(
        self, stream: StudioVenueStream, *, after: int, through: int, projects: Sequence[str],
    ) -> StudioJobEventHistory:
        return StudioJobEventHistory.model_validate(self._call("history", _History(
            stream=stream, after=after, through=through, projects=list(projects),
        )))

    def advance_openings(self, folders: ProjectFolder) -> None:
        """The owner advances its openings in the app's backend."""

    def observe(self, folders: ProjectFolder, local_jobs: JobService) -> None:
        """The owner observes its machines in the app's backend."""

    def stop_collection(self) -> None:
        """The owner collects in the app's backend."""
