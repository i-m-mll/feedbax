"""The app's one owner of remote runs, which the home backend keeps and serves on its control socket to the project
backends and the Service."""

from __future__ import annotations

import http.client
import json
import socket
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import Any, Literal
from uuid import UUID

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import TypeAdapter

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.train_guard import Guard
from feedbax.contracts.jobs import (
    RemoteQuoteRequest, RemoteRunsState, StopMode, StudioActivityJob, StudioJobEventHistory, StudioJobStopItem,
    StudioMachineQuote, StudioSpendingChange, StudioVenueStream,
    RunPodAccount, RunPodAccountCandidate, RunPodAccountConnect, RunPodAccountOutcome, RunPodAccountProblem,
    RunPodConnectMethod, RunPodEmailCode, RunPodEmailCodeSent, RunPodKeyMethod, RunPodMachine, RunPodMachineAdded,
    RunPodMachineOffers, RunPodNoAccount,
)
from feedbax.desktop.control import (
    REMOTE_RUNS_ROUTE as ROUTE, STREAM_REPEAT_SECONDS, STREAM_SILENCE_SECONDS, _LocalConnection,
)
from feedbax.contracts.refusal import AnyRefusal, Refused
from feedbax.host.logs import LogPart
from feedbax.host.protocol import JsonObject
from feedbax.jobs import JobConflict, JobService, ResumedRun
from feedbax.orchestration.session import SessionError
from feedbax.orchestration.session_jobs import Delegation

from feedbax.web.families import family_refused
from feedbax.web.services.remote_runs import RemoteRunsOwner

_Fault = Literal["refused"]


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
    run: ResumedRun
    job_id: str
    token: str
    until: int | None = None
    guards: tuple[Guard, ...] = ()


class _Job(StrictModel):
    job_id: str


class _Close(StrictModel):
    session_id: UUID


class _DismissOpening(StrictModel):
    project: str
    store: Path
    key: RunKey


class _Spending(StrictModel):
    change: StudioSpendingChange


class _Log(StrictModel):
    job_id: str
    start: int | None
    limit: int
    wait: float


class _History(StrictModel):
    stream: StudioVenueStream
    after: int
    through: int
    projects: list[str]


_REFUSALS = TypeAdapter(list[AnyRefusal])


def _fault(error: Exception) -> dict:
    """The control socket's reply to a command that was refused: the refusals it stated."""
    refused = error if isinstance(error, Refused) else family_refused(error)
    assert refused is not None
    return {"fault": "refused", "refusals": _REFUSALS.dump_python(list(refused.refusals), mode="json")}


def register_remote_runs_control(app: FastAPI, owner: RemoteRunsOwner, local: Callable[[], JobService]) -> None:
    """Serve ``owner``'s commands on the control socket; ``local`` is the home backend's own Jobs."""

    def answer(command: Callable[[], Any]) -> Any:
        try:
            return command()
        except (Refused, JobConflict, SessionError) as error:
            return JSONResponse(_fault(error), status_code=409)

    @app.get(ROUTE + "/state", include_in_schema=False)
    def state(after: int | None = None, wait: float = 0):
        document = owner.state(after, min(wait, STREAM_REPEAT_SECONDS))
        return Response(status_code=204) if document is None else document

    @app.get(ROUTE + "/states", include_in_schema=False)
    async def states():
        """The document and then each new one, a JSON line each; while none follows for `STREAM_REPEAT_SECONDS`, a
        ``{"seconds": n}`` line, so that a follower limits the owner's silence."""

        async def lines() -> AsyncIterator[bytes]:
            after, since = None, monotonic()
            while True:
                document = await run_in_threadpool(owner.state, after, STREAM_REPEAT_SECONDS)
                if document is None:
                    yield (json.dumps({"seconds": round(monotonic() - since)}) + "\n").encode()
                    continue
                after, since = document.version, monotonic()
                yield document.model_dump_json().encode() + b"\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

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
        return answer(lambda: owner.resume(
            local(), body.run, body.job_id, body.token, until=body.until, guards=body.guards,
        ))

    @app.post(ROUTE + "/acknowledge", include_in_schema=False)
    def acknowledge(body: _Job):
        return answer(lambda: owner.acknowledge(local(), body.job_id))

    @app.post(ROUTE + "/dismiss-opening", include_in_schema=False)
    def dismiss_opening(body: _DismissOpening):
        return answer(lambda: list(owner.dismiss_opening(body.project, body.store, body.key)))

    @app.post(ROUTE + "/close", include_in_schema=False)
    def close(body: _Close):
        return answer(lambda: owner.close(body.session_id))

    @app.post(ROUTE + "/spending", include_in_schema=False)
    def change_spending(body: _Spending):
        return answer(lambda: owner.change_spending(body.change))

    @app.get(ROUTE + "/live-sessions", include_in_schema=False)
    def live_sessions():
        return {"sessions": [str(session) for session in owner.live_sessions()]}

    @app.get(ROUTE + "/runpod-account", include_in_schema=False)
    def runpod_account():
        state = owner.state()
        assert state is not None
        return state.runpod

    @app.post(ROUTE + "/runpod-account/email-code", include_in_schema=False)
    def send_runpod_email_code(body: RunPodEmailCode):
        return answer(lambda: owner.send_runpod_email_code(body))

    @app.post(ROUTE + "/runpod-account/check", include_in_schema=False)
    def check_runpod_account(body: RunPodConnectMethod):
        return answer(lambda: owner.check_runpod_account(body))

    @app.post(ROUTE + "/runpod-account/connect", include_in_schema=False)
    def connect_runpod_account(body: RunPodAccountConnect):
        return answer(lambda: owner.connect_runpod_account(body.candidate))

    @app.post(ROUTE + "/runpod-account/disconnect", include_in_schema=False)
    def disconnect_runpod_account():
        return answer(owner.disconnect_runpod_account)

    @app.get(ROUTE + "/runpod-machines/offers", include_in_schema=False)
    def runpod_machine_offers():
        return answer(owner.runpod_machine_offers)

    @app.post(ROUTE + "/runpod-machines", include_in_schema=False)
    def add_runpod_machine(body: RunPodMachine):
        return answer(lambda: owner.add_runpod_machine(body))

    @app.post(ROUTE + "/frame", include_in_schema=False)
    def frame(body: _Job):
        return answer(lambda: {"frame": owner.venue_frame(body.job_id)})

    @app.post(ROUTE + "/log", include_in_schema=False)
    def log(body: _Log):
        return answer(lambda: {"log": owner.venue_log(body.job_id, start=body.start, limit=body.limit, wait=body.wait)})

    @app.post(ROUTE + "/history", include_in_schema=False)
    def history(body: _History):
        return answer(lambda: owner.venue_history(
            body.stream, after=body.after, through=body.through, projects=body.projects,
        ))


_FOLLOW_PAUSE = 0.5
_FOLLOW_PAUSE_LIMIT = 30.0
"""The pauses before a lost stream of the owner's documents is opened again: the first, and the longest."""

_RAISE: dict[_Fault, Callable[[dict], Exception]] = {
    "refused": lambda reply: Refused(*_REFUSALS.validate_python(reply["refusals"])),
}
_STOPPED = TypeAdapter(list[StudioJobStopItem])
_ACCOUNT = TypeAdapter(RunPodAccount | None)
_CHECKED = TypeAdapter(RunPodAccountCandidate | RunPodAccountProblem)
_SENT = TypeAdapter(RunPodEmailCodeSent | RunPodAccountProblem)
_OFFERS = TypeAdapter(RunPodMachineOffers | RunPodNoAccount)


class RemoteRunsClient:
    """The app's owner of remote runs, as a project backend reaches it."""

    def __init__(self, control: Path, controllers: tuple[Path, ...] = ()) -> None:
        self.control = control
        self.controllers = controllers

    def _call(self, action: str, body: StrictModel | str | None = None, *, timeout: float = 30) -> Any:
        """``body`` is sent as JSON in UTF-8; a string is sent as it is, for a body that carries a secret."""
        text = body if isinstance(body, str) or body is None else body.model_dump_json()
        connection = _LocalConnection(self.control, timeout=timeout)
        try:
            connection.request(
                "POST" if body is not None else "GET", f"{ROUTE}/{action}",
                body=None if text is None else text.encode(),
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
            raise _RAISE[reply["fault"]](reply)
        if response.status in (400, 422):
            print(f"Studio's machines could not read {action}: {reply}", file=sys.stderr, flush=True)
            raise SessionError("Studio's machines could not read this project's request.")
        if response.status >= 400:
            print(f"Studio's machines refused {action} (HTTP {response.status}): {reply}", file=sys.stderr, flush=True)
            raise SessionError("Studio's machines refused this project's request.")
        return reply

    def state(self, after: int | None = None, wait: float = 0) -> RemoteRunsState | None:
        query = "&".join(
            part for part in (f"after={after}" if after is not None else "", f"wait={wait}" if wait else "") if part
        )
        raw = self._call(f"state?{query}" if query else "state", timeout=wait + 30)
        return RemoteRunsState.model_validate(raw) if raw is not None else None

    def follow(self, receive: Callable[[RemoteRunsState | None], None]) -> Callable[[], None]:
        """Follow the owner's documents on one stream through the Service; a stream that ends or falls silent for
        `STREAM_SILENCE_SECONDS` is opened again after a growing pause."""
        stopped = Event()
        held: list[socket.socket] = []

        def connected(sock: socket.socket) -> None:
            held.append(sock)
            if stopped.is_set():
                sock.shutdown(socket.SHUT_RDWR)

        def read() -> None:
            pause = _FOLLOW_PAUSE
            while not stopped.is_set():
                connection = _LocalConnection(self.control, timeout=STREAM_SILENCE_SECONDS, connected=connected)
                try:
                    connection.request("GET", f"{ROUTE}/states")
                    with connection.getresponse() as response:
                        if response.status != 200:
                            raise http.client.HTTPException(f"HTTP {response.status}")
                        for line in response:
                            if stopped.is_set():
                                return
                            if line.startswith(b'{"seconds"'):
                                continue
                            receive(RemoteRunsState.model_validate_json(line))
                            pause = _FOLLOW_PAUSE
                except (OSError, http.client.HTTPException, ValueError) as error:
                    if not stopped.is_set():
                        print(f"Studio's machines stopped answering this project: {error}", file=sys.stderr, flush=True)
                finally:
                    connection.close()
                    held.clear()
                if stopped.is_set():
                    return
                receive(None)
                stopped.wait(pause)
                pause = min(pause * 2, _FOLLOW_PAUSE_LIMIT)

        def stop() -> None:
            stopped.set()
            for sock in tuple(held):
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

        Thread(target=read, name="remote-runs-follow", daemon=True).start()
        return stop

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

    def resume(
        self, local: JobService, run: ResumedRun, job_id: str, token: str, *, until: int | None,
        guards: tuple[Guard, ...],
    ) -> StudioActivityJob | None:
        raw = self._call(
            "resume", _Resume(run=run, job_id=job_id, token=token, until=until, guards=guards), timeout=120,
        )
        return StudioActivityJob.model_validate(raw) if raw is not None else None

    def acknowledge(self, local: JobService, job_id: str) -> StudioActivityJob | None:
        raw = self._call("acknowledge", _Job(job_id=job_id))
        return StudioActivityJob.model_validate(raw) if raw is not None else None

    def dismiss_opening(self, project: str, store: Path, key: RunKey) -> tuple[RequestId, ...]:
        return tuple(self._call("dismiss-opening", _DismissOpening(project=project, store=store, key=key)))

    def close(self, session_id: UUID) -> None:
        self._call("close", _Close(session_id=session_id), timeout=120)

    def change_spending(self, change: StudioSpendingChange) -> None:
        # The owner waits for the person's Touch ID.
        self._call("spending", _Spending(change=change), timeout=600)

    def runpod_account(self) -> RunPodAccount | None:
        return _ACCOUNT.validate_python(self._call("runpod-account"))

    def send_runpod_email_code(self, body: RunPodEmailCode) -> RunPodEmailCodeSent | RunPodAccountProblem:
        return _SENT.validate_python(self._call("runpod-account/email-code", body, timeout=60))

    def check_runpod_account(self, method: RunPodConnectMethod) -> RunPodAccountCandidate | RunPodAccountProblem:
        body = json.dumps(
            {"method": method.method, "key": method.key.get_secret_value()} if isinstance(method, RunPodKeyMethod)
            else {"method": method.method, "attempt": str(method.attempt), "code": method.code.get_secret_value()},
        )
        return _CHECKED.validate_python(self._call("runpod-account/check", body, timeout=60))

    def connect_runpod_account(self, candidate: UUID) -> RunPodAccountOutcome:
        return RunPodAccountOutcome.model_validate(self._call(
            "runpod-account/connect", RunPodAccountConnect(candidate=candidate), timeout=60,
        ))

    def disconnect_runpod_account(self) -> RunPodAccountOutcome:
        return RunPodAccountOutcome.model_validate(self._call("runpod-account/disconnect", "{}", timeout=60))

    def runpod_machine_offers(self) -> RunPodMachineOffers | RunPodNoAccount:
        return _OFFERS.validate_python(self._call("runpod-machines/offers", timeout=60))

    def add_runpod_machine(self, machine: RunPodMachine) -> RunPodMachineAdded:
        return RunPodMachineAdded.model_validate(self._call("runpod-machines", machine))

    def venue_history(
        self, stream: StudioVenueStream, *, after: int, through: int, projects: Sequence[str],
    ) -> StudioJobEventHistory:
        return StudioJobEventHistory.model_validate(self._call("history", _History(
            stream=stream, after=after, through=through, projects=list(projects),
        )))

    def venue_frame(self, job_id: str) -> JsonObject | None:
        return self._call("frame", _Job(job_id=job_id))["frame"]

    def venue_log(self, job_id: str, *, start: int | None, limit: int, wait: float) -> LogPart | None:
        return self._call("log", _Log(job_id=job_id, start=start, limit=limit, wait=wait), timeout=wait + 30)["log"]

    def live_sessions(self) -> tuple[UUID, ...]:
        return tuple(UUID(session) for session in self._call("live-sessions")["sessions"])
