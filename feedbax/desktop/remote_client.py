"""The client of the app's one owner of remote runs, over the home backend's control socket, and what its requests
carry. The owner's routes are in `remote_control`."""

from __future__ import annotations

import http.client
import json
import socket
import sys
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from pydantic import TypeAdapter

from feedbax.contracts.base import StrictModel
from feedbax.contracts.jobs import (
    RemoteQuoteRequest, RemoteRunsState, RunPodAccount, RunPodAccountCandidate, RunPodAccountConnect,
    RunPodAccountOutcome, RunPodAccountProblem, RunPodConnectMethod, RunPodEmailCode, RunPodEmailCodeSent,
    RunPodKeyMethod, RunPodMachine, RunPodMachineAdded, RunPodMachineOffers, RunPodNoAccount, StopMode,
    StudioActivityJob, StudioJobEvent, StudioSubmissionActor, StudioJobEventHistory, StudioJobStopItem, StudioMachineQuote, StudioSpendingChange,
    StudioVenueStream,
)
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.refusal import AnyRefusal, Refused
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.train_guard import Guard
from feedbax.desktop.control import REMOTE_RUNS_ROUTE as ROUTE, STREAM_SILENCE_SECONDS, _LocalConnection
from feedbax.host.logs import LogPart
from feedbax.host.protocol import JsonObject
from feedbax.job_requests import ResumedRun
from feedbax.orchestration.delegation import Delegation
from feedbax.orchestration.session import SessionError
from feedbax.phases import waiting

if TYPE_CHECKING:
    from feedbax.jobs import JobService

_Fault = Literal["refused"]


class Quote(StrictModel):
    quote: UUID
    project: str


class Stage(StrictModel):
    quote: UUID
    delegation: Delegation


class Opening(StrictModel):
    quote: UUID


class Stop(StrictModel):
    job_ids: list[str]
    mode: StopMode


class Resume(StrictModel):
    run: ResumedRun
    job_id: str
    token: str
    until: int | None = None
    guards: tuple[Guard, ...] = ()
    actor: StudioSubmissionActor


class Job(StrictModel):
    job_id: str


class RunEvents(StrictModel):
    events: list[StudioJobEvent] | None


class Close(StrictModel):
    session_id: UUID


class DismissOpening(StrictModel):
    project: str
    store: Path
    key: RunKey


class Spending(StrictModel):
    change: StudioSpendingChange


class Log(StrictModel):
    job_id: str
    start: int | None
    limit: int
    wait: float


class History(StrictModel):
    stream: StudioVenueStream
    after: int
    through: int
    projects: list[str]


REFUSALS = TypeAdapter(list[AnyRefusal])

_FOLLOW_PAUSE = 0.5
_FOLLOW_PAUSE_LIMIT = 30.0
"""The pauses before a lost stream of the owner's documents is opened again: the first, and the longest."""

_RAISE: dict[_Fault, Callable[[dict], Exception]] = {
    "refused": lambda reply: Refused(*REFUSALS.validate_python(reply["refusals"])),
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
        with waiting("Studio's machines"):
            return self._answered(action, body, timeout=timeout)

    def _answered(self, action: str, body: StrictModel | str | None, *, timeout: float) -> Any:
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
        return self._call("staged", Quote(quote=quote_id, project=project)) is True

    def attest(self, quote_id: UUID, project: str) -> bool:
        # The owner waits for the person's approval.
        return self._call("attest", Quote(quote=quote_id, project=project), timeout=600) is True

    def stage(self, quote_id: UUID, delegation: Delegation) -> None:
        self._call("stage", Stage(quote=quote_id, delegation=delegation), timeout=120)

    def acknowledge_opening(self, quote_id: UUID) -> None:
        self._call("acknowledge-opening", Opening(quote=quote_id))

    def stop(self, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
        return _STOPPED.validate_python(self._call("stop", Stop(job_ids=list(job_ids), mode=mode)))

    def resume(
        self, local: JobService, run: ResumedRun, job_id: str, token: str, *, until: int | None,
        guards: tuple[Guard, ...], actor: StudioSubmissionActor,
    ) -> StudioActivityJob | None:
        raw = self._call(
            "resume", Resume(run=run, job_id=job_id, token=token, until=until, guards=guards, actor=actor), timeout=120,
        )
        return StudioActivityJob.model_validate(raw) if raw is not None else None

    def acknowledge(self, local: JobService, job_id: str) -> StudioActivityJob | None:
        raw = self._call("acknowledge", Job(job_id=job_id))
        return StudioActivityJob.model_validate(raw) if raw is not None else None

    def dismiss_opening(self, project: str, store: Path, key: RunKey) -> tuple[RequestId, ...]:
        return tuple(self._call("dismiss-opening", DismissOpening(project=project, store=store, key=key)))

    def close(self, session_id: UUID) -> None:
        self._call("close", Close(session_id=session_id), timeout=120)

    def change_spending(self, change: StudioSpendingChange) -> None:
        # The owner waits for the person's Touch ID.
        self._call("spending", Spending(change=change), timeout=600)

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
        return StudioJobEventHistory.model_validate(self._call("history", History(
            stream=stream, after=after, through=through, projects=list(projects),
        )))

    def venue_frame(self, job_id: str) -> JsonObject | None:
        return self._call("frame", Job(job_id=job_id))["frame"]

    def venue_log(self, job_id: str, *, start: int | None, limit: int, wait: float) -> LogPart | None:
        return self._call("log", Log(job_id=job_id, start=start, limit=limit, wait=wait), timeout=wait + 30)["log"]

    def venue_run_events(self, job_id: str) -> list[StudioJobEvent] | None:
        return RunEvents.model_validate(self._call("run-events", Job(job_id=job_id))).events

    def live_sessions(self) -> tuple[UUID, ...]:
        return tuple(UUID(session) for session in self._call("live-sessions")["sessions"])
