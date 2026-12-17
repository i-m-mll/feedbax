"""The client of the app's one owner of remote runs, over the home backend's control socket. The owner's operations and
the records they carry are in `remote_control`."""

from __future__ import annotations

import http.client
import json
import socket
import sys
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import BaseModel, TypeAdapter

from feedbax.contracts.base import StrictModel
from feedbax.contracts.jobs import (
    RemoteQuoteRequest, RemoteRunsState, RunPodAccount, RunPodAccountCandidate, RunPodAccountConnect,
    RunPodAccountOutcome, RunPodAccountProblem, RunPodConnectMethod, RunPodEmailCode, RunPodEmailCodeSent,
    RunPodKeyMethod, RunPodMachine, RunPodMachineAdded, RunPodMachineOffers, RunPodNoAccount, StopMode,
    StudioActivityJob, StudioJobEvent, StudioJobEventHistory, StudioJobStopItem, StudioMachineQuote,
    StudioSpendingChange, StudioSubmissionActor, StudioVenueStream,
)
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.refusal import AnyRefusal, Refused
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.train_guard import Guard
from feedbax.desktop import remote_control as remote
from feedbax.desktop.control import STREAM_SILENCE_SECONDS, _LocalConnection
from feedbax.host.logs import LogPart
from feedbax.host.protocol import JsonObject
from feedbax.job_requests import ResumedRun
from feedbax.orchestration.delegation import Delegation
from feedbax.orchestration.session import SessionError
from feedbax.phases import waiting
from feedbax.web.operations import NoRequest

if TYPE_CHECKING:
    from feedbax.jobs import JobService

_REFUSALS = TypeAdapter(list[AnyRefusal])

_FOLLOW_PAUSE = 0.5
_FOLLOW_PAUSE_LIMIT = 30.0
"""The pauses before a lost stream of the owner's documents is opened again: the first, and the longest."""


class RemoteRunsClient:
    """The app's owner of remote runs, as a project backend reaches it."""

    def __init__(self, control: Path, controllers: tuple[Path, ...] = ()) -> None:
        self.control = control
        self.controllers = controllers

    def _call(self, id: str, request: StrictModel | str = NoRequest(), *, timeout: float = 30) -> BaseModel:
        """Operation ``id``'s answer to ``request``, sent as JSON in UTF-8; a string is sent as it is, for a request that
        carries a secret."""
        with waiting("Studio's machines"):
            return self._answered(remote.operations[id], request, timeout=timeout)

    def _answered(self, operation, request: StrictModel | str, *, timeout: float) -> BaseModel:
        text = request if isinstance(request, str) else request.model_dump_json(by_alias=True)
        connection = _LocalConnection(self.control, timeout=timeout)
        try:
            connection.request(
                "POST", operation.path, body=text.encode(), headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            data = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise SessionError("Studio's machines are unavailable to this project.") from error
        finally:
            connection.close()
        if response.status == 200:
            return operation.response.model_validate_json(data)
        reply = json.loads(data)
        if isinstance(reply, dict) and "refusals" in reply:
            raise Refused(*_REFUSALS.validate_python(reply["refusals"]))
        print(f"Studio's machines failed {operation.id} (HTTP {response.status}): {reply}", file=sys.stderr, flush=True)
        raise SessionError("Studio's machines refused this project's request.")

    def state(self, after: int | None = None, wait: float = 0) -> RemoteRunsState | None:
        return self._call(
            "readRemoteRunsState", remote.StateRequest(after=after, wait=wait), timeout=wait + 30,
        ).state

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
                    connection.request("GET", remote.FOLLOW_PATH)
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
        return self._call("quoteMachine", body, timeout=120)

    def staged(self, quote_id: UUID, project: str) -> bool:
        return self._call("readStaged", remote.Quote(quote=quote_id, project=project)).confirmed

    def attest(self, quote_id: UUID, project: str) -> bool:
        # The owner waits for the person's approval.
        return self._call("attestQuote", remote.Quote(quote=quote_id, project=project), timeout=600).confirmed

    def stage(self, quote_id: UUID, delegation: Delegation) -> None:
        self._call("stageQuote", remote.Stage(quote=quote_id, delegation=delegation), timeout=120)

    def acknowledge_opening(self, quote_id: UUID) -> None:
        self._call("acknowledgeOpening", remote.Opening(quote=quote_id))

    def stop(self, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
        return self._call("stopRemoteRuns", remote.Stop(job_ids=list(job_ids), mode=mode)).items

    def resume(
        self, local: JobService, run: ResumedRun, job_id: str, token: str, *, until: int | None,
        guards: tuple[Guard, ...], actor: StudioSubmissionActor,
    ) -> StudioActivityJob | None:
        return self._call(
            "resumeRemoteRun", remote.Resume(run=run, job_id=job_id, token=token, until=until, guards=guards, actor=actor),
            timeout=120,
        ).job

    def acknowledge(self, local: JobService, job_id: str) -> StudioActivityJob | None:
        return self._call("acknowledgeRemoteRun", remote.Job(job_id=job_id)).job

    def dismiss_opening(self, project: str, store: Path, key: RunKey) -> tuple[RequestId, ...]:
        return self._call("dismissOpening", remote.DismissOpening(project=project, store=store, key=key)).requests

    def close(self, session_id: UUID) -> None:
        self._call("closeSession", remote.Close(session_id=session_id), timeout=120)

    def change_spending(self, change: StudioSpendingChange) -> None:
        # The owner waits for the person's Touch ID.
        self._call("changeSpending", remote.Spending(change=change), timeout=600)

    def runpod_account(self) -> RunPodAccount | None:
        return self._call("readRunPodAccount").account

    def send_runpod_email_code(self, body: RunPodEmailCode) -> RunPodEmailCodeSent | RunPodAccountProblem:
        return self._call("sendRunPodEmailCode", body, timeout=60).outcome

    def check_runpod_account(self, method: RunPodConnectMethod) -> RunPodAccountCandidate | RunPodAccountProblem:
        revealed = (
            {"method": method.method, "key": method.key.get_secret_value()} if isinstance(method, RunPodKeyMethod)
            else {"method": method.method, "attempt": str(method.attempt), "code": method.code.get_secret_value()}
        )
        return self._call("checkRunPodAccount", json.dumps({"method": revealed}), timeout=60).outcome

    def connect_runpod_account(self, candidate: UUID) -> RunPodAccountOutcome:
        return self._call("connectRunPodAccount", RunPodAccountConnect(candidate=candidate), timeout=60)

    def disconnect_runpod_account(self) -> RunPodAccountOutcome:
        return self._call("disconnectRunPodAccount", timeout=60)

    def runpod_machine_offers(self) -> RunPodMachineOffers | RunPodNoAccount:
        return self._call("readRunPodMachineOffers", timeout=60).offers

    def add_runpod_machine(self, machine: RunPodMachine) -> RunPodMachineAdded:
        return self._call("addRunPodMachine", machine)

    def venue_history(
        self, stream: StudioVenueStream, *, after: int, through: int, projects: Sequence[str],
    ) -> StudioJobEventHistory:
        return self._call("readVenueHistory", remote.History(
            stream=stream, after=after, through=through, projects=list(projects),
        ))

    def venue_frame(self, job_id: str) -> JsonObject | None:
        return self._call("readVenueFrame", remote.Job(job_id=job_id)).frame

    def venue_log(self, job_id: str, *, start: int | None, limit: int, wait: float) -> LogPart | None:
        return self._call(
            "readVenueLog", remote.Log(job_id=job_id, start=start, limit=limit, wait=wait), timeout=wait + 30,
        ).log

    def venue_run_events(self, job_id: str) -> list[StudioJobEvent] | None:
        return self._call("readVenueRunEvents", remote.Job(job_id=job_id)).events

    def live_sessions(self) -> tuple[UUID, ...]:
        return tuple(self._call("readLiveSessions").sessions)
