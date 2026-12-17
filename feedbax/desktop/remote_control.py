"""The operations of the app's one owner of remote runs, which the home backend of an installed Studio keeps and serves on
its control socket to the project backends, the Service and the commands (`remote_client`), and the records they take
and answer with."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from uuid import UUID

from feedbax.contracts.base import StrictModel
from feedbax.contracts.jobs import (
    RemoteQuoteRequest, RemoteRunsState, RunPodAccount, RunPodAccountCandidate, RunPodAccountConnect,
    RunPodAccountOutcome, RunPodAccountProblem, RunPodConnectMethod, RunPodEmailCode, RunPodEmailCodeSent,
    RunPodMachine, RunPodMachineAdded, RunPodMachineOffers, RunPodNoAccount, StopMode, StudioActivityJob,
    StudioJobEvent, StudioJobEventHistory, StudioJobStopItem, StudioMachineQuote, StudioSpendingChange,
    StudioSubmissionActor, StudioVenueStream,
)
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.train_guard import Guard
from feedbax.desktop.control import STREAM_REPEAT_SECONDS
from feedbax.host.logs import LogPart
from feedbax.host.protocol import JsonObject
from feedbax.job_requests import ResumedRun
from feedbax.orchestration.delegation import Delegation
from feedbax.web.operations import CONTROL_ROOT, Backend, NoResponse, Operations

if TYPE_CHECKING:
    from fastapi import FastAPI

FOLLOW_PATH = CONTROL_ROOT + "/remote-runs/states"
"""The stream of the owner's documents, which is not an operation: it answers in lines for as long as it is held."""

operations = Operations(root=CONTROL_ROOT)


class StateRequest(StrictModel):
    after: int | None
    wait: float


class StateAnswer(StrictModel):
    state: RemoteRunsState | None
    """None when no document newer than ``after`` came within ``wait``."""


class Quote(StrictModel):
    quote: UUID
    project: str


class Confirmed(StrictModel):
    confirmed: bool


class Stage(StrictModel):
    quote: UUID
    delegation: Delegation


class Opening(StrictModel):
    quote: UUID


class Stop(StrictModel):
    job_ids: list[str]
    mode: StopMode


class Stopped(StrictModel):
    items: list[StudioJobStopItem]


class Resume(StrictModel):
    run: ResumedRun
    job_id: str
    token: str
    until: int | None
    guards: tuple[Guard, ...]
    actor: StudioSubmissionActor


class Job(StrictModel):
    job_id: str


class ActivityJob(StrictModel):
    job: StudioActivityJob | None


class DismissOpening(StrictModel):
    project: str
    store: Path
    key: RunKey


class Dismissed(StrictModel):
    requests: tuple[RequestId, ...]


class Close(StrictModel):
    session_id: UUID


class Spending(StrictModel):
    change: StudioSpendingChange


class LiveSessions(StrictModel):
    sessions: list[UUID]


class Account(StrictModel):
    account: RunPodAccount | None


class EmailCodeSent(StrictModel):
    outcome: RunPodEmailCodeSent | RunPodAccountProblem


class AccountCheck(StrictModel):
    method: RunPodConnectMethod


class AccountChecked(StrictModel):
    outcome: RunPodAccountCandidate | RunPodAccountProblem


class MachineOffers(StrictModel):
    offers: RunPodMachineOffers | RunPodNoAccount


class Frame(StrictModel):
    frame: JsonObject | None


class Log(StrictModel):
    job_id: str
    start: int | None
    limit: int
    wait: float


class LogAnswer(StrictModel):
    log: LogPart | None


class RunEvents(StrictModel):
    events: list[StudioJobEvent] | None


class History(StrictModel):
    stream: StudioVenueStream
    after: int
    through: int
    projects: list[str]


@operations()
def read_remote_runs_state(backend: Backend, request: StateRequest) -> StateAnswer:
    return StateAnswer(state=backend.remote_runs_owner.state(request.after, min(request.wait, STREAM_REPEAT_SECONDS)))


@operations(writes=True)
def quote_machine(backend: Backend, request: RemoteQuoteRequest) -> StudioMachineQuote:
    return backend.remote_runs_owner.quote_machine(request)


@operations()
def read_staged(backend: Backend, request: Quote) -> Confirmed:
    return Confirmed(confirmed=backend.remote_runs_owner.staged(request.quote, request.project))


@operations(writes=True)
def attest_quote(backend: Backend, request: Quote) -> Confirmed:
    return Confirmed(confirmed=backend.remote_runs_owner.attest(request.quote, request.project))


@operations(writes=True)
def stage_quote(backend: Backend, request: Stage) -> NoResponse:
    backend.remote_runs_owner.stage(request.quote, request.delegation)
    return NoResponse()


@operations(writes=True)
def acknowledge_opening(backend: Backend, request: Opening) -> NoResponse:
    backend.remote_runs_owner.acknowledge_opening(request.quote)
    return NoResponse()


@operations(writes=True)
def stop_remote_runs(backend: Backend, request: Stop) -> Stopped:
    return Stopped(items=backend.remote_runs_owner.stop(request.job_ids, request.mode))


@operations(writes=True)
def resume_remote_run(backend: Backend, request: Resume) -> ActivityJob:
    return ActivityJob(job=backend.remote_runs_owner.resume(
        backend.job_service, request.run, request.job_id, request.token, until=request.until, guards=request.guards,
        actor=request.actor,
    ))


@operations(writes=True)
def acknowledge_remote_run(backend: Backend, request: Job) -> ActivityJob:
    return ActivityJob(job=backend.remote_runs_owner.acknowledge(backend.job_service, request.job_id))


@operations(writes=True)
def dismiss_opening(backend: Backend, request: DismissOpening) -> Dismissed:
    return Dismissed(requests=tuple(
        backend.remote_runs_owner.dismiss_opening(request.project, request.store, request.key),
    ))


@operations(writes=True)
def close_session(backend: Backend, request: Close) -> NoResponse:
    backend.remote_runs_owner.close(request.session_id)
    return NoResponse()


@operations(writes=True)
def change_spending(backend: Backend, request: Spending) -> NoResponse:
    backend.remote_runs_owner.change_spending(request.change)
    return NoResponse()


@operations()
def read_live_sessions(backend: Backend) -> LiveSessions:
    return LiveSessions(sessions=list(backend.remote_runs_owner.live_sessions()))


@operations()
def read_run_pod_account(backend: Backend) -> Account:
    state = backend.remote_runs_owner.state()
    assert state is not None
    return Account(account=state.runpod)


@operations(writes=True)
def send_run_pod_email_code(backend: Backend, request: RunPodEmailCode) -> EmailCodeSent:
    return EmailCodeSent(outcome=backend.remote_runs_owner.send_runpod_email_code(request))


@operations(writes=True)
def check_run_pod_account(backend: Backend, request: AccountCheck) -> AccountChecked:
    return AccountChecked(outcome=backend.remote_runs_owner.check_runpod_account(request.method))


@operations(writes=True)
def connect_run_pod_account(backend: Backend, request: RunPodAccountConnect) -> RunPodAccountOutcome:
    return backend.remote_runs_owner.connect_runpod_account(request.candidate)


@operations(writes=True)
def disconnect_run_pod_account(backend: Backend) -> RunPodAccountOutcome:
    return backend.remote_runs_owner.disconnect_runpod_account()


@operations()
def read_run_pod_machine_offers(backend: Backend) -> MachineOffers:
    return MachineOffers(offers=backend.remote_runs_owner.runpod_machine_offers())


@operations(writes=True)
def add_run_pod_machine(backend: Backend, request: RunPodMachine) -> RunPodMachineAdded:
    return backend.remote_runs_owner.add_runpod_machine(request)


@operations()
def read_venue_frame(backend: Backend, request: Job) -> Frame:
    return Frame(frame=backend.remote_runs_owner.venue_frame(request.job_id))


@operations()
def read_venue_log(backend: Backend, request: Log) -> LogAnswer:
    return LogAnswer(log=backend.remote_runs_owner.venue_log(
        request.job_id, start=request.start, limit=request.limit, wait=request.wait,
    ))


@operations()
def read_venue_run_events(backend: Backend, request: Job) -> RunEvents:
    return RunEvents(events=backend.remote_runs_owner.venue_run_events(request.job_id))


@operations()
def read_venue_history(backend: Backend, request: History) -> StudioJobEventHistory:
    return backend.remote_runs_owner.venue_history(
        request.stream, after=request.after, through=request.through, projects=request.projects,
    )


def register_remote_runs_control(app: FastAPI, owner) -> None:
    """Serve ``owner``'s operations, and the stream of its documents, on ``app``'s control socket."""
    from fastapi.responses import StreamingResponse
    from starlette.concurrency import run_in_threadpool

    from feedbax.web.operation_routes import mount

    app.state.remote_runs_owner = owner
    mount(app, operations)

    @app.get(FOLLOW_PATH, include_in_schema=False)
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
