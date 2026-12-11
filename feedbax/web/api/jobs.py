"""HTTP projection of the shared job service."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from time import monotonic
from typing import Annotated
from uuid import UUID

import orjson

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from feedbax.contracts.base import sent_json
from feedbax.feeds import Cursor, ReadAgain
from feedbax.contracts.dataset import DatasetDescriptor
from feedbax.contracts.execution_target import ExecutionTargets, LOCAL_TARGET_ID, RunMemory, RunMemoryChange
from feedbax.contracts.request_refs import RequestKind
from feedbax.contracts.jobs import (
    MAX_TRAIN_METRIC_INTERVALS,
    StudioActivityJob,
    StudioEvaluationObjectiveSeries,
    StudioEventReset,
    StudioEventWatermark,
    StudioJobEventHistory,
    StudioJobLog,
    StudioJobResumeRequest,
    StudioJobSnapshot,
    StudioJobStopItem,
    StudioJobStopRequest,
    StudioSubmissionActor,
    StudioJobSubmission,
    StudioTrainMetricHistory,
    StudioRunFrame,
    StudioLocalSession,
    StudioRemoteSession,
    StudioVenueStream,
    StudioMachineApproval,
    StudioMachineApprovalReceipt,
    StudioMachineQuote,
    StudioSavedEvaluationRead,
    StudioSavedEvaluationReplayRequest,
    StudioSavedMachineQuoteRequest,
    StudioSavedTrainRunRequest,
    StudioPlanCheckFailed,
    StudioPlanStepChecked,
    StudioPlanStepCompiled,
    StudioRunFollowed,
    StudioStoppedCheckpoint,
    StudioPlanStructure,
    StudioSavedTrainRuns,
    StudioSpendingChange,
    RunPodAccountCandidate,
    RunPodAccountConnect,
    RunPodAccountOutcome,
    RunPodAccountProblem,
    RunPodConnectMethod,
    RunPodEmailCode,
    RunPodEmailCodeSent,
    RunPodMachine,
    RunPodMachineAdded,
    RunPodMachineOffers,
    RunPodNoAccount,
    StudioStepTrials,
    StudioRunDetails,
    StudioRunDetailsRead,
)
from feedbax.contracts.project import Sha256
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.studio_analyze import MAX_OPERATION_DATASET_PAGE, StudioOperationDatasetPage
from feedbax.contracts.studio_project import StudioProjectPlanChanged
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.trial_clock import StudioSavedFigureMeanRequest
from feedbax.contracts.trial_record import StudioTrialReplayResponse
from feedbax.host import HostError, logs
from feedbax.jobs import JobConflict, JobNotFound, JobService, RunsUnconfirmed
from feedbax.orchestration.session import ProviderUnreachable, SessionError
from feedbax.web.api.projects import ProjectRevisionWatch, _project_response
from feedbax.web.services.job_activity import FollowerStopped, JobActivity
from feedbax.web.services.plan_step_events import PlanStepEvent
from feedbax.web.services.project_plan import ProjectPlanService, ResultNotKept, admit_run_selection, saved_step_guards
from feedbax.web.services.remote_runs import ProjectRemoteRuns
from feedbax.web.services.result_keeping import ResultKeeping, ResultKeepingRefused, kept_results
from feedbax.web.services.side_runs import SideRunRefused, SideRuns
from feedbax.contracts.result_keeping import (
    StudioKeptRemoved, StudioRemoveKeptRequest, StudioResultHoldRequest, StudioResultKeepEdit,
    StudioResultKeepHeldRequest, StudioResultKeepingRefusal, StudioResultKeepRequest, StudioResultNotKept,
    StudioResultRecomputed, StudioResultRecomputeRequest, StudioResultsKept,
)
from feedbax.contracts.side_run import (
    StudioSideRunLaunch, StudioSideRunLaunched, StudioSideRunPromoted, StudioSideRunRefusal, StudioSideRunRerun,
    StudioSideRuns,
)


router = APIRouter(prefix="/api", tags=["jobs"])
_FOLDER_OBSERVATION_INTERVAL = 0.5
MAX_JOB_LOG_WAIT = 30.0
"""The longest a log read waits for the log to grow, in seconds; each waiting read holds a request thread."""
_JOB_RETRY_INTERVAL = 0.5
_PLAN_JOB_EVENTS = frozenset({
    "activity", "queued", "assigned", "accepted", "stopping", "blocked", "terminal", "reused",
})
"""The job events after which a project's whole plan is checked again."""
_RUN_JOB_EVENTS = frozenset({"phase", "progress"})
"""The job events after which the steps that hold their request are checked again."""
_READ_JOB_EVENTS = frozenset({"publication"})
"""The job events after which the steps that hold their request, and the steps that read those, are checked again."""


class _Rechecks:
    """The requests a page of job events changed, by project, and whether their readers are checked too."""

    def __init__(self) -> None:
        self.runs: dict[tuple[str, bool], dict[str, Cursor | None]] = {}

    def add(self, project: str, request: str, kind: str, cursor: Cursor | None) -> None:
        """Note one event; ``cursor`` is its place in the Host's stream, None for an event of another source."""
        if kind in _RUN_JOB_EVENTS or kind in _READ_JOB_EVENTS:
            changed = self.runs.setdefault((project, kind in _READ_JOB_EVENTS), {})
            earlier = changed.get(request)
            changed[request] = cursor if cursor is None or earlier is None else max(earlier, cursor, key=lambda held: held.position)

    def run(self, plans: ProjectPlanService) -> None:
        for (project, readers), requests in self.runs.items():
            plans.recheck(project, requests, readers=readers)


def _jobs(request: Request) -> JobService:
    return request.app.state.job_service


def _activity(request: Request) -> JobActivity:
    return request.app.state.job_activity


def _activity_error(exc: FollowerStopped) -> HTTPException:
    return HTTPException(503, detail={"code": "job_activity_stopped", "message": str(exc)})


def _host_error(exc: HostError) -> HTTPException:
    status = 503 if exc.code in {"unavailable", "disconnected", "protocol_version", "runtime_unavailable"} else 409
    return HTTPException(status, detail={"code": exc.code, "message": str(exc)})


class _Sent(Response):
    """A contract record serialized as its events are (`sent_json`), so a field is spelled one way in both."""

    media_type = "application/json"

    def render(self, content: BaseModel) -> bytes:
        return sent_json(content).encode()


@router.get("/projects/{project_id}/train-runs", response_model=StudioSavedTrainRuns)
def saved_train_runs(project_id: ProjectName, revision: Sha256, request: Request, response: Response) -> _Sent:
    """At once, each step's latest checked statuses and the others pending; starts a check whose steps arrive as
    ``plan_step_checked`` events."""
    try:
        return _Sent(_project_response(
            response, lambda: request.app.state.project_plan.check(project_id, revision=revision),
        ), headers=dict(response.headers))
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/projects/{project_id}/jobs/{job_id}/stopped-checkpoint")
def stopped_checkpoint(
    project_id: ProjectName, job_id: str, revision: Sha256, request: Request, response: Response,
) -> StudioStoppedCheckpoint:
    try:
        return _project_response(response, lambda: request.app.state.project_plan.stopped_checkpoint(
            project_id, revision=revision, job_id=job_id,
        ))
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/projects/{project_id}/plan-structure", response_model=StudioPlanStructure)
def plan_structure(project_id: ProjectName, revision: Sha256, request: Request, response: Response) -> _Sent:
    return _Sent(_project_response(
        response, lambda: request.app.state.project_plan.structure(project_id, revision=revision),
    ), headers=dict(response.headers))


@router.get("/projects/{project_id}/plan-step", response_model_exclude_unset=True)
def plan_step(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, request: Request, response: Response,
) -> StudioPlanStepCompiled:
    try:
        return _project_response(response, lambda: request.app.state.project_plan.step_structure(
            project_id, revision=revision, variant=variant, step=step,
        ))
    except LookupError as exc:
        raise HTTPException(404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/run-followed", response_model_exclude_unset=True)
def run_followed(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, row: str, request: Request, response: Response,
) -> StudioRunFollowed:
    """What one run follows, read when a followed field is shown."""
    try:
        return _project_response(response, lambda: request.app.state.project_plan.run_followed(
            project_id, revision=revision, variant=variant, step=step, row=row,
        ))
    except LookupError as exc:
        raise HTTPException(404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/step-runs", response_model=StudioSavedTrainRuns)
def step_runs(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, request: Request, response: Response,
) -> _Sent:
    """One step's checked runs, read now; starts no check."""
    try:
        return _Sent(_project_response(response, lambda: request.app.state.project_plan.step_runs(
            project_id, revision=revision, variant=variant, step=step,
        )), headers=dict(response.headers))
    except LookupError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/projects/{project_id}/step-trials")
def step_trials(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, request: Request, response: Response,
) -> StudioStepTrials:
    try:
        return _project_response(response, lambda: request.app.state.project_plan.step_trials(
            project_id, revision=revision, variant=variant, step=step,
        ))
    except HostError as exc:
        raise _host_error(exc) from exc


@router.post("/projects/{project_id}/run-details")
def run_details(
    project_id: ProjectName, body: StudioRunDetailsRead, request: Request, response: Response,
) -> StudioRunDetails:
    """The detail of the saved results of the runs a window shows."""
    try:
        return _project_response(response, lambda: request.app.state.project_plan.run_details(
            project_id, revision=body.revision, keys=[RunKey(key.variant, key.step, key.row) for key in body.keys],
        ))
    except HostError as exc:
        raise _host_error(exc) from exc


@router.post("/projects/{project_id}/train-runs", status_code=202)
def run_saved_train(
    project_id: ProjectName, body: StudioSavedTrainRunRequest, request: Request, response: Response,
    background: BackgroundTasks,
) -> StudioJobSubmission:
    if body.target != LOCAL_TARGET_ID:
        raise HTTPException(409, detail="Review and approve the machine quote first.")
    folders = request.app.state.project_folders

    def admit() -> StudioJobSubmission:
        ran = [RunKey(key.variant, key.step, key.row) for key in body.run_keys]
        reviewed = request.app.state.project_plan.read(
            project_id, revision=body.revision, steps={(key.variant, key.step) for key in ran},
        )
        return admit_run_selection(
            reviewed, ran, folders, _jobs(request), token=body.token, named=ran,
            confirmed={RunKey(key.variant, key.step, key.row) for key in body.confirmed},
            again=ran if body.again else (), until=body.until,
        )

    try:
        submission = _project_response(response, admit)
    except RunsUnconfirmed as exc:
        raise HTTPException(409, detail=exc.refusal.model_dump(mode="json")) from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc
    _activity(request).advance()
    background.add_task(_jobs(request).warm)
    return submission


def _side_run_response[Result](response: Response, request: Request, operation: Callable[[SideRuns], Result]) -> Result:
    try:
        return _project_response(response, lambda: operation(request.app.state.side_runs))
    except SideRunRefused as exc:
        refusal = StudioSideRunRefusal(code=exc.code, path=exc.path, detail=exc.detail)
        raise HTTPException(409, detail=refusal.model_dump(mode="json")) from exc
    except RunsUnconfirmed as exc:
        raise HTTPException(409, detail=exc.refusal.model_dump(mode="json")) from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/projects/{project_id}/side-runs", response_model_exclude_unset=True)
def side_runs(project_id: ProjectName, request: Request, response: Response, step: str | None = None) -> StudioSideRuns:
    """The project's side runs, of ``step`` when it is given, with the status of each one's latest attempt."""
    return _side_run_response(response, request, lambda runs: StudioSideRuns(side_runs=runs.listing(project_id, step)))


def _launched(request: Request, record, submission: StudioJobSubmission) -> StudioSideRunLaunched:
    _activity(request).advance()
    return StudioSideRunLaunched(id=record.id, record=record, submission=submission)


@router.post("/projects/{project_id}/side-runs", status_code=202)
def launch_side_run(
    project_id: ProjectName, body: StudioSideRunLaunch, request: Request, response: Response,
) -> StudioSideRunLaunched:
    key = RunKey(body.run.variant, body.run.step, body.run.row)
    record, submission = _side_run_response(response, request, lambda runs: runs.launch(
        project_id, key, body.patches, note=body.note, revision=body.revision, token=body.token, until=body.until,
        confirmed={RunKey(item.variant, item.step, item.row) for item in body.confirmed},
    ))
    return _launched(request, record, submission)


@router.post("/projects/{project_id}/side-runs/{side_run}/rerun", status_code=202)
def rerun_side_run(
    project_id: ProjectName, side_run: str, body: StudioSideRunRerun, request: Request, response: Response,
) -> StudioSideRunLaunched:
    record, submission = _side_run_response(response, request, lambda runs: runs.rerun(
        project_id, side_run, token=body.token, until=body.until,
        confirmed={RunKey(item.variant, item.step, item.row) for item in body.confirmed},
    ))
    return _launched(request, record, submission)


@router.post("/projects/{project_id}/side-runs/{side_run}/promote")
def promote_side_run(
    project_id: ProjectName, side_run: str, request: Request, response: Response,
) -> StudioSideRunPromoted:
    return _side_run_response(response, request, lambda runs: runs.promote(project_id, side_run))


@router.delete("/projects/{project_id}/side-runs/{side_run}", status_code=204)
def dismiss_side_run(project_id: ProjectName, side_run: str, request: Request, response: Response) -> None:
    _side_run_response(response, request, lambda runs: runs.dismiss(project_id, side_run))


def _keeping_response[Result](
    response: Response, request: Request, operation: Callable[[ResultKeeping], Result],
) -> Result:
    try:
        return _project_response(response, lambda: operation(request.app.state.result_keeping))
    except ResultKeepingRefused as exc:
        refusal = StudioResultKeepingRefusal(code=exc.code, path=exc.path, detail=exc.detail, reader=exc.reader)
        raise HTTPException(409, detail=refusal.model_dump(mode="json")) from exc
    except RunsUnconfirmed as exc:
        raise HTTPException(409, detail=exc.refusal.model_dump(mode="json")) from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.post("/projects/{project_id}/result-keeping/edit")
def result_keep_edit(
    project_id: ProjectName, body: StudioResultKeepRequest, request: Request, response: Response,
) -> StudioResultKeepEdit:
    """The edit Keep Result or Stop Keeping Result saves, as one change; refused for Stop Keeping Result on an output
    a Train or an Evaluate reads."""
    stored = _keeping_response(response, request, lambda keeping: keeping.keep_edit(
        project_id, body.revision, body.step, body.element, body.keep, body.chosen_steps,
    ))
    return StudioResultKeepEdit(
        files=stored.files, created=list(stored.created), reached=sorted(stored.reached), kept=kept_results(stored.kept),
    )


@router.post("/projects/{project_id}/result-keeping/remove-kept")
def result_remove_kept(
    project_id: ProjectName, body: StudioRemoveKeptRequest, request: Request, response: Response,
) -> StudioKeptRemoved:
    """Remove Kept Result: release from the Store the kept outputs of the nodes the saved project marks not kept, all
    or none; refused on the node when a live job reads one, or the results changed since ``plan``."""
    kept, record = _keeping_response(response, request, lambda keeping: keeping.remove_kept(
        project_id, body.steps, body.element, plan=body.plan, command=body.command,
        actor=StudioSubmissionActor(client="studio"),
    ))
    if record is None:
        return StudioKeptRemoved(count=0, size_bytes=0)
    return StudioKeptRemoved(record=record.id, count=len(kept.results), size_bytes=kept.size)


@router.post("/projects/{project_id}/result-keeping/held")
def result_keep_held(
    project_id: ProjectName, body: StudioResultKeepHeldRequest, request: Request, response: Response,
) -> StudioResultsKept:
    """After Keep Result is saved: give the Store the outputs of the kept nodes that the Host still holds."""
    kept = _keeping_response(response, request, lambda keeping: keeping.keep_held(project_id, body.steps, body.element))
    return StudioResultsKept(kept=list(kept))


@router.post("/projects/{project_id}/result-keeping/recompute", status_code=202)
def result_recompute(
    project_id: ProjectName, body: StudioResultRecomputeRequest, request: Request, response: Response,
    background: BackgroundTasks,
) -> StudioResultRecomputed:
    """Recompute Result: hold the released outputs of the requests for a viewer and make them again."""
    run = RunKey(body.key.variant, body.key.step, body.key.row)
    submission = _keeping_response(response, request, lambda keeping: keeping.recompute(
        project_id, body.revision, run, body.request_ids, token=body.token,
    ))
    if submission is None:
        return StudioResultRecomputed()
    _activity(request).advance()
    background.add_task(_jobs(request).warm)
    return StudioResultRecomputed(submissions=[submission])


@router.post("/projects/{project_id}/result-keeping/holds", status_code=204)
def result_hold(project_id: ProjectName, body: StudioResultHoldRequest, request: Request, response: Response) -> None:
    """Renew a viewer's hold on outputs whose values a window shows."""
    _keeping_response(response, request, lambda keeping: keeping.hold(project_id, body.request_ids))


def _remote_runs(request: Request) -> ProjectRemoteRuns:
    remote = request.app.state.remote_runs
    if remote is None:
        raise HTTPException(503, detail="Machine approval is unavailable.")
    return remote


@router.post("/projects/{project_id}/train-runs/quote")
def quote_saved_run(
    project_id: ProjectName, body: StudioSavedMachineQuoteRequest, request: Request, response: Response,
) -> StudioMachineQuote:
    remote = _remote_runs(request)

    def quote() -> StudioMachineQuote:
        reviewed = request.app.state.project_plan.read(project_id, revision=body.revision)
        return remote.quote(reviewed, body, _jobs(request))

    try:
        return _project_response(response, quote)
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


class _ApprovalResponse(Response):
    def __init__(self, result: StudioMachineApprovalReceipt, headers, release: Callable[[], None]) -> None:
        super().__init__(result.model_dump_json(), status_code=202, media_type="application/json", headers=headers)
        self.release_opening = release

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.release_opening()


@router.post("/projects/{project_id}/train-runs/approve", status_code=202, response_model=StudioMachineApprovalReceipt)
def approve_saved_run(
    project_id: ProjectName, body: StudioMachineApproval, request: Request, response: Response,
) -> StudioMachineApprovalReceipt | Response:
    remote = _remote_runs(request)
    try:
        fresh = _project_response(
            response, lambda: remote.approve(request.app.state.project_folders, project_id, body.quote),
        )
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc
    result = StudioMachineApprovalReceipt(session_id=body.quote)
    if fresh:
        return _ApprovalResponse(result, response.headers, lambda: remote.acknowledge_opening(body.quote))
    return result


@router.post("/projects/{project_id}/evaluate-replay")
def saved_evaluation_replay(
    project_id: ProjectName, body: StudioSavedEvaluationReplayRequest, request: Request, response: Response,
) -> StudioTrialReplayResponse:
    return _evaluation_response(
        response, lambda: request.app.state.project_plan.evaluation_replay(project_id, body),
    )


@router.get("/projects/{project_id}/light-results/{revision}/{job_id}/{role}/{member:path}")
def saved_light_product(
    project_id: ProjectName, revision: Sha256, job_id: str, role: str, member: str, request: Request,
) -> Response:
    response = Response()
    try:
        product = _project_response(response, lambda: request.app.state.project_plan.light_product(
            project_id, revision, job_id, role, member,
        ))
    except JobNotFound as exc:
        raise HTTPException(404, detail="Product is absent from the saved Plan.") from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc
    headers = {"Cache-Control": response.headers["cache-control"], "X-Content-Type-Options": "nosniff"}
    if product.content_security_policy is not None:
        headers["Content-Security-Policy"] = product.content_security_policy
    return Response(product.content, media_type=product.media_type, headers=headers)


def _operation_product_response[Result](response: Response, read: Callable[[], Result]) -> Result:
    try:
        return _project_response(response, read)
    except ResultNotKept as exc:
        raise HTTPException(
            409, detail=StudioResultNotKept(descriptor=exc.descriptor).model_dump(mode="json", exclude_none=True),
        ) from exc
    except JobNotFound as exc:
        raise HTTPException(404, detail="Data is absent from the saved operation product.") from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/projects/{project_id}/operation-products/{revision}/{job_id}/{role}", response_model_exclude_none=True)
def saved_operation_dataset(
    project_id: ProjectName, revision: Sha256, job_id: str, role: str, request: Request, response: Response,
) -> DatasetDescriptor:
    return _operation_product_response(response, lambda: request.app.state.project_plan.operation_dataset(
        project_id, revision, job_id, role,
    ))


@router.get("/projects/{project_id}/operation-products/{revision}/{job_id}/{role}/values")
def saved_operation_dataset_page(
    project_id: ProjectName, revision: Sha256, job_id: str, role: str, request: Request, response: Response,
    field: Annotated[str, Query(min_length=1)], offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_OPERATION_DATASET_PAGE)] = 128,
) -> StudioOperationDatasetPage:
    return _operation_product_response(response, lambda: request.app.state.project_plan.operation_dataset_page(
        project_id, revision, job_id, role, field=field, offset=offset, limit=limit,
    ))


@router.post("/projects/{project_id}/figures/mean")
def saved_figure_mean(
    project_id: ProjectName, body: StudioSavedFigureMeanRequest, request: Request, response: Response,
) -> Response:
    try:
        product = _project_response(response, lambda: request.app.state.project_plan.figure_mean(project_id, body))
    except JobNotFound as exc:
        raise HTTPException(404, detail="Figure is absent from the saved Plan.") from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc
    return Response(
        product.content, media_type=product.media_type,
        headers={"Cache-Control": response.headers["cache-control"], "X-Content-Type-Options": "nosniff"},
    )


@router.post("/projects/{project_id}/evaluate-objective")
def saved_evaluation_objective(
    project_id: ProjectName, body: StudioSavedEvaluationRead, request: Request, response: Response,
) -> StudioEvaluationObjectiveSeries:
    return _evaluation_response(
        response, lambda: request.app.state.project_plan.evaluation_objective(project_id, body),
    )


def _evaluation_response[T](response: Response, read: Callable[[], T]) -> T:
    try:
        return _project_response(response, read)
    except JobNotFound as exc:
        raise HTTPException(404, detail="Evaluate receipt is absent from the saved Plan.") from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/jobs")
def list_jobs(request: Request, project: str | None = None) -> StudioJobSnapshot:
    try:
        snapshot = _activity(request).snapshot(project=project)
        remote = request.app.state.remote_runs
        return remote.snapshot(snapshot, project=project) if remote is not None else snapshot
    except FollowerStopped as exc:
        raise _activity_error(exc) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/jobs/{job_id}/training-metrics", response_model=StudioTrainMetricHistory)
def train_metric_history(
    job_id: str,
    project: Annotated[str, Query(min_length=1)],
    intervals: Annotated[int, Query(ge=1, le=MAX_TRAIN_METRIC_INTERVALS)],
    request: Request,
    response: Response,
) -> Response:
    try:
        store = _project_response(response, lambda: request.app.state.project_folders.read_authored_snapshot(
            project, revision=None,
        ).store_path)
        history = _jobs(request).read_train_metric_history(store=store, job_id=job_id, intervals=intervals)
        return Response(orjson.dumps(history, option=orjson.OPT_SERIALIZE_NUMPY), media_type="application/json")
    except JobNotFound as exc:
        raise HTTPException(404, detail="No completed Train metric history for this attempt.") from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/jobs/{job_id}/frame", response_model=StudioRunFrame)
def job_frame(job_id: str, request: Request) -> Response:
    try:
        frame = _jobs(request).host.job_frame(job_id)
    except HostError as exc:
        raise _host_error(exc) from exc
    return Response(orjson.dumps({"frame": frame}), media_type="application/json")


@router.get("/jobs/{job_id}/log", response_model=StudioJobLog)
def job_log(
    job_id: str,
    request: Request,
    start: Annotated[int | None, Query(ge=0)] = None,
    limit: Annotated[int, Query(ge=1, le=logs.LIMIT)] = logs.LIMIT,
    wait: Annotated[float, Query(ge=0, le=MAX_JOB_LOG_WAIT)] = 0,
) -> Response:
    """At most `limit` bytes of a job's log: its last lines, or with `start` those after it, waiting up to `wait`
    seconds for them."""
    try:
        part = _jobs(request).host.job_log(job_id, start=start, limit=limit, wait=wait)
    except HostError as exc:
        raise _host_error(exc) from exc
    return Response(orjson.dumps(part), media_type="application/json")


@router.post("/jobs/warm", status_code=202)
def warm_workers(request: Request, background: BackgroundTasks) -> None:
    background.add_task(_jobs(request).warm)


@router.post("/jobs/stop", status_code=202)
def stop_jobs(body: StudioJobStopRequest, request: Request) -> list[StudioJobStopItem]:
    try:
        remote = request.app.state.remote_runs
        stopped = (
            remote.stop(_jobs(request), body.job_ids, body.mode) if remote is not None
            else _jobs(request).stop(body.job_ids, body.mode)
        )
    except SessionError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc
    _activity(request).advance()
    return stopped


@router.post("/jobs/{job_id}/resume", status_code=202)
def resume_job(job_id: str, body: StudioJobResumeRequest, request: Request) -> StudioActivityJob:
    try:
        remote = request.app.state.remote_runs
        guards = saved_step_guards(request.app.state.project_folders)
        resumed = (
            remote.resume(_jobs(request), job_id, body.token, until=body.until, guards=guards) if remote is not None
            else _jobs(request).resume(job_id, body.token, until=body.until, guards=guards)
        )
    except JobNotFound as exc:
        raise HTTPException(404, detail="Unknown job") from exc
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc
    _activity(request).advance()
    return resumed


@router.post("/jobs/{job_id}/seen")
def acknowledge_job(job_id: str, request: Request) -> StudioActivityJob:
    try:
        remote = request.app.state.remote_runs
        seen = (
            remote.acknowledge(_jobs(request), job_id) if remote is not None
            else _jobs(request).acknowledge(job_id)
        )
    except JobNotFound as exc:
        raise HTTPException(404, detail="Unknown job") from exc
    except JobConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc
    _activity(request).put(seen)
    return seen


@router.get("/sessions")
def list_sessions(request: Request) -> list[StudioLocalSession | StudioRemoteSession]:
    remote = request.app.state.remote_runs
    local = StudioJobSnapshot(jobs=[], unreadable=[], cursor=0, oldest_cursor=0, sessions=[StudioLocalSession()])
    return remote.snapshot(local).sessions if remote is not None else local.sessions


@router.post("/sessions/{session_id}/close", status_code=204)
def close_session(session_id: UUID, request: Request) -> None:
    try:
        _remote_runs(request).close(session_id)
    except JobNotFound as exc:
        raise HTTPException(404, detail="Unknown machine") from exc
    except SessionError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.put("/machine-spending", status_code=204)
def change_machine_spending(body: StudioSpendingChange, request: Request) -> None:
    """Change how machine spending is approved; the owner confirms with Touch ID."""
    try:
        _remote_runs(request).change_spending(body)
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.post("/runpod-account/email-code")
def send_runpod_email_code(body: RunPodEmailCode, request: Request) -> RunPodEmailCodeSent | RunPodAccountProblem:
    """Ask RunPod to email a sign-in code; the code is then checked as the ``email_code`` method."""
    try:
        return _remote_runs(request).send_runpod_email_code(body)
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.post("/runpod-account/check")
def check_runpod_account(
    body: RunPodConnectMethod, request: Request,
) -> RunPodAccountCandidate | RunPodAccountProblem:
    """Read the RunPod account a connect method reaches; nothing is kept until it is connected."""
    try:
        return _remote_runs(request).check_runpod_account(body)
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.post("/runpod-account/connect")
def connect_runpod_account(body: RunPodAccountConnect, request: Request) -> RunPodAccountOutcome:
    try:
        return _remote_runs(request).connect_runpod_account(body.candidate)
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.post("/runpod-account/disconnect")
def disconnect_runpod_account(request: Request) -> RunPodAccountOutcome:
    try:
        return _remote_runs(request).disconnect_runpod_account()
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.get("/runpod-machines/offers")
def runpod_machine_offers(request: Request) -> RunPodMachineOffers | RunPodNoAccount:
    """The GPU types RunPod offers for a machine on the release's CUDA version or newer, read from RunPod now."""
    try:
        return _remote_runs(request).runpod_machine_offers()
    except ProviderUnreachable as exc:
        raise HTTPException(503, detail=str(exc)) from exc
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.post("/runpod-machines")
def add_runpod_machine(body: RunPodMachine, request: Request) -> RunPodMachineAdded:
    try:
        return _remote_runs(request).add_runpod_machine(body)
    except (JobConflict, SessionError) as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.get("/orchestration/targets")
def list_targets(
    request: Request, kind: Annotated[list[RequestKind] | None, Query()] = None,
) -> ExecutionTargets:
    jobs = _jobs(request)
    if request.app.state.remote_runs is not None:
        catalog = _remote_runs(request).catalog(kind or ())
    else:
        catalog = jobs.targets.catalog(kinds=kind or (), session_submission=False)
    try:
        runtime = jobs.host.runtime_inventory()
    except HostError as exc:
        raise _host_error(exc) from exc
    if runtime is None:
        return catalog
    return catalog.model_copy(update={
        "targets": tuple(
            target.model_copy(update={"profile": target.profile.model_copy(update={"runtime": runtime})})
            if target.profile.kind == "local" else target
            for target in catalog.targets
        ),
    })


@router.get("/run-memory")
def run_memory(request: Request) -> RunMemory:
    try:
        return RunMemory.model_validate(_jobs(request).host.memory())
    except HostError as exc:
        raise _host_error(exc) from exc


@router.put("/run-memory")
def change_run_memory(body: RunMemoryChange, request: Request) -> RunMemory:
    try:
        return RunMemory.model_validate(
            _jobs(request).host.memory(limit=body.limit, default=body.limit is None),
        )
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get("/events/history")
def job_event_history(
    request: Request,
    project: Annotated[str, Query(min_length=1)],
    through: Annotated[int, Query(ge=0)],
    after: Annotated[int, Query(ge=0)] = 0,
    venue: UUID | None = None,
    stream: Annotated[str | None, Query(min_length=1)] = None,
) -> StudioJobEventHistory:
    if after > through:
        raise HTTPException(422, detail="Replay start follows its boundary.")
    try:
        if venue is not None and stream is not None:
            return _remote_runs(request).venue_history(
                StudioVenueStream(session_id=venue, stream_id=stream), after=after, through=through, projects=(project,),
            )
        if venue is not None or stream is not None:
            raise HTTPException(422, detail="Machine history requires both source identifiers.")
        return _activity(request).history(after=after, project=project, through=through)
    except FollowerStopped as exc:
        raise _activity_error(exc) from exc
    except JobNotFound as exc:
        raise HTTPException(404, detail="Unknown machine history.") from exc
    except SessionError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HostError as exc:
        raise _host_error(exc) from exc


@router.get(
    "/events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def job_events(
    request: Request,
    after: Annotated[int, Query(ge=0)] = 0,
    project: Annotated[list[str] | None, Query()] = None,
    last_event_id: Annotated[int | None, Header(ge=0)] = None,
    machine: bool = False,
    folder: Annotated[list[ProjectName] | None, Query()] = None,
) -> StreamingResponse:
    """Folder and plan events from the start; job events once the Host's job log has loaded.

    A connection that names only folders follows no jobs, so it never starts the Host.
    """
    remote = request.app.state.remote_runs if machine else None
    projects = tuple(dict.fromkeys(project or ()))
    folders = tuple(dict.fromkeys(folder or ()))
    follows_jobs = bool(projects) or machine or not folders
    start = last_event_id if last_event_id is not None else after
    observed: set[str] = set()
    resynced: set[str] = set()
    replayed = False

    def resync() -> list[str]:
        """Each observed folder not yet told, since job replay completed, that its plan may have changed."""
        if not replayed:
            return []
        due = sorted(observed - resynced)
        resynced.update(due)
        return due

    async def job_frames() -> AsyncIterator[str]:
        nonlocal replayed
        service = _activity(request)
        venue_positions = {
            (cursor.session_id, cursor.stream_id): cursor.cursor
            for cursor in await run_in_threadpool(remote.venue_cursors)
        } if remote is not None and projects else {}
        boundary: int | None = None
        cursor: Cursor | None = None
        last_remote_version = 0
        wait = 0.0
        while True:
            try:
                if cursor is None:
                    # The window's cursor is a position of the database the Host had when it read.
                    cursor = Cursor((await run_in_threadpool(service.cursor)).instance, start)
                answer = await run_in_threadpool(
                    service.events, after=cursor, projects=projects, wait=wait, machine=machine,
                )
            except HostError:
                await asyncio.sleep(_JOB_RETRY_INTERVAL)
                continue
            except FollowerStopped:
                if not folders:
                    return
                await asyncio.sleep(_JOB_RETRY_INTERVAL)
                continue
            wait = 5 if remote is None else 0.75
            if isinstance(answer, ReadAgain):
                reset = StudioEventReset(oldest_cursor=0, cursor=answer.cursor.position)
                yield f"event: reset\ndata: {reset.model_dump_json()}\n\n"
                return
            head, page = answer
            if boundary is None:
                boundary = head.position
            changed_plans: set[str] = set()
            rechecks = _Rechecks()
            for event in page.events:
                if not replayed and event.cursor > boundary:
                    replayed = True
                    yield _watermark_event("replay_complete", boundary)
                yield f"id: {event.cursor}\ndata: {event.model_dump_json()}\n\n"
                if replayed and event.project_id in folders:
                    if event.kind in _PLAN_JOB_EVENTS:
                        changed_plans.add(event.project_id)
                    else:
                        rechecks.add(event.project_id, event.request_id, event.kind, Cursor(cursor.instance, event.cursor))
            cursor = Cursor(cursor.instance, page.cursor)
            if not replayed and cursor.position >= boundary:
                replayed = True
                yield _watermark_event("replay_complete", boundary)
            if not page.events:
                yield _watermark_event("heartbeat", cursor.position)
            if remote is not None and replayed and remote.version != last_remote_version:
                last_remote_version = remote.version
                yield f'event: machines_changed\ndata: {{"version":{last_remote_version}}}\n\n'
                changed_plans.update(observed)
            if remote is not None and replayed and projects:
                for source in await run_in_threadpool(remote.venue_cursors):
                    key = (source.session_id, source.stream_id)
                    position = venue_positions.get(key, 0)
                    if position == source.cursor:
                        continue
                    history = await run_in_threadpool(
                        remote.venue_history, StudioVenueStream(session_id=source.session_id, stream_id=source.stream_id),
                        after=position, through=source.cursor, projects=projects,
                    )
                    venue_positions[key] = history.cursor
                    for event in history.events:
                        yield f"event: venue_event\ndata: {event.model_dump_json()}\n\n"
                        if event.project_id in folders:
                            if event.kind in _PLAN_JOB_EVENTS:
                                changed_plans.add(event.project_id)
                            else:
                                rechecks.add(event.project_id, event.request_id, event.kind, None)
            if rechecks.runs:
                await run_in_threadpool(rechecks.run, request.app.state.project_plan)
            for changed in sorted(changed_plans.union(resync())):
                yield _plan_changed_event(changed)

    async def folder_frames(
        watch: ProjectRevisionWatch, compiled_steps: Callable[[], list[PlanStepEvent]], stepped: asyncio.Event,
    ) -> AsyncIterator[str]:
        ready = False
        while True:
            changes = await run_in_threadpool(watch.changed)
            for revision in changes.revisions:
                yield f"event: project_revision\ndata: {revision.model_dump_json()}\n\n"
                observed.add(revision.project_id)
            # The window reads its plan again, and that read states why the folder cannot be read.
            for folder in changes.unreadable:
                yield _plan_changed_event(folder)
            if not ready:
                ready = True
                yield "event: folders_ready\ndata: {}\n\n"
            for changed in resync():
                yield _plan_changed_event(changed)
            deadline = monotonic() + _FOLDER_OBSERVATION_INTERVAL
            while True:
                for compiled in compiled_steps():
                    yield plan_step_event(compiled)
                try:
                    await asyncio.wait_for(stepped.wait(), max(0, deadline - monotonic()))
                except TimeoutError:
                    break
                stepped.clear()

    async def stream() -> AsyncIterator[str]:
        sources: list[AsyncIterator[str]] = [job_frames()] if follows_jobs else []
        if not folders:
            async for chunk in _merged(sources):
                yield chunk
            return
        loop = asyncio.get_running_loop()
        stepped = asyncio.Event()
        watch = ProjectRevisionWatch(request.app.state.project_folders, folders)
        with request.app.state.project_folders.step_events.subscribed(
            folders, lambda: loop.call_soon_threadsafe(stepped.set),
        ) as compiled_steps:
            async for chunk in _merged([*sources, folder_frames(watch, compiled_steps, stepped)]):
                yield chunk

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


async def _merged(sources: list[AsyncIterator[str]]) -> AsyncIterator[str]:
    """The chunks of every source as each yields them, until the first source ends."""
    queue: asyncio.Queue[str | _Ended | BaseException] = asyncio.Queue(maxsize=1)

    async def pump(source: AsyncIterator[str]) -> None:
        try:
            async for chunk in source:
                await queue.put(chunk)
        except Exception as error:
            await queue.put(error)
        else:
            await queue.put(_ENDED)

    pumps = [asyncio.create_task(pump(source)) for source in sources]
    try:
        while not isinstance(chunk := await queue.get(), _Ended):
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk
    finally:
        for task in pumps:
            task.cancel()


class _Ended:
    pass


_ENDED = _Ended()


def _plan_changed_event(project_id: str) -> str:
    return f"event: project_plan_changed\ndata: {StudioProjectPlanChanged(project_id=project_id).model_dump_json()}\n\n"


def plan_step_event(event: PlanStepEvent) -> str:
    match event:
        case StudioPlanStepCompiled():
            kind = "plan_step"
        case StudioPlanStepChecked():
            kind = "plan_step_checked"
        case StudioPlanCheckFailed():
            kind = "plan_check_failed"
    return f"event: {kind}\ndata: {sent_json(event)}\n\n"


def _watermark_event(kind: str, cursor: int) -> str:
    return f"id: {cursor}\nevent: {kind}\ndata: {StudioEventWatermark(cursor=cursor).model_dump_json()}\n\n"
