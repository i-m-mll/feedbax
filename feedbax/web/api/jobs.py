"""HTTP projection of the shared job service."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

import orjson

from fastapi import APIRouter, BackgroundTasks, Header, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import State

from feedbax.contracts.base import sent_json
from feedbax.feeds import Cursor, ReadAgain
from feedbax.contracts.dataset import DatasetDescriptor
from feedbax.contracts.execution_target import ExecutionTargets, LOCAL_TARGET_ID, RunMemory, RunMemoryChange
from feedbax.contracts.request_refs import RequestKind
from feedbax.contracts.jobs import (
    MAX_TRAIN_METRIC_INTERVALS,
    StudioActivityAfter,
    StudioActivityJob,
    StudioActivityRuns,
    StudioEvaluationObjectiveSeries,
    StudioEventWatermark,
    StudioMachinesChanged,
    StudioJobLog,
    StudioJobResumeRequest,
    StudioJobSnapshot,
    StudioJobStopItem,
    StudioRunsDismissed,
    StudioJobStopRequest,
    StudioSubmissionActor,
    StudioJobSubmission,
    StudioTrainMetricHistory,
    StudioRunFrame,
    StudioLocalSession,
    StudioRemoteSession,
    StudioMachineApproval,
    StudioMachineApprovalReceipt,
    StudioMachineQuote,
    StudioSavedEvaluationRead,
    StudioSavedEvaluationReplayRequest,
    StudioSavedMachineQuoteRequest,
    StudioSavedTrainKey,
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
    StudioRunEvents,
)
from feedbax.contracts.project import Sha256
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.studio_analyze import MAX_OPERATION_DATASET_PAGE, StudioOperationDatasetPage
from feedbax.contracts.studio_project import StudioProjectDocumentsChanged, StudioProjectReadAgain
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.studio_figure import StudioFigureMean
from feedbax.contracts.trial_clock import StudioSavedFigureMeanRequest
from feedbax.contracts.trial_record import StudioTrialReplayResponse
from feedbax.host import logs
from feedbax.host.client import HostClient
from feedbax.host.protocol import StopMode
from feedbax.contracts.refusal import (
    MachineApprovalUnavailable, MachineQuoteUnapproved, Place, PlanHasNoRun, Refused,
    StoreRefused,
)
from feedbax.jobs import JobService, stream_events
from feedbax.web.api.projects import _project_response
from feedbax.web.reads import StudioRoute, read
from feedbax.web.services.job_activity import HostEvent, JobActivity, studio_cursor
from feedbax.web.services.plan_step_events import PlanStepEvent
from feedbax.web.services.project_plan import (
    MACHINES, VenuesMoved, admit_run_selection, saved_step_guards,
)
from feedbax.web.services.remote_runs import ProjectRemoteRuns
from feedbax.web.services.result_keeping import ResultKeeping, kept_results
from feedbax.web.services.side_runs import SideRuns
from feedbax.contracts.result_keeping import (
    StudioKeptRemoved, StudioRemoveKeptRequest, StudioResultHoldRequest, StudioResultKeepEdit,
    StudioResultKeepHeldRequest, StudioResultKeepRequest,
    StudioResultRecomputed, StudioResultRecomputeRequest, StudioResultsKept, StudioRunOutputs, StudioRunOutputsRequest,
    StudioPlannedOutputs, StudioPlannedOutputsRequest,
)
from feedbax.contracts.store_collection import (
    StudioCollectionApplied, StudioCollectionApply, StudioCollectionPlan, StudioRemovalRestored, StudioStoreFiles,
    StudioTrashEmptied,
)
from feedbax.contracts.side_run import (
    StudioSideRunLaunch, StudioSideRunLaunched, StudioSideRunPromoted, StudioSideRunRerun,
    StudioSideRuns,
)


if TYPE_CHECKING:
    from feedbax.contracts.project_io import TextProject
    from feedbax.persistence.liveness import Removal
    from feedbax.web.services.store_collection import StoreCollection


router = APIRouter(prefix="/api", tags=["jobs"], route_class=StudioRoute)
MAX_JOB_LOG_WAIT = 30.0
"""The longest a log read waits for the log to grow, in seconds; each waiting read holds a request thread."""
_JOURNAL_WAIT = 5.0
def _jobs(request: Request) -> JobService:
    return request.app.state.job_service


def _activity(request: Request) -> JobActivity:
    return request.app.state.job_activity




class _Sent(Response):
    """A contract record serialized as its events are (`sent_json`), so a field is spelled one way in both."""

    media_type = "application/json"

    def render(self, content: BaseModel) -> bytes:
        return sent_json(content).encode()


type _HeldParts = Annotated[str | None, Query(pattern=r"^[0-9]+(,[0-9]+)*$")]
"""The numbers of the parts the reader holds (``StudioPlanStepPart.part``), which it is sent what differs from."""


def _held(parts: str | None) -> frozenset[int]:
    return frozenset(map(int, parts.split(","))) if parts is not None else frozenset()


@router.get("/projects/{project_id}/train-runs", response_model=StudioSavedTrainRuns)
@read
def saved_train_runs(
    project_id: ProjectName, revision: Sha256, request: Request, response: Response, held: _HeldParts = None,
    start: bool = True, automatic: bool = True,
) -> _Sent:
    """At once, each step's latest checked statuses and the others pending; starts a check whose steps arrive as
    ``plan_step_checked`` events, unless one has been and ``start`` is false. With ``automatic`` false, that check
    starts no automatic run, unless another window has asked for them."""
    return _Sent(_project_response(response, lambda: request.app.state.project_plan.check(
        project_id, revision=revision, held=_held(held), start=start, automatic=automatic,
    )), headers=dict(response.headers))


@router.get("/projects/{project_id}/jobs/{job_id}/stopped-checkpoint")
@read
def stopped_checkpoint(
    project_id: ProjectName, job_id: str, revision: Sha256, request: Request, response: Response,
) -> StudioStoppedCheckpoint:
    return _project_response(response, lambda: request.app.state.project_plan.stopped_checkpoint(
        project_id, revision=revision, job_id=job_id,
    ))


@router.get("/projects/{project_id}/plan-structure", response_model=StudioPlanStructure)
@read
def plan_structure(
    project_id: ProjectName, revision: Sha256, request: Request, response: Response, held: _HeldParts = None,
) -> _Sent:
    return _Sent(_project_response(
        response, lambda: request.app.state.project_plan.structure(project_id, revision=revision, held=_held(held)),
    ), headers=dict(response.headers))


@router.get("/projects/{project_id}/plan-step", response_model_exclude_unset=True)
@read
def plan_step(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, request: Request, response: Response,
) -> StudioPlanStepCompiled:
    return _project_response(response, lambda: request.app.state.project_plan.step_structure(
        project_id, revision=revision, variant=variant, step=step,
    ))


@router.get("/projects/{project_id}/run-followed", response_model_exclude_unset=True)
@read
def run_followed(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, row: str, request: Request, response: Response,
) -> StudioRunFollowed:
    """What one run follows, read when a followed field is shown."""
    return _project_response(response, lambda: request.app.state.project_plan.run_followed(
        project_id, revision=revision, variant=variant, step=step, row=row,
    ))


@router.get("/projects/{project_id}/step-runs", response_model=StudioSavedTrainRuns)
@read
def step_runs(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, request: Request, response: Response,
) -> _Sent:
    """One step's checked runs, read now; starts no check."""
    return _Sent(_project_response(response, lambda: request.app.state.project_plan.step_runs(
        project_id, revision=revision, variant=variant, step=step,
    )), headers=dict(response.headers))


@router.get("/projects/{project_id}/step-trials")
@read
def step_trials(
    project_id: ProjectName, revision: Sha256, variant: str, step: str, request: Request, response: Response,
    row: Annotated[list[str], Query()] = [],
) -> StudioStepTrials:
    """A step's trials, and those recorded by the results a window shows of its runs ``row``."""
    return _project_response(response, lambda: request.app.state.project_plan.step_trials(
        project_id, revision=revision, variant=variant, step=step, rows=row,
    ))


@router.post("/projects/{project_id}/run-details")
@read
def run_details(
    project_id: ProjectName, body: StudioRunDetailsRead, request: Request, response: Response,
) -> StudioRunDetails:
    """The detail of the saved results of the runs a window shows."""
    return _project_response(response, lambda: request.app.state.project_plan.run_details(
        project_id, revision=body.revision, keys=[RunKey(key.variant, key.step, key.row) for key in body.keys],
    ))


@router.post("/projects/{project_id}/train-runs", status_code=202)
def run_saved_train(
    project_id: ProjectName, body: StudioSavedTrainRunRequest, request: Request, response: Response,
    background: BackgroundTasks,
) -> StudioJobSubmission:
    if body.target != LOCAL_TARGET_ID:
        raise Refused(MachineQuoteUnapproved())
    folders = request.app.state.project_folders

    def admit() -> StudioJobSubmission:
        ran = [RunKey(key.variant, key.step, key.row) for key in body.run_keys]
        reviewed = request.app.state.project_plan.read(
            project_id, revision=body.revision, steps={(key.variant, key.step) for key in ran},
        )
        return admit_run_selection(
            reviewed, ran, folders, _jobs(request), token=body.token,
            long_run=request.app.state.long_run_threshold(), named=ran,
            confirmed={RunKey(key.variant, key.step, key.row) for key in body.confirmed},
            again=ran if body.again else (), until=body.until,
        )

    submission = _project_response(response, admit)
    _activity(request).advance()
    background.add_task(_jobs(request).warm)
    return submission


def _side_run_response[Result](response: Response, request: Request, operation: Callable[[SideRuns], Result]) -> Result:
    return _project_response(response, lambda: operation(request.app.state.side_runs))


@router.get("/projects/{project_id}/side-runs", response_model_exclude_unset=True)
@read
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
    project_id: ProjectName, side_run: str, request: Request, response: Response, revision: Sha256 | None = None,
) -> StudioSideRunPromoted:
    """``revision`` is the one the window holds, which the copy's save must follow."""
    return _side_run_response(response, request, lambda runs: runs.promote(project_id, side_run, revision=revision))


@router.delete("/projects/{project_id}/side-runs/{side_run}", status_code=204)
def dismiss_side_run(project_id: ProjectName, side_run: str, request: Request, response: Response) -> None:
    _side_run_response(response, request, lambda runs: runs.dismiss(project_id, side_run))


def _keeping_response[Result](
    response: Response, request: Request, operation: Callable[[ResultKeeping], Result],
) -> Result:
    return _project_response(response, lambda: operation(request.app.state.result_keeping))


@router.post("/projects/{project_id}/result-keeping/edit")
@read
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


@router.post("/projects/{project_id}/result-keeping/planned-outputs")
@read
def result_planned_outputs(
    project_id: ProjectName, body: StudioPlannedOutputsRequest, request: Request, response: Response,
) -> StudioPlannedOutputs:
    """The outputs an Evaluate step's runs can make: each one's expected size and whether it is kept."""
    return StudioPlannedOutputs(outputs=_keeping_response(response, request, lambda keeping: keeping.planned_outputs(
        project_id, body.revision, body.variant, body.step,
    )))


@router.post("/projects/{project_id}/result-keeping/outputs")
@read
def result_outputs(
    project_id: ProjectName, body: StudioRunOutputsRequest, request: Request, response: Response,
) -> StudioRunOutputs:
    """The outputs of a run's current result: each one's recorded size, whether the Store keeps it or the Host holds
    it, and the steps that read it."""
    run = RunKey(body.key.variant, body.key.step, body.key.row)

    def read(keeping: ResultKeeping) -> StudioRunOutputs:
        _, found = keeping.outputs(project_id, (run,))
        if not found:
            raise Refused(PlanHasNoRun(at=Place(variant=run.variant, step=run.step, row=run.row)))
        (result,) = found
        return StudioRunOutputs(request_id=result.request, outputs=list(result.outputs))

    return _keeping_response(response, request, read)


@router.post("/projects/{project_id}/result-keeping/holds", status_code=204)
def result_hold(project_id: ProjectName, body: StudioResultHoldRequest, request: Request, response: Response) -> None:
    """Renew a viewer's hold on outputs whose values a window shows."""
    _keeping_response(response, request, lambda keeping: keeping.hold(project_id, body.request_ids))


def _collection[Result](
    response: Response, request: Request, project_id: str,
    operation: Callable[[StoreCollection, TextProject], Result],
) -> Result:
    """``operation`` on the project's Store as its files are now; what the Store refuses, as `feedbax store` words it."""
    from feedbax.persistence.retirement import RetirementRefused

    def run() -> Result:
        text = request.app.state.project_folders.read_authored_snapshot(project_id, revision=None, exact=True)
        try:
            return operation(request.app.state.store_collection, text)
        except (RetirementRefused, ValueError) as refused:
            raise Refused(StoreRefused(detail=str(refused))) from None

    return _project_response(response, run)


def _files(removals: Iterable[Removal]) -> StudioStoreFiles:
    sizes = [removal.size for removal in removals]
    return StudioStoreFiles(count=len(sizes), size_bytes=sum(sizes))


@router.get("/projects/{project_id}/store/collection")
def store_collection_plan(project_id: ProjectName, request: Request, response: Response) -> StudioCollectionPlan:
    """What Remove Past Results removes: the collection plan of the project's Store at its own periods, which the Store
    keeps."""
    plan = _collection(response, request, project_id, lambda collection, text: collection.plan(text))
    return StudioCollectionPlan(
        plan=plan.id,
        results=StudioStoreFiles(count=len(plan.due), size_bytes=sum(item.size for item in plan.due)),
        objects=StudioStoreFiles(
            count=len(plan.unreferenced), size_bytes=sum(ref.size_bytes for ref in plan.unreferenced),
        ),
        leftovers=StudioStoreFiles(count=len(plan.leftovers), size_bytes=sum(item.size for item in plan.leftovers)),
        emptied=_files(plan.emptied),
    )


@router.post("/projects/{project_id}/store/collection")
def store_collection_apply(
    project_id: ProjectName, body: StudioCollectionApply, request: Request, response: Response,
) -> StudioCollectionApplied:
    """Remove Past Results: remove what the plan ``body.plan`` lists and is still removable into the trash, and empty
    the removals it lists."""
    applied = _collection(response, request, project_id, lambda collection, text: collection.apply(text, body.plan))
    return StudioCollectionApplied(
        record=None if applied.record is None else applied.record.id, emptied=len(applied.emptied),
    )


@router.post("/projects/{project_id}/store/trash/restore")
def store_restore(project_id: ProjectName, request: Request, response: Response) -> StudioRemovalRestored:
    """Restore: put back the newest removal the trash holds."""
    restored = _collection(response, request, project_id, lambda collection, text: collection.restore(text, None))
    return StudioRemovalRestored(record=restored.record)


@router.post("/projects/{project_id}/store/trash/empty")
def store_empty_trash(project_id: ProjectName, request: Request, response: Response) -> StudioTrashEmptied:
    """Empty Trash: delete everything the trash holds."""
    emptied = _collection(response, request, project_id, lambda collection, text: collection.empty(text))
    return StudioTrashEmptied(emptied=_files(emptied))


def _remote_runs(request: Request) -> ProjectRemoteRuns:
    remote = request.app.state.remote_runs
    if remote is None:
        raise Refused(MachineApprovalUnavailable())
    return remote


@router.post("/projects/{project_id}/train-runs/quote")
def quote_saved_run(
    project_id: ProjectName, body: StudioSavedMachineQuoteRequest, request: Request, response: Response,
) -> StudioMachineQuote:
    remote = _remote_runs(request)

    def quote() -> StudioMachineQuote:
        reviewed = request.app.state.project_plan.read(
            project_id, revision=body.revision, steps={(key.variant, key.step) for key in body.run_keys},
        )
        return remote.quote(reviewed, body, _jobs(request))

    return _project_response(response, quote)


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
    fresh = _project_response(
        response, lambda: remote.approve(request.app.state.project_folders, project_id, body.quote),
    )
    result = StudioMachineApprovalReceipt(session_id=body.quote)
    if fresh:
        return _ApprovalResponse(result, response.headers, lambda: remote.acknowledge_opening(body.quote))
    return result


@router.post("/projects/{project_id}/evaluate-replay")
@read
def saved_evaluation_replay(
    project_id: ProjectName, body: StudioSavedEvaluationReplayRequest, request: Request, response: Response,
) -> StudioTrialReplayResponse:
    return _project_response(
        response, lambda: request.app.state.project_plan.evaluation_replay(project_id, body),
    )


@router.get("/projects/{project_id}/light-results/{revision}/{job_id}/{role}/{member:path}")
@read
def saved_light_product(
    project_id: ProjectName, revision: Sha256, job_id: str, role: str, member: str, request: Request,
) -> Response:
    response = Response()
    product = _project_response(response, lambda: request.app.state.project_plan.light_product(
        project_id, revision, job_id, role, member,
    ))
    headers = {"Cache-Control": response.headers["cache-control"], "X-Content-Type-Options": "nosniff"}
    if product.content_security_policy is not None:
        headers["Content-Security-Policy"] = product.content_security_policy
        headers["X-Frame-Options"] = "SAMEORIGIN"
    return Response(product.content, media_type=product.media_type, headers=headers)


@router.get("/projects/{project_id}/operation-products/{revision}/{job_id}/{role}", response_model_exclude_none=True)
@read
def saved_operation_dataset(
    project_id: ProjectName, revision: Sha256, job_id: str, role: str, request: Request, response: Response,
) -> DatasetDescriptor:
    return _project_response(response, lambda: request.app.state.project_plan.operation_dataset(
        project_id, revision, job_id, role,
    ))


@router.get("/projects/{project_id}/operation-products/{revision}/{job_id}/{role}/values")
@read
def saved_operation_dataset_page(
    project_id: ProjectName, revision: Sha256, job_id: str, role: str, request: Request, response: Response,
    field: Annotated[str, Query(min_length=1)], offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_OPERATION_DATASET_PAGE)] = 128,
) -> StudioOperationDatasetPage:
    return _project_response(response, lambda: request.app.state.project_plan.operation_dataset_page(
        project_id, revision, job_id, role, field=field, offset=offset, limit=limit,
    ))


@router.post("/projects/{project_id}/figures/mean", response_model=StudioFigureMean)
def saved_figure_mean(
    project_id: ProjectName, body: StudioSavedFigureMeanRequest, request: Request, response: Response,
) -> Response:
    product = _project_response(response, lambda: request.app.state.project_plan.figure_mean(project_id, body))
    return Response(
        product.content, media_type=product.media_type,
        headers={"Cache-Control": response.headers["cache-control"], "X-Content-Type-Options": "nosniff"},
    )


@router.post("/projects/{project_id}/evaluate-objective")
@read
def saved_evaluation_objective(
    project_id: ProjectName, body: StudioSavedEvaluationRead, request: Request, response: Response,
) -> StudioEvaluationObjectiveSeries:
    return _project_response(
        response, lambda: request.app.state.project_plan.evaluation_objective(project_id, body),
    )


@router.get("/jobs")
@read
def list_jobs(request: Request, project: str | None = None, machines: bool = False) -> StudioJobSnapshot:
    """What Activity lists of this Mac, of ``project`` or of every project: the jobs that have not ended and the
    newest ended ones not yet seen, with where a read of more continues; and with ``machines`` that of the machines,
    which a window asks for only while it shows them."""
    snapshot = _activity(request).snapshot(project=project)
    remote = request.app.state.remote_runs if machines else None
    return remote.snapshot(snapshot, project=project) if remote is not None else snapshot


@router.get("/jobs/more")
@read
def more_jobs(
    request: Request, ended_at_ms: int, position: int, project: str | None = None, machines: bool = False,
) -> StudioActivityRuns:
    """More of the ended runs not yet seen of this Mac, older than the run that ended at ``ended_at_ms`` in
    ``position``, as a window reads them when it shows them."""
    runs = _activity(request).more(project=project, after=StudioActivityAfter(ended_at_ms=ended_at_ms, position=position))
    remote = request.app.state.remote_runs if machines else None
    return runs.model_copy(update={"jobs": remote.listed(runs.jobs)}) if remote is not None and runs.jobs else runs


@router.get("/jobs/{job_id}/attempts")
@read
def job_attempts(job_id: str, request: Request) -> list[StudioActivityJob]:
    """The run ``job_id`` and the attempts it continues, oldest first, as its inspector shows them."""
    return _jobs(request).attempts(job_id)


def _on_machine(request: Request, job_id: str) -> bool:
    """Whether ``job_id`` is not a job of this Mac's Host, so a machine may have run it."""
    return request.app.state.remote_runs is not None and not _jobs(request).host.jobs(job_id=job_id)


@router.get("/jobs/{job_id}/training-metrics", response_model=StudioTrainMetricHistory)
@read
def train_metric_history(
    job_id: str,
    project: Annotated[str, Query(min_length=1)],
    intervals: Annotated[int, Query(ge=1, le=MAX_TRAIN_METRIC_INTERVALS)],
    request: Request,
    response: Response,
) -> Response:
    store = _project_response(response, lambda: request.app.state.project_folders.read_authored_snapshot(
        project, revision=None,
    ).store_path)
    history = _jobs(request).read_train_metric_history(store=store, job_id=job_id, intervals=intervals)
    return Response(orjson.dumps(history, option=orjson.OPT_SERIALIZE_NUMPY), media_type="application/json")


def _machine_attempt(host: HostClient, job_id: str) -> str | None:
    """The attempt that `job_id` is or continues, back through this Host's rows, that has no row here, so a machine
    may have run it; None when the lineage ends at a row of this Host."""
    attempt = job_id
    while rows := host.jobs(job_id=attempt):
        if (attempt := rows[0]["continues"]) is None:
            return None
    return attempt


@router.get("/jobs/{job_id}/frame", response_model=StudioRunFrame)
@read
def job_frame(job_id: str, request: Request) -> Response:
    """The latest frame of a job: its own or its lineage's, from this Mac's Host; with none, that of the attempt a
    machine ran that it continues, as last observed there."""
    host = _jobs(request).host
    remote = request.app.state.remote_runs
    frame = host.job_frame(job_id)
    if frame is None and remote is not None and (attempt := _machine_attempt(host, job_id)) is not None:
        frame = remote.venue_frame(attempt)
    return Response(orjson.dumps({"frame": frame}), media_type="application/json")


@router.get("/jobs/{job_id}/log", response_model=StudioJobLog)
@read
def job_log(
    job_id: str,
    request: Request,
    start: Annotated[int | None, Query(ge=0)] = None,
    limit: Annotated[int, Query(ge=1, le=logs.LIMIT)] = logs.LIMIT,
    wait: Annotated[float, Query(ge=0, le=MAX_JOB_LOG_WAIT)] = 0,
) -> Response:
    """At most `limit` bytes of a job's log: its last lines, or with `start` those after it, waiting up to `wait`
    seconds for them. A job a machine ran is answered from its log as kept here, a job of this Mac by its Host."""
    part = (
        request.app.state.remote_runs.venue_log(job_id, start=start, limit=limit, wait=wait)
        if _on_machine(request, job_id) else None
    )
    if part is None:
        part = _jobs(request).host.job_log(job_id, start=start, limit=limit, wait=wait)
    return Response(orjson.dumps(part), media_type="application/json")


@router.post("/jobs/warm", status_code=202)
def warm_workers(request: Request, background: BackgroundTasks) -> None:
    background.add_task(_jobs(request).warm)


@router.post("/jobs/stop", status_code=202)
def stop_jobs(body: StudioJobStopRequest, request: Request) -> list[StudioJobStopItem]:
    return stopped_jobs(request.app.state, body.job_ids, body.mode)


def stopped_jobs(state: State, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
    """Stop ``job_ids`` in ``mode``: on the machine that runs each of a machine's, else on this Mac."""
    remote = state.remote_runs
    stopped = (
        remote.stop(state.job_service, job_ids, mode) if remote is not None
        else state.job_service.stop(job_ids, mode)
    )
    state.job_activity.advance()
    return stopped


@router.post("/projects/{project_id}/jobs/{job_id}/resume", status_code=202)
def resume_job(project_id: ProjectName, job_id: str, body: StudioJobResumeRequest, request: Request) -> StudioActivityJob:
    remote = request.app.state.remote_runs
    folders = request.app.state.project_folders
    key = RunKey(body.run.variant, body.run.step, body.run.row)
    run = request.app.state.side_runs.resumed_run(project_id, key, job_id)
    guards = saved_step_guards(folders)(run.project, key.step)
    resumed = (
        remote.resume(_jobs(request), run, job_id, body.token, until=body.until, guards=guards) if remote is not None
        else _jobs(request).resume(run, job_id, body.token, until=body.until, guards=guards)
    )
    _activity(request).advance()
    return resumed


def dismissed_job(state: State, job_id: str) -> StudioActivityJob:
    """The finished job ``job_id``, marked seen, which lets go of the past results only it holds."""
    remote = state.remote_runs
    seen = remote.acknowledge(state.job_service, job_id) if remote is not None else state.job_service.acknowledge(job_id)
    state.job_activity.put(seen)
    return seen


def dismissed_opening(state: State, project_id: str, key: RunKey) -> None:
    """Dismiss on a run whose machine opening failed: its row of that opening ends."""
    remote = state.remote_runs
    if remote is None:
        raise Refused(MachineApprovalUnavailable())
    folders = state.project_folders
    store = folders.read_authored_snapshot(project_id, revision=None).store_path
    remote.dismiss_opening(folders.project_id(project_id), store, key)


@router.post("/projects/{project_id}/runs/dismiss", status_code=204)
def dismiss_run(project_id: ProjectName, body: StudioSavedTrainKey, request: Request, response: Response) -> None:
    _project_response(response, lambda: dismissed_opening(
        request.app.state, project_id, RunKey(body.variant, body.step, body.row),
    ))


@router.post("/jobs/{job_id}/seen")
def acknowledge_job(job_id: str, request: Request) -> StudioActivityJob:
    return dismissed_job(request.app.state, job_id)


def dismissed_all(state: State, project: str | None) -> StudioRunsDismissed:
    """Dismiss All Runs: every ended run of ``project``, or of every project, not yet seen, this Mac's and the
    machines', marked seen."""
    job_ids = state.job_service.see_all(project)
    remote = state.remote_runs
    if remote is not None:
        listed = StudioJobSnapshot(jobs=[], unreadable=[], cursor=studio_cursor(state.journal.cursor), sessions=[])
        for job in remote.snapshot(listed, project=project).jobs:
            if job.ended_at_ms is not None and not job.seen and remote.acknowledge(state.job_service, job.job_id):
                job_ids.append(job.job_id)
    state.job_activity.advance()
    return StudioRunsDismissed(job_ids=job_ids)


@router.post("/jobs/dismiss-all")
def dismiss_all_jobs(request: Request, project: str | None = None) -> StudioRunsDismissed:
    return dismissed_all(request.app.state, project)


@router.get("/sessions")
def list_sessions(request: Request) -> list[StudioLocalSession | StudioRemoteSession]:
    remote = request.app.state.remote_runs
    local = StudioJobSnapshot(
        jobs=[], unreadable=[], cursor=studio_cursor(request.app.state.journal.cursor), sessions=[StudioLocalSession()],
    )
    return remote.snapshot(local).sessions if remote is not None else local.sessions


@router.post("/sessions/{session_id}/close", status_code=204)
def close_session(session_id: UUID, request: Request) -> None:
    _remote_runs(request).close(session_id)


@router.put("/machine-spending", status_code=204)
def change_machine_spending(body: StudioSpendingChange, request: Request) -> None:
    """Change how machine spending is approved; the owner confirms with Touch ID."""
    _remote_runs(request).change_spending(body)


@router.post("/runpod-account/email-code")
def send_runpod_email_code(body: RunPodEmailCode, request: Request) -> RunPodEmailCodeSent | RunPodAccountProblem:
    """Ask RunPod to email a sign-in code; the code is then checked as the ``email_code`` method."""
    return _remote_runs(request).send_runpod_email_code(body)


@router.post("/runpod-account/check")
def check_runpod_account(
    body: RunPodConnectMethod, request: Request,
) -> RunPodAccountCandidate | RunPodAccountProblem:
    """Read the RunPod account a connect method reaches; nothing is kept until it is connected."""
    return _remote_runs(request).check_runpod_account(body)


@router.post("/runpod-account/connect")
def connect_runpod_account(body: RunPodAccountConnect, request: Request) -> RunPodAccountOutcome:
    return _remote_runs(request).connect_runpod_account(body.candidate)


@router.post("/runpod-account/disconnect")
def disconnect_runpod_account(request: Request) -> RunPodAccountOutcome:
    return _remote_runs(request).disconnect_runpod_account()


@router.get("/runpod-machines/offers")
def runpod_machine_offers(request: Request) -> RunPodMachineOffers | RunPodNoAccount:
    """The GPU types RunPod offers for a machine on the release's CUDA version or newer, read from RunPod now."""
    return _remote_runs(request).runpod_machine_offers()


@router.post("/runpod-machines")
def add_runpod_machine(body: RunPodMachine, request: Request) -> RunPodMachineAdded:
    return _remote_runs(request).add_runpod_machine(body)


@router.get("/orchestration/targets")
def list_targets(
    request: Request, kind: Annotated[list[RequestKind] | None, Query()] = None,
) -> ExecutionTargets:
    jobs = _jobs(request)
    if request.app.state.remote_runs is not None:
        catalog = _remote_runs(request).catalog(kind or ())
    else:
        catalog = jobs.targets.catalog(kinds=kind or (), session_submission=False)
    runtime = jobs.host.runtime_inventory()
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
    return RunMemory.model_validate(_jobs(request).host.memory())


@router.put("/run-memory")
def change_run_memory(body: RunMemoryChange, request: Request) -> RunMemory:
    return RunMemory.model_validate(
        _jobs(request).host.memory(limit=body.limit, default=body.limit is None),
    )


@router.get("/jobs/{job_id}/events")
@read
def run_events(job_id: str, request: Request) -> StudioRunEvents:
    """One run's events. A job a machine ran is answered from its events as kept here, a job of this Mac by its Host."""
    cursor = request.app.state.journal.cursor
    if _on_machine(request, job_id) and (events := request.app.state.remote_runs.venue_run_events(job_id)) is not None:
        return StudioRunEvents(cursor=studio_cursor(cursor), events=events)
    return _activity(request).run_events(job_id)


def _stream_cursor(text: str | None) -> Cursor | None:
    """The backend cursor a frame id or ``after`` names, written ``<instance>:<position>``; None for none or another
    form, which the journal answers ``ReadAgain``."""
    instance, _, position = (text or "").rpartition(":")
    return Cursor(instance, int(position)) if instance and position.isdigit() else None


def _frame_id(cursor: Cursor) -> str:
    return f"{cursor.instance}:{cursor.position}"


@router.get(
    "/events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def job_events(
    request: Request,
    after: str | None = None,
    project: Annotated[list[str] | None, Query()] = None,
    last_event_id: Annotated[str | None, Header()] = None,
    machine: bool = False,
    machines: bool = False,
    folder: Annotated[list[ProjectName] | None, Query()] = None,
) -> StreamingResponse:
    """The backend's journal after ``after`` (or the browser's ``Last-Event-ID``), one frame per append with the
    backend's cursor as its id, with no end: job events of the named projects (and every Activity row on a machine
    stream), and the steps and authored files of the named
    folders. With ``machines``, which a window asks for only while it shows what reads the machines, the stream follows
    their state while it lasts: a ``machines_changed`` frame for each move, and the named projects' events of each venue. A cursor the journal cannot answer from gets
    one ``read_again`` frame and the stream ends; the window reads again and opens at that read's cursor.

    A connection that names only folders sends no job events.
    """
    remote = request.app.state.remote_runs if machines else None
    journal = request.app.state.journal
    projects = tuple(dict.fromkeys(project or ()))
    folders = tuple(dict.fromkeys(folder or ()))
    follows_jobs = bool(projects) or machine or not folders
    start = _stream_cursor(last_event_id if last_event_id is not None else after)

    async def journal_frames() -> AsyncIterator[str]:
        with ExitStack() as held:
            held.enter_context(request.app.state.project_uses.held(folders))
            moved = asyncio.Event()
            machines_cursor = remote.journal.cursor if remote is not None else None
            if remote is not None:
                loop = asyncio.get_running_loop()
                held.enter_context(remote.journal.subscribed(lambda: loop.call_soon_threadsafe(moved.set)))
                held.enter_context(remote.shown())
            cursor = start
            wait = 0.0
            appends: asyncio.Future | None = None
            waiting: asyncio.Future | None = None
            try:
                while True:
                    if appends is None:
                        appends = asyncio.ensure_future(run_in_threadpool(journal.appends, cursor, wait))
                    waiting = asyncio.ensure_future(moved.wait())
                    await asyncio.wait((appends, waiting), return_when=asyncio.FIRST_COMPLETED)
                    waiting.cancel()
                    if moved.is_set() and remote is not None:
                        moved.clear()
                        followed = remote.journal.appends(machines_cursor, 0)
                        if isinstance(followed, ReadAgain):
                            watermark = StudioEventWatermark(cursor=studio_cursor(cursor or journal.cursor))
                            yield f"event: read_again\ndata: {sent_json(watermark)}\n\n"
                            return
                        machines_cursor = followed.cursor
                        version = remote.followed_version
                        if version is not None and any(MACHINES in append.names for append in followed.appends):
                            changed = StudioMachinesChanged(version=version)
                            yield f"event: machines_changed\ndata: {sent_json(changed)}\n\n"
                        for append in followed.appends if projects else ():
                            for value in append.values.values():
                                if not isinstance(value, VenuesMoved):
                                    continue
                                for stream, position, through in value.ranges():
                                    while position < through:
                                        history = await run_in_threadpool(
                                            remote.venue_history, stream, after=position, through=through,
                                            projects=projects,
                                        )
                                        position = history.cursor
                                        for event in history.events:
                                            yield f"event: venue_event\ndata: {sent_json(event)}\n\n"
                    if not appends.done():
                        continue
                    answer = appends.result()
                    appends = None
                    if isinstance(answer, ReadAgain):
                        watermark = StudioEventWatermark(cursor=studio_cursor(answer.cursor))
                        yield f"event: read_again\ndata: {sent_json(watermark)}\n\n"
                        return
                    wait = _JOURNAL_WAIT
                    sent = cursor
                    for append in answer.appends:
                        for value in append.values.values():
                            if isinstance(value, HostEvent):
                                if not follows_jobs:
                                    continue
                                for event in stream_events((value.entry,), projects=projects, machine=machine):
                                    yield f"id: {_frame_id(append.cursor)}\ndata: {sent_json(event)}\n\n"
                                    sent = append.cursor
                            elif isinstance(value, StudioProjectDocumentsChanged | StudioProjectReadAgain):
                                if value.project_id in folders:
                                    yield folder_event(value, append.cursor)
                                    sent = append.cursor
                            elif value.project_id in folders:
                                yield plan_step_event(value, append.cursor)
                                sent = append.cursor
                    cursor = answer.cursor
                    if sent != cursor or not answer.appends:
                        yield _watermark_event("heartbeat", cursor)
            finally:
                for pending in (appends, waiting):
                    if pending is not None:
                        pending.cancel()

    return StreamingResponse(
        journal_frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def folder_event(event: StudioProjectDocumentsChanged | StudioProjectReadAgain, cursor: Cursor) -> str:
    kind = "documents" if isinstance(event, StudioProjectDocumentsChanged) else "project_read_again"
    return f"id: {_frame_id(cursor)}\nevent: {kind}\ndata: {sent_json(event)}\n\n"


def plan_step_event(event: PlanStepEvent, cursor: Cursor) -> str:
    match event:
        case StudioPlanStepCompiled():
            kind = "plan_step"
        case StudioPlanStepChecked():
            kind = "plan_step_checked"
        case StudioPlanCheckFailed():
            kind = "plan_check_failed"
    return f"id: {_frame_id(cursor)}\nevent: {kind}\ndata: {sent_json(event)}\n\n"


def _watermark_event(kind: str, cursor: Cursor) -> str:
    watermark = StudioEventWatermark(cursor=studio_cursor(cursor))
    return f"id: {_frame_id(cursor)}\nevent: {kind}\ndata: {sent_json(watermark)}\n\n"
