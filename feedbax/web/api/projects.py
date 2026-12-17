"""Studio's project-folder document routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Body, Query, Request, Response

from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.expression_site import ExpressionPartSite
from feedbax.contracts.refusal import ProjectFileUnavailable, ProjectInvalid, Refused, ReplayRefused, TrialViewUnavailable
from feedbax.contracts.model_edit import (
    EvaluateModelRequest, EvaluateModelState,
    ModelAttachmentDefaults, ModelAttachmentDefaultsRequest,
    ModelConnectionReview, ModelConnectionReviewRequest,
    ModelProjection, ModelProjectionRequest,
    ModelEditRequest, ModelEditResponse, ModelUndoRequest,
)
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.studio_analyze import StudioAnalyzeAuthoring, StudioAnalyzeRequest, StudioAnalyzeValues, StudioAnalyzeValuesRequest
from feedbax.contracts.studio_loaded_model import (
    StudioLoadedModelExportRequest, StudioLoadedModelImportQuery, StudioLoadedModelImportResult,
)
from feedbax.contracts.studio_removed_runs import StudioRemovedRuns, StudioRemovedRunsRequest
from feedbax.contracts.studio_authoring import (
    StudioAuthoringCatalog,
    StudioInputBindingEdit,
    StudioInputBindingRequest,
    StudioTrainAuthoring,
    StudioTrainAuthoringRequest,
    StudioTrainStartEdit,
    StudioTrainStartRequest,
)
from feedbax.contracts.studio_project import (
    FileRevisionUnavailable,
    StudioAuthoredFiles,
    StudioAuthoredFilesRead,
    StudioMemberCommand,
    StudioMemberCommandResult,
    StudioMemberName,
    StudioMemberNameRequest,
    StudioPresentationWrite,
    StudioProjectCreateFiles,
    StudioProjectDocument,
    StudioProjectOpened,
    StudioProjectExample,
    StudioProjectExamples,
    StudioProjectList,
    StudioProjectNew,
    StudioProjectPatch,
    StudioProjectPatchBatch,
    StudioProjectRename,
    StudioProjectMembers,
    StudioProjectMembersRead,
    StudioProjectReplay,
    StudioProjectSnapshot,
)
from feedbax.contracts.studio_sets import (
    StudioSetEdit, StudioSetEditRequest, StudioSetMembers, StudioSetMembersRequest, StudioSetsOffered,
    StudioSetsOfferedRequest, StudioSetTrialFit, StudioSetTrialFitRequest, StudioSetView, StudioSetViewRequest,
)
from feedbax.contracts.studio_trials import (
    StudioDocumentChoice, StudioDocumentChoiceRequest, StudioTrialAuthoring, StudioTrialAuthoringRequest, StudioTrialExpressionMenuRequest,
)
from feedbax.contracts.studio_checkpoint_rule import StudioCheckpointRuleEdit, StudioCheckpointRuleRequest
from feedbax.contracts.studio_subset import (
    StudioRunRuleCheck, StudioRunRuleRequest, StudioSubsetToRowsEdit, StudioSubsetToRowsRequest,
)
from feedbax.contracts.studio_scene import (
    StudioSceneGeometryRequest,
    StudioSceneGeometryResponse,
)
from feedbax.contracts.studio_field import ModelFieldRequest, ModelFieldResponse, TrainFieldRequest, TrainFieldResponse
from feedbax.web.operations import Backend, NoResponse, Operations
from feedbax.web.reads import StudioRoute
from feedbax.web.services.job_activity import studio_cursor
from feedbax.web.services.project_folder import revision_changed
from feedbax.project_location import ProjectFolderInvalid


router = APIRouter(prefix="/api/projects", tags=["projects"], route_class=StudioRoute)
operations = Operations()
_NO_STORE = {"Cache-Control": "no-store"}


def _project_response[Result](response: Response, operation: Callable[[], Result]) -> Result:
    try:
        snapshot = operation()
    except OSError as exc:
        raise Refused(ProjectFileUnavailable()) from exc
    response.headers.update(_NO_STORE)
    return snapshot


@operations()
def read_authoring_catalog(backend: Backend) -> StudioAuthoringCatalog:
    from feedbax.studio.authoring import studio_authoring_catalog

    return studio_authoring_catalog(backend.bootstrap_state).model_copy(update={"rules": backend.rules})


def _step_definitions(plans, step_id: str):
    """How a Train step's fields read the plan: of the step in every variant, with the definitions of the runs asked
    for and their steps."""
    return lambda keys: plans.read(keys, steps=plans.steps({step_id}) | {(key.variant, key.step) for key in keys}).plan


@operations()
def read_train_authoring(backend: Backend, project: ProjectName, request: StudioTrainAuthoringRequest) -> StudioTrainAuthoring:
    from feedbax.studio.authoring import project_train_fields
    from feedbax.web.services.authored_scope import train_edit_store
    from feedbax.web.services.project_plan import step_editors
    from feedbax.web.services.trial_scope import train_selection

    step_id = request.step
    # Without a run, a read shows what the step's author wrote, which needs no plan.
    planned = request.run is not None or bool(request.change or request.class_sweep or request.reset)
    folders = backend.project_folders
    snapshot = folders.read_authored_snapshot(project, revision=request.revision)
    plans = folders.revision_plan(project, snapshot.revision)
    bundle = backend.bootstrap_state.bundle
    selection = train_selection(
        plans, snapshot.project, step_id, request.run, request.rows, request.axes,
        request.chosen_steps, defer_scope=True,
    )
    # An Evaluate's kept fields are named by the labels its runs' plan gives them.
    step = snapshot.project.steps.get(step_id)
    try:
        projection = project_train_fields(
            snapshot.project, step_id, bundle, request.change, selection,
            read_plan=_step_definitions(plans, step_id)
            if planned or (step is not None and step.kind == "evaluate") else None,
            class_sweep=request.class_sweep, reset=request.reset,
        )
    except ValueError as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    stored = train_edit_store(plans, snapshot.project, step_id, request, projection.stored)
    return StudioTrainAuthoring(
        project_id=project, step_id=step_id, revision=snapshot.revision, fields=projection.fields,
        settings=projection.settings, mixed=projection.mixed, files=[] if isinstance(stored, list) else stored.files,
        created=[] if isinstance(stored, list) else list(stored.created),
        store_choices=stored if isinstance(stored, list) else None,
        documents=projection.documents, classes=projection.classes,
        removed_values=projection.removed, changed=projection.changed,
        editors=step_editors(snapshot.project.steps.get(step_id)),
    )


@operations()
def prepare_train_start(backend: Backend, project: ProjectName, request: StudioTrainStartRequest) -> StudioTrainStartEdit:
    from feedbax.web.services import train_start

    return train_start.prepare_train_start(backend.project_folders, project, request.step, request)


@operations()
def prepare_input_binding(backend: Backend, project: ProjectName, request: StudioInputBindingRequest) -> StudioInputBindingEdit:
    from feedbax.web.services.input_binding import input_binding_edit

    return input_binding_edit(backend.project_folders, project, request.step, request)


@operations()
def read_train_fields(backend: Backend, project: ProjectName, request: TrainFieldRequest) -> TrainFieldResponse:
    from feedbax.studio.authoring import project_numeric_fields
    from feedbax.studio.selection import StoredEdit
    from feedbax.web.services.authored_scope import train_edit_store
    from feedbax.web.services.trial_scope import train_selection

    step_id = request.step
    # Without a run, a read shows what the step's author wrote, which needs no plan.
    planned = request.run is not None or request.edit is not None
    folders = backend.project_folders
    snapshot = folders.read_authored_snapshot(project, revision=request.revision)
    plans = folders.revision_plan(project, snapshot.revision)
    bundle = backend.bootstrap_state.bundle
    selection = train_selection(
        plans, snapshot.project, step_id, request.run, request.rows, request.axes,
        request.chosen_steps, defer_scope=True,
    )
    try:
        projection = project_numeric_fields(
            snapshot.project, step_id, bundle, bundle.expression_functions, request, selection,
            _step_definitions(plans, step_id) if planned else None,
        )
    except ValueError as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    stored = train_edit_store(
        plans, snapshot.project, step_id, request, StoredEdit(projection.files, tuple(projection.created)),
        new_rows_for_selection=selection.values is not None,
    )
    if isinstance(stored, list):
        return projection.model_copy(update={"files": [], "created": [], "store_choices": stored})
    return projection.model_copy(update={"files": stored.files, "created": list(stored.created)})


@operations()
def prepare_checkpoint_rule_edit(
    backend: Backend, project: ProjectName, request: StudioCheckpointRuleRequest,
) -> StudioCheckpointRuleEdit:
    from feedbax.web.services import checkpoint_rule

    return checkpoint_rule.prepare_checkpoint_rule_edit(backend.project_folders, project, request)


@operations()
def check_run_rule(backend: Backend, project: ProjectName, request: StudioRunRuleRequest) -> StudioRunRuleCheck:
    return backend.project_plan.check_run_rule(project, request)


@operations()
def prepare_subset_to_rows(backend: Backend, project: ProjectName, request: StudioSubsetToRowsRequest) -> StudioSubsetToRowsEdit:
    return backend.project_plan.subset_to_rows(project, request)


@operations()
def prepare_set_edit(backend: Backend, project: ProjectName, request: StudioSetEditRequest) -> StudioSetEdit:
    """The files that store a Set edit (Duplicate Run, Save Set, Inline Set, a Set applied, a value removed)."""
    from feedbax.web.services.set_authoring import set_edit

    return set_edit(backend.project_folders, project, request)


@operations()
def read_set_view(backend: Backend, project: ProjectName, request: StudioSetViewRequest) -> StudioSetView:
    """The entries asked for of one Set drawn on a step's Model: their families, variables and changes."""
    from feedbax.web.services.set_view import set_view

    return set_view(backend.project_folders, project, request, backend.bootstrap_state.bundle.components)


@operations()
def read_set_trial_fit(backend: Backend, project: ProjectName, request: StudioSetTrialFitRequest) -> StudioSetTrialFit:
    """How many of a Set's entries can be used in a step's trials."""
    from feedbax.web.services.set_view import set_trial_fit

    return set_trial_fit(backend.project_folders, project, request, backend.bootstrap_state.bundle.components)


@operations()
def read_set_members(backend: Backend, project: ProjectName, request: StudioSetMembersRequest) -> StudioSetMembers:
    """A range of a family's members, with their ordinals and the family's count."""
    from feedbax.web.services.set_authoring import set_members

    return set_members(backend.project_folders, project, request)


@operations()
def read_sets_offered(backend: Backend, project: ProjectName, request: StudioSetsOfferedRequest) -> StudioSetsOffered:
    """The Set documents whose every entry applies to the step's Model."""
    from feedbax.web.services.set_authoring import sets_offered_to

    return sets_offered_to(backend.project_folders, project, request)


@operations()
def review_removed_runs(backend: Backend, project: ProjectName, request: StudioRemovedRunsRequest) -> StudioRemovedRuns:
    from feedbax.web.services.removed_runs import removed_runs

    return removed_runs(backend.project_folders, project, request)


@operations()
def read_trial_authoring(backend: Backend, project: ProjectName, request: StudioTrialAuthoringRequest) -> StudioTrialAuthoring:
    from feedbax.web.services.trial_authoring import trial_authoring

    return trial_authoring(backend.project_folders, project, request, backend.bootstrap_state.bundle)


@operations()
def choose_document(backend: Backend, project: ProjectName, request: StudioDocumentChoiceRequest) -> StudioDocumentChoice:
    from feedbax.web.services.trial_authoring import document_choice

    return document_choice(backend.project_folders, project, request, backend.bootstrap_state.bundle)


@operations(answers=(TrialViewUnavailable,))
def read_trial_expression_menu(
    backend: Backend, project: ProjectName, request: StudioTrialExpressionMenuRequest,
) -> ExpressionPartSite:
    folders = backend.project_folders
    folders.read_authored_snapshot(project, revision=request.revision)
    functions = backend.bootstrap_state.bundle.expression_functions
    part = folders.trial_views.menu(project, request, functions)
    if part is None:
        raise Refused(TrialViewUnavailable())
    return part


@operations()
def read_analyze_authoring(backend: Backend, project: ProjectName, request: StudioAnalyzeRequest) -> StudioAnalyzeAuthoring:
    from feedbax.web.services.analyze_authoring import analyze_authoring

    return analyze_authoring(backend.project_plan, project, request)


@operations()
def read_analyze_values(backend: Backend, project: ProjectName, request: StudioAnalyzeValuesRequest) -> StudioAnalyzeValues:
    from feedbax.web.services.analyze_authoring import analyze_values

    return analyze_values(backend.project_plan, project, request)


@operations()
def read_scene_geometry(backend: Backend, project: ProjectName, request: StudioSceneGeometryRequest) -> StudioSceneGeometryResponse:
    from feedbax.contracts.studio_scene import ScenePlannedRequest, SceneRecordedRequest
    from feedbax.planner.project_plan import RunKey
    from feedbax.studio.scene_geometry import planned_scene_pose, prepare_scene_geometry
    from feedbax.web.services.trial_authoring import read_run_trial_sample

    folders = backend.project_folders
    snapshot = folders.read(project)
    if snapshot.revision != request.revision:
        raise revision_changed("project", snapshot.revision)
    bundle = backend.bootstrap_state.bundle
    planned = retained = None
    try:
        if isinstance(request.draw, SceneRecordedRequest):
            saved = folders.read_plan(project, revision=request.revision, steps=())
            result = backend.job_service.read_evaluation_result(store=saved.store_path, job_id=request.draw.result)
            retained = result.recorded_pose_addresses(bundle.components)
        elif isinstance(request.draw, ScenePlannedRequest):
            run = request.draw.run
            documents, graph = read_run_trial_sample(
                folders, project, request.revision, RunKey(run.variant, run.step, run.row), bundle,
            )
            try:
                planned = planned_scene_pose(documents, graph, request.draw, bundle)
            except ValueError as error:
                planned = diagnostic_detail(error)
        drawn = prepare_scene_geometry(
            snapshot.project, request.document_id, request.draw, bundle, planned=planned, retained=retained,
        )
    except ValueError as error:
        raise Refused(ProjectInvalid(detail=diagnostic_detail(error))) from error
    return StudioSceneGeometryResponse(
        project_id=project, revision=request.revision, document_id=request.document_id, drawn=drawn,
    )


@operations()
def list_project_examples(backend: Backend) -> StudioProjectExamples:
    return StudioProjectExamples(examples=[
        StudioProjectExample(id=key, name=example.label) for key, example in backend.project_folders.project_examples().items()
    ])


@operations()
def read_project(backend: Backend, project: ProjectName) -> StudioProjectSnapshot:
    return backend.project_folders.read(project)


@router.patch("/{project_id}", response_model_exclude_unset=True)
def patch_project(
    project_id: ProjectName,
    body: StudioProjectPatch | StudioProjectPatchBatch,
    request: Request,
    response: Response,
    background: BackgroundTasks,
) -> StudioProjectMembers:
    folders = request.app.state.project_folders
    saved = _project_response(response, lambda: folders.patch(project_id, body))
    background.add_task(_compile_saved_revision, folders, project_id, saved.revision)
    return saved


@operations()
def read_project_members(backend: Backend, project: ProjectName, request: StudioProjectMembersRead) -> StudioProjectMembers:
    """The members of the files a change of the window's stream named, at the revision it named."""
    return backend.project_folders.members(project, request)


def _compile_saved_revision(folders, project_id: str, revision: str) -> None:
    """Start a revision's compile as soon as it is written, so the requests that follow the edit find it compiling."""
    try:
        folders.plan_progress(project_id, revision=revision)
    except (ProjectFolderInvalid, Refused, OSError):
        pass  # The window's own read of the plan reports the failure, or a later write replaced the revision.


@operations(writes=True)
def replay_project(backend: Backend, project: ProjectName, request: StudioProjectReplay) -> StudioProjectMembers:
    return backend.project_folders.replay(project, request)


@operations()
def review_model_connections(backend: Backend, project: ProjectName, request: ModelConnectionReviewRequest) -> ModelConnectionReview:
    return backend.project_folders.review_model_connections(project, request)


@operations()
def read_model_projection(backend: Backend, project: ProjectName, request: ModelProjectionRequest) -> ModelProjection:
    from feedbax.web.services.model_projection import model_projection

    return model_projection(backend.project_folders, project, request, backend.bootstrap_state.bundle)


@operations(writes=True)
def edit_model(backend: Backend, project: ProjectName, request: ModelEditRequest) -> ModelEditResponse:
    return backend.project_folders.edit_model(project, request)


@operations()
def read_model_attachment_defaults(
    backend: Backend, project: ProjectName, request: ModelAttachmentDefaultsRequest,
) -> ModelAttachmentDefaults:
    from feedbax.web.services.model_projection import model_attachment_defaults

    return model_attachment_defaults(backend.project_folders, project, request, backend.bootstrap_state.bundle)


@operations()
def read_model_fields(backend: Backend, project: ProjectName, request: ModelFieldRequest) -> ModelFieldResponse:
    from feedbax.web.services.model_field import model_fields

    bundle = backend.bootstrap_state.bundle
    return model_fields(backend.project_folders, project, request, bundle.components, bundle.expression_functions)


@operations(writes=True)
def undo_model(backend: Backend, project: ProjectName, request: ModelUndoRequest) -> ModelEditResponse:
    return backend.project_folders.undo_model(project, request)


@operations()
def read_evaluate_model(backend: Backend, project: ProjectName, request: EvaluateModelRequest) -> EvaluateModelState:
    from feedbax.web.services.evaluate_sources import read_evaluate_model

    try:
        return read_evaluate_model(backend.project_folders, project, request).state
    except (KeyError, ValueError) as error:
        raise Refused(ReplayRefused(detail=diagnostic_detail(error))) from error


@operations(writes=True)
def write_project_presentation(backend: Backend, project: ProjectName, request: StudioPresentationWrite) -> StudioProjectMembers:
    return backend.project_folders.write_presentation(project, request)


@operations()
def list_projects(backend: Backend) -> StudioProjectList:
    return backend.project_folders.list_projects()


@operations(writes=True)
def new_project(backend: Backend, request: StudioProjectNew) -> StudioProjectDocument:
    return backend.project_folders.new(request.name, example=request.example)


@router.post("/{project_id}/loaded-models/import", status_code=201)
def import_model_archive(
    project_id: ProjectName, query: Annotated[StudioLoadedModelImportQuery, Query()],
    raw: Annotated[bytes, Body(media_type="application/octet-stream")],
    request: Request, response: Response,
) -> StudioLoadedModelImportResult:
    from feedbax.web.services.loaded_models import import_loaded_model

    result = _project_response(response, lambda: import_loaded_model(request.app.state.project_folders, project_id, query, raw))
    if result.root.status != "imported":
        response.status_code = 200
    return result


@router.post("/{project_id}/loaded-models/export")
def export_model_archive(
    project_id: ProjectName, body: StudioLoadedModelExportRequest, request: Request, response: Response,
) -> Response:
    from feedbax.web.services.loaded_models import export_loaded_model

    data = _project_response(response, lambda: export_loaded_model(request.app.state.project_plan, project_id, body))
    name = body.key.step if body.completed_updates is None else f"{body.key.step}-{body.completed_updates}"
    filename = f"{name}.feedbax-model"
    return Response(data, media_type="application/octet-stream", headers={
        **_NO_STORE, "Content-Disposition": f'attachment; filename="{filename}"',
    })


@operations(writes=True)
def delete_project(backend: Backend, project: ProjectName) -> NoResponse:
    backend.project_folders.delete(project)
    return NoResponse()


@operations()
def read_project_opened(backend: Backend, project: ProjectName) -> StudioProjectOpened:
    cursor = studio_cursor(backend.journal.cursor)
    document = backend.project_folders.open(project)
    return StudioProjectOpened(configuration=document.configuration, snapshot=document.snapshot, cursor=cursor)


@operations(writes=True)
def rename_project(backend: Backend, project: ProjectName, request: StudioProjectRename) -> StudioProjectMembers:
    return backend.project_folders.rename(project, request)


@operations(writes=True)
def create_project_files(backend: Backend, project: ProjectName, request: StudioProjectCreateFiles) -> StudioProjectMembers:
    return backend.project_folders.create_files(project, request)


@operations(answers=(FileRevisionUnavailable,))
def read_project_files(backend: Backend, project: ProjectName, request: StudioAuthoredFilesRead) -> StudioAuthoredFiles:
    return backend.project_folders.read_files(project, request)


@operations()
def name_project_member(backend: Backend, project: ProjectName, request: StudioMemberNameRequest) -> StudioMemberName:
    return backend.project_folders.member_name(project, request)


@operations(writes=True)
def command_project_member(backend: Backend, project: ProjectName, request: StudioMemberCommand) -> StudioMemberCommandResult:
    return backend.project_folders.member_command(project, request)
