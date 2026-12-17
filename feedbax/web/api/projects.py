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
from feedbax.web.operations import Backend, Operations
from feedbax.web.reads import StudioRoute, read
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


@router.get("/authoring/catalog")
@read
def read_authoring_catalog(request: Request, response: Response) -> StudioAuthoringCatalog:
    from feedbax.studio.authoring import studio_authoring_catalog

    return _project_response(response, lambda: studio_authoring_catalog(request.app.state.bootstrap_state).model_copy(
        update={"rules": request.app.state.rules},
    ))


def _step_definitions(plans, step_id: str):
    """How a Train step's fields read the plan: of the step in every variant, with the definitions of the runs asked
    for and their steps."""
    return lambda keys: plans.read(keys, steps=plans.steps({step_id}) | {(key.variant, key.step) for key in keys}).plan


@router.post("/{project_id}/authoring/train/{step_id}")
@read
def read_train_authoring(
    project_id: ProjectName,
    step_id: ProjectName,
    body: StudioTrainAuthoringRequest,
    request: Request,
    response: Response,
) -> StudioTrainAuthoring:
    from feedbax.studio.authoring import project_train_fields
    from feedbax.web.services.authored_scope import train_edit_store
    from feedbax.web.services.project_plan import step_editors
    from feedbax.web.services.trial_scope import train_selection

    # Without a run, a read shows what the step's author wrote, which needs no plan.
    planned = body.run is not None or bool(body.change or body.class_sweep or body.reset)

    def project_fields() -> StudioTrainAuthoring:
        folders = request.app.state.project_folders
        snapshot = folders.read_authored_snapshot(project_id, revision=body.revision)
        plans = folders.revision_plan(project_id, snapshot.revision)
        bundle = request.app.state.bootstrap_state.bundle
        selection = train_selection(
            plans, snapshot.project, step_id, body.run, body.rows, body.axes,
            body.chosen_steps, defer_scope=True,
        )
        # An Evaluate's kept fields are named by the labels its runs' plan gives them.
        step = snapshot.project.steps.get(step_id)
        try:
            projection = project_train_fields(
                snapshot.project, step_id, bundle, body.change, selection,
                read_plan=_step_definitions(plans, step_id)
                if planned or (step is not None and step.kind == "evaluate") else None,
                class_sweep=body.class_sweep, reset=body.reset,
            )
        except ValueError as error:
            raise ProjectFolderInvalid(diagnostic_detail(error)) from error
        stored = train_edit_store(plans, snapshot.project, step_id, body, projection.stored)
        return StudioTrainAuthoring(
            project_id=project_id, step_id=step_id, revision=snapshot.revision, fields=projection.fields,
            settings=projection.settings, mixed=projection.mixed, files=[] if isinstance(stored, list) else stored.files,
            created=[] if isinstance(stored, list) else list(stored.created),
            store_choices=stored if isinstance(stored, list) else None,
            documents=projection.documents, classes=projection.classes,
            removed_values=projection.removed, changed=projection.changed,
            editors=step_editors(snapshot.project.steps.get(step_id)),
        )

    return _project_response(response, project_fields)


@router.post("/{project_id}/authoring/train/{step_id}/start")
@read
def start_train_step(
    project_id: ProjectName, step_id: ProjectName, body: StudioTrainStartRequest, request: Request, response: Response,
) -> StudioTrainStartEdit:
    from feedbax.web.services.train_start import prepare_train_start

    return _project_response(response, lambda: prepare_train_start(
        request.app.state.project_folders, project_id, step_id, body,
    ))


@router.post("/{project_id}/authoring/steps/{step_id}/input")
@read
def bind_step_input(
    project_id: ProjectName, step_id: ProjectName, body: StudioInputBindingRequest, request: Request, response: Response,
) -> StudioInputBindingEdit:
    from feedbax.web.services.input_binding import input_binding_edit

    return _project_response(response, lambda: input_binding_edit(
        request.app.state.project_folders, project_id, step_id, body,
    ))


@router.post("/{project_id}/authoring/train/{step_id}/fields")
@read
def project_train_numeric_fields(
    project_id: ProjectName, step_id: ProjectName, body: TrainFieldRequest, request: Request, response: Response,
) -> TrainFieldResponse:
    from feedbax.studio.authoring import project_numeric_fields
    from feedbax.studio.selection import StoredEdit
    from feedbax.web.services.authored_scope import train_edit_store
    from feedbax.web.services.trial_scope import train_selection

    # Without a run, a read shows what the step's author wrote, which needs no plan.
    planned = body.run is not None or body.edit is not None

    def project_fields() -> TrainFieldResponse:
        folders = request.app.state.project_folders
        snapshot = folders.read_authored_snapshot(project_id, revision=body.revision)
        plans = folders.revision_plan(project_id, snapshot.revision)
        bundle = request.app.state.bootstrap_state.bundle
        selection = train_selection(
            plans, snapshot.project, step_id, body.run, body.rows, body.axes,
            body.chosen_steps, defer_scope=True,
        )
        try:
            projection = project_numeric_fields(
                snapshot.project, step_id, bundle, bundle.expression_functions, body, selection,
                _step_definitions(plans, step_id) if planned else None,
            )
        except ValueError as error:
            raise ProjectFolderInvalid(diagnostic_detail(error)) from error
        stored = train_edit_store(
            plans, snapshot.project, step_id, body, StoredEdit(projection.files, tuple(projection.created)),
            new_rows_for_selection=selection.values is not None,
        )
        if isinstance(stored, list):
            return projection.model_copy(update={"files": [], "created": [], "store_choices": stored})
        return projection.model_copy(update={"files": stored.files, "created": list(stored.created)})

    return _project_response(response, project_fields)


@router.post("/{project_id}/authoring/checkpoint-rule", response_model_exclude_unset=True)
@read
def edit_checkpoint_rule(
    project_id: ProjectName, body: StudioCheckpointRuleRequest, request: Request, response: Response,
) -> StudioCheckpointRuleEdit:
    from feedbax.web.services.checkpoint_rule import prepare_checkpoint_rule_edit

    return _project_response(response, lambda: prepare_checkpoint_rule_edit(
        request.app.state.project_folders, project_id, body,
    ))


@router.post("/{project_id}/authoring/run-rule")
@read
def check_run_rule(
    project_id: ProjectName, body: StudioRunRuleRequest, request: Request, response: Response,
) -> StudioRunRuleCheck:
    return _project_response(response, lambda: request.app.state.project_plan.check_run_rule(project_id, body))


@router.post("/{project_id}/authoring/subset-to-rows", response_model_exclude_unset=True)
@read
def prepare_subset_to_rows(
    project_id: ProjectName, body: StudioSubsetToRowsRequest, request: Request, response: Response,
) -> StudioSubsetToRowsEdit:
    return _project_response(response, lambda: request.app.state.project_plan.subset_to_rows(project_id, body))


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


@router.post("/{project_id}/authoring/removed-runs")
@read
def review_removed_runs(
    project_id: ProjectName, body: StudioRemovedRunsRequest, request: Request, response: Response,
) -> StudioRemovedRuns:
    from feedbax.web.services.removed_runs import removed_runs

    return _project_response(response, lambda: removed_runs(request.app.state.project_folders, project_id, body))


@router.post("/{project_id}/authoring/trials")
@read
def read_trial_authoring(
    project_id: ProjectName, body: StudioTrialAuthoringRequest, request: Request, response: Response,
) -> StudioTrialAuthoring:
    from feedbax.web.services.trial_authoring import trial_authoring

    return _project_response(response, lambda: trial_authoring(
        request.app.state.project_folders, project_id, body,
        request.app.state.bootstrap_state.bundle,
    ))


@router.post("/{project_id}/authoring/documents/choose")
@read
def choose_document(
    project_id: ProjectName, body: StudioDocumentChoiceRequest, request: Request, response: Response,
) -> StudioDocumentChoice:
    from feedbax.web.services.trial_authoring import document_choice

    return _project_response(response, lambda: document_choice(
        request.app.state.project_folders, project_id, body,
        request.app.state.bootstrap_state.bundle,
    ))


@router.post("/{project_id}/authoring/trials/expression-menu")
@read
def read_trial_expression_menu(
    project_id: ProjectName, body: StudioTrialExpressionMenuRequest, request: Request, response: Response,
) -> ExpressionPartSite:
    def read() -> ExpressionPartSite:
        folders = request.app.state.project_folders
        folders.read_authored_snapshot(project_id, revision=body.revision)
        functions = request.app.state.bootstrap_state.bundle.expression_functions
        part = folders.trial_views.menu(project_id, body, functions)
        if part is None:
            raise Refused(TrialViewUnavailable())
        return part

    return _project_response(response, read)


@router.post("/{project_id}/authoring/analyze")
@read
def read_analyze_authoring(
    project_id: ProjectName, body: StudioAnalyzeRequest, request: Request, response: Response,
) -> StudioAnalyzeAuthoring:
    from feedbax.web.services.analyze_authoring import analyze_authoring

    return _project_response(
        response, lambda: analyze_authoring(request.app.state.project_plan, project_id, body),
    )


@router.post("/{project_id}/authoring/analyze-values")
@read
def read_analyze_values(
    project_id: ProjectName, body: StudioAnalyzeValuesRequest, request: Request, response: Response,
) -> StudioAnalyzeValues:
    from feedbax.web.services.analyze_authoring import analyze_values

    return _project_response(
        response, lambda: analyze_values(request.app.state.project_plan, project_id, body),
    )


@router.post("/{project_id}/scene/geometry")
@read
def read_scene_geometry(
    project_id: ProjectName, body: StudioSceneGeometryRequest, request: Request, response: Response,
) -> StudioSceneGeometryResponse:
    from feedbax.contracts.studio_scene import ScenePlannedRequest, SceneRecordedRequest
    from feedbax.planner.project_plan import RunKey
    from feedbax.studio.scene_geometry import planned_scene_pose, prepare_scene_geometry
    from feedbax.web.services.trial_authoring import read_run_trial_sample

    def prepare() -> StudioSceneGeometryResponse:
        folders = request.app.state.project_folders
        snapshot = folders.read(project_id)
        if snapshot.revision != body.revision:
            raise revision_changed("project", snapshot.revision)
        bundle = request.app.state.bootstrap_state.bundle
        planned = retained = None
        try:
            if isinstance(body.draw, SceneRecordedRequest):
                saved = folders.read_plan(project_id, revision=body.revision, steps=())
                result = request.app.state.job_service.read_evaluation_result(store=saved.store_path, job_id=body.draw.result)
                retained = result.recorded_pose_addresses(bundle.components)
            elif isinstance(body.draw, ScenePlannedRequest):
                run = body.draw.run
                documents, graph = read_run_trial_sample(
                    folders, project_id, body.revision, RunKey(run.variant, run.step, run.row), bundle,
                )
                try:
                    planned = planned_scene_pose(documents, graph, body.draw, bundle)
                except ValueError as error:
                    planned = diagnostic_detail(error)
            drawn = prepare_scene_geometry(
                snapshot.project, body.document_id, body.draw, bundle,
                planned=planned, retained=retained,
            )
        except ValueError as error:
            raise Refused(ProjectInvalid(detail=diagnostic_detail(error))) from error
        return StudioSceneGeometryResponse(
            project_id=project_id, revision=body.revision, document_id=body.document_id, drawn=drawn,
        )

    return _project_response(response, prepare)


@router.get("/examples")
@read
def list_project_examples(request: Request, response: Response) -> StudioProjectExamples:
    return _project_response(response, lambda: StudioProjectExamples(examples=[
        StudioProjectExample(id=key, name=example.label)
        for key, example in request.app.state.project_folders.project_examples().items()
    ]))


@router.get("/{project_id}", response_model_exclude_unset=True)
@read
def read_project(
    project_id: ProjectName, request: Request, response: Response
) -> StudioProjectSnapshot:
    return _project_response(response, lambda: request.app.state.project_folders.read(project_id))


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


@router.post("/{project_id}/members", response_model_exclude_unset=True)
@read
def read_project_members(
    project_id: ProjectName, body: StudioProjectMembersRead, request: Request, response: Response,
) -> StudioProjectMembers:
    """The members of the files a change of the window's stream named, at the revision it named."""
    return _project_response(response, lambda: request.app.state.project_folders.members(project_id, body))


def _compile_saved_revision(folders, project_id: str, revision: str) -> None:
    """Start a revision's compile as soon as it is written, so the requests that follow the edit find it compiling."""
    try:
        folders.plan_progress(project_id, revision=revision)
    except (ProjectFolderInvalid, Refused, OSError):
        pass  # The window's own read of the plan reports the failure, or a later write replaced the revision.


@router.post("/{project_id}/history/replay", response_model_exclude_unset=True)
def replay_project(
    project_id: ProjectName, body: StudioProjectReplay, request: Request, response: Response,
) -> StudioProjectMembers:
    return _project_response(
        response, lambda: request.app.state.project_folders.replay(project_id, body)
    )


@router.post("/{project_id}/model/connections")
@read
def review_model_connections(
    project_id: ProjectName, body: ModelConnectionReviewRequest, request: Request, response: Response,
) -> ModelConnectionReview:
    return _project_response(
        response, lambda: request.app.state.project_folders.review_model_connections(project_id, body)
    )


@router.post("/{project_id}/model/projection", response_model_exclude_unset=True)
@read
def read_model_projection(
    project_id: ProjectName, body: ModelProjectionRequest, request: Request, response: Response,
) -> ModelProjection:
    from feedbax.web.services.model_projection import model_projection

    bundle = request.app.state.bootstrap_state.bundle
    return _project_response(
        response, lambda: model_projection(request.app.state.project_folders, project_id, body, bundle)
    )


@router.post("/{project_id}/model/edit", response_model_exclude_unset=True)
def edit_model(
    project_id: ProjectName, body: ModelEditRequest, request: Request, response: Response,
) -> ModelEditResponse:
    return _project_response(
        response, lambda: request.app.state.project_folders.edit_model(project_id, body)
    )


@router.post("/{project_id}/model/attachment-defaults")
@read
def read_model_attachment_defaults(
    project_id: ProjectName, body: ModelAttachmentDefaultsRequest, request: Request, response: Response,
) -> ModelAttachmentDefaults:
    from feedbax.web.services.model_projection import model_attachment_defaults

    bundle = request.app.state.bootstrap_state.bundle
    return _project_response(response, lambda: model_attachment_defaults(
        request.app.state.project_folders, project_id, body, bundle,
    ))


@router.post("/{project_id}/model/fields")
@read
def project_model_fields(
    project_id: ProjectName, body: ModelFieldRequest, request: Request, response: Response,
) -> ModelFieldResponse:
    from feedbax.web.services.model_field import model_fields

    bundle = request.app.state.bootstrap_state.bundle
    return _project_response(
        response, lambda: model_fields(
            request.app.state.project_folders, project_id, body, bundle.components, bundle.expression_functions,
        ),
    )


@router.post("/{project_id}/model/undo", response_model_exclude_unset=True)
def undo_model(
    project_id: ProjectName, body: ModelUndoRequest, request: Request, response: Response,
) -> ModelEditResponse:
    return _project_response(
        response, lambda: request.app.state.project_folders.undo_model(project_id, body)
    )


@router.post("/{project_id}/model/evaluate-model", response_model_exclude_unset=True)
@read
def read_evaluate_model(
    project_id: ProjectName, body: EvaluateModelRequest, request: Request, response: Response,
) -> EvaluateModelState:
    from feedbax.web.services.evaluate_sources import read_evaluate_model

    try:
        return _project_response(
            response, lambda: read_evaluate_model(
                request.app.state.project_folders, project_id, body,
            ).state,
        )
    except (KeyError, ValueError) as error:
        raise Refused(ReplayRefused(detail=diagnostic_detail(error))) from error


@router.put("/{project_id}/presentation", response_model_exclude_unset=True)
def put_project_presentation(
    project_id: ProjectName,
    body: StudioPresentationWrite,
    request: Request,
    response: Response,
) -> StudioProjectMembers:
    return _project_response(
        response, lambda: request.app.state.project_folders.write_presentation(project_id, body)
    )


@router.get("")
@read
def list_projects(request: Request, response: Response) -> StudioProjectList:
    return _project_response(response, request.app.state.project_folders.list_projects)


@router.post("", status_code=201, response_model_exclude_unset=True)
def new_project(body: StudioProjectNew, request: Request, response: Response) -> StudioProjectDocument:
    document = _project_response(response, lambda: request.app.state.project_folders.new(body.name, example=body.example))
    response.headers["Location"] = request.url_for(
        "open_project", project_id=document.snapshot.project_id
    ).path
    return document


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


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: ProjectName, request: Request, response: Response) -> None:
    _project_response(response, lambda: request.app.state.project_folders.delete(project_id))


@router.get("/{project_id}/open", response_model_exclude_unset=True)
@read
def open_project(project_id: ProjectName, request: Request, response: Response) -> StudioProjectOpened:
    cursor = studio_cursor(request.app.state.journal.cursor)

    def opened() -> StudioProjectOpened:
        document = request.app.state.project_folders.open(project_id)
        return StudioProjectOpened(configuration=document.configuration, snapshot=document.snapshot, cursor=cursor)

    return _project_response(response, opened)


@router.post("/{project_id}/rename", response_model_exclude_unset=True)
def rename_project(
    project_id: ProjectName, body: StudioProjectRename, request: Request, response: Response
) -> StudioProjectMembers:
    return _project_response(
        response, lambda: request.app.state.project_folders.rename(project_id, body)
    )


@router.post("/{project_id}/files", status_code=201, response_model_exclude_unset=True)
def create_project_file(
    project_id: ProjectName, body: StudioProjectCreateFiles, request: Request, response: Response,
) -> StudioProjectMembers:
    return _project_response(
        response, lambda: request.app.state.project_folders.create_files(project_id, body)
    )


@router.post("/{project_id}/files/read")
@read
def read_project_files(
    project_id: ProjectName, body: StudioAuthoredFilesRead, request: Request, response: Response,
) -> StudioAuthoredFiles:
    return _project_response(response, lambda: request.app.state.project_folders.read_files(project_id, body))


@router.post("/{project_id}/members/name")
@read
def name_project_member(
    project_id: ProjectName, body: StudioMemberNameRequest, request: Request, response: Response,
) -> StudioMemberName:
    return _project_response(
        response, lambda: request.app.state.project_folders.member_name(project_id, body)
    )


@router.post("/{project_id}/members/command", response_model_exclude_unset=True)
def command_project_member(
    project_id: ProjectName, body: StudioMemberCommand, request: Request, response: Response
) -> StudioMemberCommandResult:
    return _project_response(
        response, lambda: request.app.state.project_folders.member_command(project_id, body)
    )
