"""Studio's project-folder document routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, NamedTuple

from fastapi import APIRouter, BackgroundTasks, Body, HTTPException, Query, Request, Response

from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.authored_arrays import AuthoredArrayBudgetError
from feedbax.contracts.canonical_json import CanonicalJsonError
from feedbax.contracts.expression_site import ExpressionPartSite
from feedbax.contracts.model_edit import (
    EvaluateModelRequest, EvaluateModelState,
    ModelAttachmentDefaults, ModelAttachmentDefaultsRequest,
    ModelConnectionReview, ModelConnectionReviewRequest,
    ModelProjection, ModelProjectionRequest,
    ModelEditRequest, ModelEditResponse, ModelUndoRequest,
)
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.studio_analyze import StudioAnalyzeAuthoring, StudioAnalyzeRequest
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
    StudioAuthoredFileRevisionsUnavailable,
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
    StudioProjectReplay,
    StudioProjectRevision,
    StudioProjectSnapshot,
)
from feedbax.contracts.studio_sets import (
    StudioSetEdit, StudioSetEditRequest, StudioSetMembers, StudioSetMembersRequest, StudioSetsOffered,
    StudioSetsOfferedRequest, StudioSetView, StudioSetViewRequest,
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
from feedbax.web.services.job_activity import studio_cursor
from feedbax.web.services.project_folder import (
    ProjectFileExists,
    ProjectFileRevisionUnavailable,
    ProjectFolderInvalid,
    ProjectFolderNotFound,
    ProjectFolderService,
    ProjectRevisionConflict,
)


router = APIRouter(prefix="/api/projects", tags=["projects"])
_NO_STORE = {"Cache-Control": "no-store"}


def _project_response[Result](response: Response, operation: Callable[[], Result]) -> Result:
    try:
        snapshot = operation()
    except ProjectFolderNotFound as exc:
        raise HTTPException(404, detail=str(exc), headers=_NO_STORE) from exc
    except (ProjectFolderInvalid, CanonicalJsonError, AuthoredArrayBudgetError) as exc:
        raise HTTPException(422, detail=str(exc), headers=_NO_STORE) from exc
    except ProjectRevisionConflict as exc:
        raise HTTPException(
            409,
            detail={"message": str(exc), "current": exc.current, "resource": exc.resource},
            headers=_NO_STORE,
        ) from exc
    except ProjectFileExists as exc:
        raise HTTPException(
            409,
            detail={"code": "authored_file_exists", "message": f"An authored file already exists at {exc}."},
            headers=_NO_STORE,
        ) from exc
    except ProjectFileRevisionUnavailable as exc:
        detail = StudioAuthoredFileRevisionsUnavailable(code="file_revision_unavailable", addresses=exc.addresses)
        raise HTTPException(409, detail=detail.model_dump(mode="json"), headers=_NO_STORE) from exc
    except OSError as exc:
        raise HTTPException(
            503,
            detail={
                "code": "project_file_unavailable",
                "message": "Project file operation could not be confirmed.",
            },
            headers=_NO_STORE,
        ) from exc
    response.headers.update(_NO_STORE)
    return snapshot


@router.get("/authoring/catalog")
def read_authoring_catalog(request: Request, response: Response) -> StudioAuthoringCatalog:
    from feedbax.studio.authoring import studio_authoring_catalog

    return _project_response(response, lambda: studio_authoring_catalog(request.app.state.bootstrap_state).model_copy(
        update={"rules": request.app.state.rules},
    ))


@router.post("/{project_id}/authoring/train/{step_id}")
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
                read_plan=(
                    lambda keys: plans.read(keys).plan
                ) if planned or (step is not None and step.kind == "evaluate") else None,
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
def start_train_step(
    project_id: ProjectName, step_id: ProjectName, body: StudioTrainStartRequest, request: Request, response: Response,
) -> StudioTrainStartEdit:
    from feedbax.web.services.train_start import prepare_train_start

    return _project_response(response, lambda: prepare_train_start(
        request.app.state.project_folders, project_id, step_id, body,
    ))


@router.post("/{project_id}/authoring/steps/{step_id}/input")
def bind_step_input(
    project_id: ProjectName, step_id: ProjectName, body: StudioInputBindingRequest, request: Request, response: Response,
) -> StudioInputBindingEdit:
    from feedbax.web.services.input_binding import input_binding_edit

    return _project_response(response, lambda: input_binding_edit(
        request.app.state.project_folders, project_id, step_id, body,
    ))


@router.post("/{project_id}/authoring/train/{step_id}/fields")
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
                (lambda keys: plans.read(keys).plan)
                if planned else None,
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
def edit_checkpoint_rule(
    project_id: ProjectName, body: StudioCheckpointRuleRequest, request: Request, response: Response,
) -> StudioCheckpointRuleEdit:
    from feedbax.web.services.checkpoint_rule import prepare_checkpoint_rule_edit

    return _project_response(response, lambda: prepare_checkpoint_rule_edit(
        request.app.state.project_folders, project_id, body,
    ))


@router.post("/{project_id}/authoring/run-rule")
def check_run_rule(
    project_id: ProjectName, body: StudioRunRuleRequest, request: Request, response: Response,
) -> StudioRunRuleCheck:
    return _project_response(response, lambda: request.app.state.project_plan.check_run_rule(project_id, body))


@router.post("/{project_id}/authoring/subset-to-rows", response_model_exclude_unset=True)
def prepare_subset_to_rows(
    project_id: ProjectName, body: StudioSubsetToRowsRequest, request: Request, response: Response,
) -> StudioSubsetToRowsEdit:
    return _project_response(response, lambda: request.app.state.project_plan.subset_to_rows(project_id, body))


@router.post("/{project_id}/authoring/sets", response_model_exclude_unset=True)
def prepare_set_edit(
    project_id: ProjectName, body: StudioSetEditRequest, request: Request, response: Response,
) -> StudioSetEdit:
    from feedbax.web.services.set_authoring import set_edit

    return _project_response(response, lambda: set_edit(request.app.state.project_folders, project_id, body))


@router.post("/{project_id}/authoring/set-view", response_model_exclude_unset=True)
def read_set_view(
    project_id: ProjectName, body: StudioSetViewRequest, request: Request, response: Response,
) -> StudioSetView:
    from feedbax.web.services.set_view import set_view

    components = request.app.state.bootstrap_state.bundle.components
    return _project_response(
        response, lambda: set_view(request.app.state.project_folders, project_id, body, components),
    )


@router.post("/{project_id}/authoring/set-members")
def read_set_members(
    project_id: ProjectName, body: StudioSetMembersRequest, request: Request, response: Response,
) -> StudioSetMembers:
    from feedbax.web.services.set_authoring import set_members

    return _project_response(response, lambda: set_members(request.app.state.project_folders, project_id, body))


@router.post("/{project_id}/authoring/sets-offered")
def read_sets_offered(
    project_id: ProjectName, body: StudioSetsOfferedRequest, request: Request, response: Response,
) -> StudioSetsOffered:
    from feedbax.web.services.set_authoring import sets_offered_to

    return _project_response(response, lambda: sets_offered_to(request.app.state.project_folders, project_id, body))


@router.post("/{project_id}/authoring/removed-runs")
def review_removed_runs(
    project_id: ProjectName, body: StudioRemovedRunsRequest, request: Request, response: Response,
) -> StudioRemovedRuns:
    from feedbax.web.services.removed_runs import removed_runs

    return _project_response(response, lambda: removed_runs(request.app.state.project_folders, project_id, body))


@router.post("/{project_id}/authoring/trials")
def read_trial_authoring(
    project_id: ProjectName, body: StudioTrialAuthoringRequest, request: Request, response: Response,
) -> StudioTrialAuthoring:
    from feedbax.web.services.trial_authoring import trial_authoring

    return _project_response(response, lambda: trial_authoring(
        request.app.state.project_folders, project_id, body,
        request.app.state.bootstrap_state.bundle,
    ))


@router.post("/{project_id}/authoring/documents/choose")
def choose_document(
    project_id: ProjectName, body: StudioDocumentChoiceRequest, request: Request, response: Response,
) -> StudioDocumentChoice:
    from feedbax.web.services.trial_authoring import document_choice

    return _project_response(response, lambda: document_choice(
        request.app.state.project_folders, project_id, body,
        request.app.state.bootstrap_state.bundle,
    ))


def _trial_view_unavailable() -> HTTPException:
    return HTTPException(
        409, detail={"code": "trial_view_unavailable", "message": "Reload trial authoring before requesting another expression menu."},
        headers=_NO_STORE,
    )


@router.post("/{project_id}/authoring/trials/expression-menu")
def read_trial_expression_menu(
    project_id: ProjectName, body: StudioTrialExpressionMenuRequest, request: Request, response: Response,
) -> ExpressionPartSite:
    def read() -> ExpressionPartSite:
        folders = request.app.state.project_folders
        folders.read_authored_snapshot(project_id, revision=body.revision)
        functions = request.app.state.bootstrap_state.bundle.expression_functions
        part = folders.trial_views.menu(project_id, body, functions)
        if part is None:
            raise _trial_view_unavailable()
        return part

    return _project_response(response, read)


@router.post("/{project_id}/authoring/analyze")
def read_analyze_authoring(
    project_id: ProjectName, body: StudioAnalyzeRequest, request: Request, response: Response,
) -> StudioAnalyzeAuthoring:
    from feedbax.web.services.analyze_authoring import analyze_authoring

    return _project_response(
        response, lambda: analyze_authoring(request.app.state.project_plan, project_id, body),
    )


@router.post("/{project_id}/scene/geometry")
def read_scene_geometry(
    project_id: ProjectName, body: StudioSceneGeometryRequest, request: Request, response: Response,
) -> StudioSceneGeometryResponse:
    from feedbax.contracts.studio_scene import ScenePlannedRequest, SceneRecordedRequest
    from feedbax.jobs import JobConflict, JobNotFound
    from feedbax.planner.project_plan import RunKey
    from feedbax.studio.scene_geometry import planned_scene_pose, prepare_scene_geometry
    from feedbax.web.services.trial_authoring import read_run_trial_sample

    def prepare() -> StudioSceneGeometryResponse:
        folders = request.app.state.project_folders
        snapshot = folders.read(project_id)
        if snapshot.revision != body.revision:
            raise ProjectRevisionConflict("project", snapshot.revision)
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
        except JobNotFound as error:
            raise HTTPException(404, detail="No retained Evaluate result for this Scene.", headers=_NO_STORE) from error
        except (ValueError, JobConflict) as error:
            raise ProjectFolderInvalid(diagnostic_detail(error)) from error
        return StudioSceneGeometryResponse(
            project_id=project_id, revision=body.revision, document_id=body.document_id, drawn=drawn,
        )

    return _project_response(response, prepare)


@router.get("/examples")
def list_project_examples(request: Request, response: Response) -> StudioProjectExamples:
    return _project_response(response, lambda: StudioProjectExamples(examples=[
        StudioProjectExample(id=key, name=example.label)
        for key, example in request.app.state.project_folders.project_examples().items()
    ]))


@router.get("/{project_id}", response_model_exclude_unset=True)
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
) -> StudioProjectSnapshot:
    folders = request.app.state.project_folders
    snapshot = _project_response(response, lambda: folders.patch_snapshot(project_id, body))
    background.add_task(_compile_saved_revision, folders, project_id, snapshot.revision)
    return snapshot


def _compile_saved_revision(folders, project_id: str, revision: str) -> None:
    """Start a revision's compile as soon as it is written, so the requests that follow the edit find it compiling."""
    try:
        folders.plan_progress(project_id, revision=revision)
    except (ProjectFolderNotFound, ProjectFolderInvalid, ProjectRevisionConflict, OSError):
        pass  # The window's own read of the plan reports the failure, or a later write replaced the revision.


@router.post("/{project_id}/history/replay", response_model_exclude_unset=True)
def replay_project(
    project_id: ProjectName, body: StudioProjectReplay, request: Request, response: Response,
) -> StudioProjectSnapshot:
    return _project_response(
        response, lambda: request.app.state.project_folders.replay(project_id, body)
    )


@router.post("/{project_id}/model/connections")
def review_model_connections(
    project_id: ProjectName, body: ModelConnectionReviewRequest, request: Request, response: Response,
) -> ModelConnectionReview:
    return _project_response(
        response, lambda: request.app.state.project_folders.review_model_connections(project_id, body)
    )


@router.post("/{project_id}/model/projection", response_model_exclude_unset=True)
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
def read_model_attachment_defaults(
    project_id: ProjectName, body: ModelAttachmentDefaultsRequest, request: Request, response: Response,
) -> ModelAttachmentDefaults:
    from feedbax.web.services.model_projection import model_attachment_defaults

    bundle = request.app.state.bootstrap_state.bundle
    return _project_response(response, lambda: model_attachment_defaults(
        request.app.state.project_folders, project_id, body, bundle,
    ))


@router.post("/{project_id}/model/fields")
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
        raise HTTPException(422, detail=diagnostic_detail(error), headers=_NO_STORE) from error


@router.put("/{project_id}/presentation", response_model_exclude_unset=True)
def put_project_presentation(
    project_id: ProjectName,
    body: StudioPresentationWrite,
    request: Request,
    response: Response,
) -> StudioProjectSnapshot:
    return _project_response(
        response, lambda: request.app.state.project_folders.write_presentation(project_id, body)
    )


@router.get("")
def list_projects(request: Request, response: Response) -> StudioProjectList:
    launcher = request.app.state.launcher
    opened = launcher.folders() if launcher is not None else None
    projects = _project_response(response, lambda: request.app.state.project_folders.list_projects(
        opened.folders if opened is not None else (), open_folder=opened is not None and opened.dialog,
    ))
    if opened is not None:
        projects.projects = [
            entry.model_copy(update={"location": opened.locations[entry.project_id]})
            if entry.project_id in opened.locations else entry
            for entry in projects.projects
        ]
    return projects


@router.post("", status_code=201, response_model_exclude_unset=True)
def new_project(body: StudioProjectNew, request: Request, response: Response) -> StudioProjectDocument:
    document = _project_response(response, lambda: request.app.state.project_folders.new(body.name, example=body.example))
    response.headers["Location"] = request.url_for(
        "open_project", project_id=document.snapshot.project_id
    ).path
    return document


@router.post(
    "/{project_id}/loaded-models/import", status_code=201,
    responses={422: {"model": StudioLoadedModelImportResult}},
)
def import_model_archive(
    project_id: ProjectName, query: Annotated[StudioLoadedModelImportQuery, Query()],
    raw: Annotated[bytes, Body(media_type="application/octet-stream")],
    request: Request, response: Response,
) -> StudioLoadedModelImportResult:
    from feedbax.web.services.loaded_models import import_loaded_model

    result = _project_response(response, lambda: import_loaded_model(request.app.state.project_folders, project_id, query, raw))
    if result.root.status != "imported":
        response.status_code = 422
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
def open_project(project_id: ProjectName, request: Request, response: Response) -> StudioProjectOpened:
    cursor = studio_cursor(request.app.state.journal.cursor)

    def opened() -> StudioProjectOpened:
        document = request.app.state.project_folders.open(project_id)
        return StudioProjectOpened(configuration=document.configuration, snapshot=document.snapshot, cursor=cursor)

    return _project_response(response, opened)


@router.post("/{project_id}/rename", response_model_exclude_unset=True)
def rename_project(
    project_id: ProjectName, body: StudioProjectRename, request: Request, response: Response
) -> StudioProjectDocument:
    return _project_response(
        response, lambda: request.app.state.project_folders.rename(project_id, body)
    )


@router.post("/{project_id}/files", status_code=201, response_model_exclude_unset=True)
def create_project_file(
    project_id: ProjectName, body: StudioProjectCreateFiles, request: Request, response: Response,
) -> StudioProjectDocument:
    return _project_response(
        response, lambda: request.app.state.project_folders.create_files(project_id, body)
    )


@router.post("/{project_id}/files/read")
def read_project_files(
    project_id: ProjectName, body: StudioAuthoredFilesRead, request: Request, response: Response,
) -> StudioAuthoredFiles:
    return _project_response(response, lambda: request.app.state.project_folders.read_files(project_id, body))


@router.post("/{project_id}/members/name")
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


class FolderChanges(NamedTuple):
    revisions: list[StudioProjectRevision]
    """The folders whose saved revision changed."""
    unreadable: list[str]
    """The folders that could be read and now cannot."""


class ProjectRevisionWatch:
    """Reconcile one connection's folder revisions against current file observations."""

    def __init__(self, service: ProjectFolderService, folders: tuple[str, ...]) -> None:
        self._service = service
        self._folders = folders
        self._fingerprints: dict[str, object] = {}
        self._revisions: dict[str, StudioProjectRevision] = {}
        self._unreadable: set[str] = set()

    def changed(self) -> FolderChanges:
        revisions, unreadable = [], []
        for folder in self._folders:
            try:
                fingerprint = self._service.fingerprint(folder)
                if fingerprint == self._fingerprints.get(folder):
                    continue
                revision = self._service.revision(folder)
            except (ProjectFolderInvalid, OSError):
                self._fingerprints.pop(folder, None)
                if folder not in self._unreadable:
                    self._unreadable.add(folder)
                    unreadable.append(folder)
                continue
            self._unreadable.discard(folder)
            self._fingerprints[folder] = fingerprint
            if revision != self._revisions.get(folder):
                self._revisions[folder] = revision
                revisions.append(revision)
        return FolderChanges(revisions, unreadable)
