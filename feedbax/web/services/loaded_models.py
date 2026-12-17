"""Publish fitted native weights and export retained model products."""

from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError, ContentTreeRef
from feedbax.contracts.effective_success import last_checkpoint, success_content_ref
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID, ModelFitReport
from feedbax.contracts.identity import read_payload
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.model_checkpoint import SemanticModelEncoding
from feedbax.contracts.project import LoadedModelDocument
from feedbax.contracts.project_inputs import DocumentReference
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document
from feedbax.contracts.studio_loaded_model import (
    StudioLoadedModelDoesNotFit, StudioLoadedModelExportRequest, StudioLoadedModelImported,
    StudioLoadedModelImportQuery, StudioLoadedModelImportResult, StudioLoadedModelUnreadableArchive,
)
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.jobs import plan_attempt_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.method_checkpoint import read_method_checkpoint_manifest
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.refusal import (
    AttemptNotOfRow, AuthoredFileExists, CheckpointUnavailable, Place, Refused,
)
from feedbax.project_location import ProjectFolderInvalid
from feedbax.project_model_assets import (
    ModelAssetError, composed_loaded_model_projection, read_pinned_project_model, stage_project_archive,
)
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService


def import_loaded_model(
    folders: ProjectFolderService, project: str, query: StudioLoadedModelImportQuery, raw: bytes,
) -> StudioLoadedModelImportResult:
    from feedbax.compiler.model_document import complete_model_fields
    from feedbax.host.model_archive import UnreadableModelArchive

    authored = folders.read_authored_snapshot(project, revision=query.revision)
    read = authored.project.documents.get
    components = folders.registries.components
    reference = DocumentReference(document=query.model)
    if read(query.name) is not None:
        saved = compose_document(read, query.name, regions=folders.regions)
        if isinstance(saved, ProjectDiagnostic) or saved.schema_id != LOADED_MODEL_SCHEMA_ID:
            raise Refused(AuthoredFileExists(file=f"documents/{query.name}.json"))
        existing = LoadedModelDocument.model_validate(saved.payload)
        if existing.model != reference:
            raise Refused(AuthoredFileExists(file=f"documents/{query.name}.json"))
        try:
            model = read_pinned_project_model(
                authored.root, authored.store_path, existing.lower(),
                lambda: composed_loaded_model_projection(existing, read, folders.registries),
            )
        except (ModelAssetError, ArtifactBlobCustodyError) as error:
            raise ProjectFolderInvalid(str(error)) from error
    else:
        existing = None
        composed = compose_document(read, query.model, regions=folders.regions)
        if isinstance(composed, ProjectDiagnostic):
            raise ProjectFolderInvalid(composed.detail)
        if composed.schema_id != STORED_MODEL_DOCUMENT_SCHEMA_ID:
            raise ProjectFolderInvalid("Choose a Model document to fit the archive.")
        model = read_payload(StoredModelDocument, composed.payload).lower(components).with_keyed_root_ports()
        model = complete_model_fields(model, components)
    with stage_project_archive(raw, model, components) as (staging, staged):
        if isinstance(staged, ModelFitReport):
            if existing is not None:
                raise Refused(AuthoredFileExists(file=f"documents/{query.name}.json"))
            return StudioLoadedModelImportResult(StudioLoadedModelDoesNotFit(status="does_not_fit", report=staged))
        if isinstance(staged, UnreadableModelArchive):
            return StudioLoadedModelImportResult(StudioLoadedModelUnreadableArchive(
                status="unreadable_archive", path=staged.path, detail=staged.detail,
            ))
        payload = LoadedModelDocument.from_source(reference, staged)
        members = folders.publish_loaded_model(
            project, revision=query.revision, name=query.name, label=query.label, model=payload, staging=staging, raw_archive=raw,
        )
        return StudioLoadedModelImportResult(StudioLoadedModelImported(
            status="imported", document=query.name, members=members,
        ))


def export_loaded_model(
    plans: ProjectPlanService, project: str, body: StudioLoadedModelExportRequest,
) -> bytes:
    key = RunKey(body.key.variant, body.key.step, body.key.row)
    view = plans.read(project, revision=body.revision, source_runs=(key,), steps={(key.variant, key.step)})
    run = next((row for row in view.settled.plan.runs_of({(key.variant, key.step)}) if row.key == key), None)
    if run is not None and run.kind == "synthesize":
        if body.completed_updates is not None:
            raise ProjectFolderInvalid("A Synthesize model has no completed-update coordinate.")
        attempts = (*view.attempts_by_run.get(key, ()), *view.jobs.by_address.get(plan_attempt_key(key), ()))
        attempt = next((item for item in attempts if item.job_id == body.job_id and item.light_success is not None), None)
        if attempt is None or attempt.light_success.request.id.partition(":")[0] != "synthesize":
            raise Refused(AttemptNotOfRow(at=Place(variant=key.variant, step=key.step, row=key.row)))
        model, = attempt.light_success.products["model"]
        tree = success_content_ref(model.content)
        assert isinstance(tree, ContentTreeRef)
        store = ImmutableArtifactBlobProvider(view.settled.store_path)
        return _archive_bytes(store, tree, SemanticModelEncoding.model_validate(model.descriptor))
    if body.completed_updates is None:
        raise ProjectFolderInvalid("Choose a completed Train update to export.")
    if run is not None and run.kind != "train":
        run = None
    attempts = () if run is None else (*view.attempts_by_run.get(key, ()), *view.previous_train_attempts(run))
    attempt = next((item for item in attempts if item.job_id == body.job_id), None)
    if attempt is None:
        raise Refused(AttemptNotOfRow(at=Place(variant=key.variant, step=key.step, row=key.row)))
    if attempt.read().successful_receipt is not None:
        store = ImmutableArtifactBlobProvider(view.settled.store_path)
        published = SuccessView(store).read_attempt(attempt.job_id)
        if (
            published is not None and published.receipt.request.id == attempt.request_id
            and (terminal := last_checkpoint(published.receipt)) is not None
            and terminal.update == body.completed_updates
        ):
            model = terminal.model
            tree = success_content_ref(model.content)
            assert isinstance(tree, ContentTreeRef)
            return _archive_bytes(store, tree, SemanticModelEncoding.model_validate(model.descriptor))
    at = Place(variant=key.variant, step=key.step, row=key.row)
    try:
        checkpoint = plans.jobs.host.checkpoint_for_export(
            job_id=body.job_id, project=view.settled.project_id,
            manifest_root=str(view.settled.store_path), update=body.completed_updates,
        )
    except Refused as refused:
        raise Refused(*(refusal.within(at) for refusal in refused.refusals)) from refused
    if checkpoint is None:
        raise Refused(CheckpointUnavailable(at=at))
    published = PublishedTrainingCheckpoint.model_validate(checkpoint)
    manifest = read_method_checkpoint_manifest(published.checkpoint_root, published.pointer)
    store = ImmutableArtifactBlobProvider(view.settled.store_path)
    return _archive_bytes(store, manifest.model.tree, manifest.model.encoding)


def _archive_bytes(
    store: ImmutableArtifactBlobProvider, tree: ContentTreeRef, encoding: SemanticModelEncoding,
) -> bytes:
    from feedbax.host.model_archive import UnreadableModelArchive, export_model_archive

    archive = export_model_archive(store, tree, encoding)
    if isinstance(archive, UnreadableModelArchive):
        raise ProjectFolderInvalid(f"{archive.path}: {archive.detail}")
    return archive
