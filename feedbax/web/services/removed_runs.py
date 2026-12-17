"""Report the planned runs an authored edit takes out of the saved Plan."""

from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.web.services.authored_scope import preview_plan
from feedbax.contracts.studio_removed_runs import StudioRemovedRuns, StudioRemovedRunsRequest
from feedbax.web.services.project_folder import ProjectFolderService, preview_authored_files
from feedbax.project_location import ProjectFolderInvalid


def removed_runs(folders: ProjectFolderService, project_id: str, body: StudioRemovedRunsRequest) -> StudioRemovedRuns:
    project = folders.read(project_id, revision=body.revision).project
    # Until reach is a query of the plan, any planned run can be the one an edit takes out.
    settled = folders.read_plan(
        project_id, revision=body.revision, steps=folders.step_addresses(project_id, revision=body.revision),
    )
    try:
        candidate = preview_plan(folders, settled, preview_authored_files(project, body.files))
    except ValueError as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    after = {run.key: run.request_id for run in candidate.runs}
    return StudioRemovedRuns(revision=body.revision, runs=[
        StudioSavedTrainKey(variant=run.key.variant, step=run.key.step, row=run.key.row)
        for run in settled.plan.runs if after.get(run.key) != run.request_id
    ])
