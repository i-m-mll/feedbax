"""Report the planned runs an authored edit takes out of the saved Plan."""

from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.contracts.studio_removed_runs import StudioRemovedRuns, StudioRemovedRunsRequest
from feedbax.web.services.project_folder import ProjectFolderService, preview_authored_files
from feedbax.project_location import ProjectFolderInvalid


def removed_runs(folders: ProjectFolderService, project_id: str, body: StudioRemovedRunsRequest) -> StudioRemovedRuns:
    """The saved runs whose request the edit changes: those of the steps that read what it changes, and of the steps
    that read theirs."""
    project = folders.read(project_id, revision=body.revision).project
    # Which steps read what the edit changes is read from the plan of every step.
    settled = folders.read_plan(
        project_id, revision=body.revision, steps=folders.step_addresses(project_id, revision=body.revision),
    )
    try:
        candidate = folders.candidate(settled, preview_authored_files(project, body.files))
    except ValueError as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    saved = settled.plan
    steps = candidate.request_steps()
    after = candidate.plan(steps)
    return StudioRemovedRuns(revision=body.revision, runs=[
        StudioSavedTrainKey(variant=run.key.variant, step=run.key.step, row=run.key.row)
        for at, part in saved.parts.items() if at in steps for run in part.runs
        if (other := after.row(run.key)) is None or getattr(other, "request_id", None) != run.request_id
    ])
