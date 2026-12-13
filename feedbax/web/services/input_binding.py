"""Bind a step's input for selected runs, stored where a field edit for those runs is stored."""

from pydantic import TypeAdapter

from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.model_edit import StepRuns, VariantRuns
from feedbax.contracts.project import SetProjectValue
from feedbax.contracts.project_inputs import InputBinding
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.studio_authoring import StudioInputBindingEdit, StudioInputBindingRequest
from feedbax.contracts.studio_project import AuthoredFileAddress, StudioProjectFilePatch
from feedbax.planner.project_plan import RunKey
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.project_location import ProjectFolderInvalid
from feedbax.web.services.trial_scope import _selection_file, selection_scope

_BINDING: TypeAdapter[InputBinding] = TypeAdapter(InputBinding)


def input_binding_edit(
    folders: ProjectFolderService, project_id: str, step_id: str, body: StudioInputBindingRequest,
) -> StudioInputBindingEdit:
    """The step file that binds ``body.role`` to ``body.binding`` for the selected runs.

    The whole step stores it in the step's inputs; one named sweep value in that value's patches; other runs in the
    sweep's exception for them, as the patch ``inputs.<role>``.
    """
    snapshot = folders.read(project_id, revision=body.revision)
    project = snapshot.project
    authored = project.steps.get(step_id)
    if authored is None:
        raise ProjectFolderInvalid(f"The project has no step {step_id!r}.")
    value = _BINDING.dump_python(body.binding, mode="json", by_alias=True, exclude_unset=True)
    address = AuthoredFileAddress(kind="step", id=step_id)
    raw = authored.model_dump(mode="json", by_alias=True, exclude_unset=True)
    if body.run is None or not body.rows:
        if body.rows or body.axes:
            raise ProjectFolderInvalid("Rows were given without the run they belong to.")
        inputs = raw.get("inputs")
        patch = (
            SetProjectValue(op="add", path=pointer(("inputs",)), value={body.role: value}) if inputs is None
            else SetProjectValue(op="replace" if body.role in inputs else "add", path=pointer(("inputs", body.role)), value=value)
        )
        return StudioInputBindingEdit(
            revision=snapshot.revision, files=[StudioProjectFilePatch(address=address, patches=[patch])],
        )
    if body.run.step != step_id:
        raise ProjectFolderInvalid("Select a run of the step whose input is bound.")
    key = RunKey(body.run.variant, body.run.step, body.run.row)
    plan = folders.read_plan(project_id, revision=snapshot.revision, source_runs=(key,), steps={(key.variant, key.step)}).plan
    scope = selection_scope(project, plan, key, tuple(body.rows), body.axes or None)
    if isinstance(scope, StepRuns | VariantRuns):
        raise ProjectFolderInvalid("An input is set for selected runs of the primary variant.")
    write = OverridePatch(path=f"inputs.{body.role}", value=value)
    return StudioInputBindingEdit(
        revision=snapshot.revision, files=[_selection_file(address, raw, authored, scope, [write])],
    )
