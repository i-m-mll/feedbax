"""Resolve revision-bound authored stores for prepared and direct edits."""

from collections.abc import Collection, Sequence

from pydantic import JsonValue

from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.studio_authoring import StudioRunSelection, StudioTrainAuthoringRequest
from feedbax.contracts.studio_field import TrainFieldRequest
from feedbax.contracts.studio_scope import StoreKind, StudioStoreChoice
from feedbax.planner.compile_session import StepAt
from feedbax.planner.project_plan import ProjectPlan
from feedbax.project_folder import ProjectFolder, RevisionPlan, SettledProjectPlan
from feedbax.studio.selection import StoredEdit
from feedbax.project_location import ProjectFolderInvalid
from feedbax.project_folder import revision_changed
from feedbax.web.services.store_choice import EditStore, choose_store


def choose_authored_store[T](
    revision: str,
    intent: JsonValue,
    selection: Collection[RunKey],
    preferred: EditStore[T],
    alternatives: Sequence[EditStore[T]],
    choice: str | None,
) -> EditStore[T] | list[StudioStoreChoice]:
    result = choose_store(revision, intent, selection, preferred, alternatives, choice=choice)
    if result == "stale":
        raise revision_changed("project", revision)
    if result == "unavailable":
        raise ProjectFolderInvalid("The selection has no writable authored source.")
    return result


def selection_steps(plans: RevisionPlan, step: str, scope: StudioRunSelection | None) -> frozenset[StepAt]:
    """The steps `selected_edit_runs` reads the selection of ``step`` from."""
    if scope is not None and scope.run is not None:
        variant = scope.run.variant
    else:
        variant = plans.read(steps=()).plan.variants[0]
    return frozenset((variant, name) for name in {step, *(scope.chosen_steps if scope is not None else ())})


def selected_edit_runs(plan: ProjectPlan, step: str, scope: StudioRunSelection | None) -> frozenset[RunKey]:
    variant = plan.variants[0]
    if scope is not None and scope.run is not None:
        key = RunKey(scope.run.variant, scope.run.step, scope.run.row)
        if key.step != step or plan.row(key) is None:
            raise ProjectFolderInvalid("The selected runs changed.")
        variant = key.variant
    if scope is not None and scope.rows:
        runs = frozenset(RunKey(variant, step, row) for row in scope.rows)
        if any(plan.row(key) is None for key in runs):
            raise ProjectFolderInvalid("The selected runs changed.")
        return runs
    steps = {step, *(scope.chosen_steps if scope is not None else ())}
    return frozenset(row.key for row in plan.rows if row.key.variant == variant and row.key.step in steps)


def prepared_reach(
    folders: ProjectFolder, settled: SettledProjectPlan, project: Project, stored: StoredEdit,
    *, restrict_new_to: frozenset[RunKey] | None = None,
) -> frozenset[RunKey]:
    """The saved runs ``stored`` changes. A step it adds runs to is reached whole, or, with ``restrict_new_to``, in
    those of its runs, when they are of the step."""
    from feedbax.web.services.trial_scope import preview_stored

    if not stored.files and not stored.created:
        return frozenset()
    candidate = folders.candidate(settled, preview_stored(project, stored))
    reached = candidate.reach()
    saved = candidate.saved.plan
    new = frozenset(key for key in reached if saved.row(key) is None)
    restricted = restrict_new_to or frozenset()
    scoped = {(key.variant, key.step) for key in restricted}
    grown = {
        row.key for at in {(key.variant, key.step) for key in new} if (part := saved.parts.get(at)) is not None
        for row in part.rows if at not in scoped or row.key in restricted
    }
    return (reached - new) | grown


def choose_prepared_edit(
    plans: RevisionPlan, project: Project, selected: frozenset[RunKey],
    intent: JsonValue, choice: str | None,
    preferred: tuple[StoreKind, str, str, StoredEdit],
    alternatives: Sequence[tuple[StoreKind, str, str, StoredEdit]] = (),
    *, copies_selection: bool = False, retain_equivalent: bool = False,
) -> StoredEdit | list[StudioStoreChoice]:
    """Resolve the stores by their effect on runs. Authored conversions can retain an equivalent plan."""
    if not selected:
        if choice is not None:
            raise revision_changed("project", plans.revision)
        return preferred[3]
    # Which steps read what a store changes is read from the plan of every step.
    settled = plans.read(None, steps=plans.steps())
    options = [
        EditStore(kind, label, source, prepared_reach(
            plans.folders, settled, project, stored, restrict_new_to=selected if copies_selection else None,
        ), stored)
        for kind, label, source, stored in (preferred, *alternatives)
    ]
    if choice is None and not any(option.runs for option in options):
        return options[0].value if retain_equivalent else StoredEdit([])
    answer = choose_authored_store(plans.revision, intent, selected, options[0], options[1:], choice)
    return answer if isinstance(answer, list) else answer.value


def train_edit_store(
    plans: RevisionPlan, project: Project, step: str,
    body: StudioTrainAuthoringRequest | TrainFieldRequest, stored: StoredEdit,
    *, new_rows_for_selection: bool = False,
) -> StoredEdit | list[StudioStoreChoice]:
    if not stored.files and not stored.created and body.store_choice is None:
        return stored
    plan = plans.read(steps=selection_steps(plans, step, body)).plan
    selected = selected_edit_runs(plan, step, body)
    if body.run is not None and body.run.variant != plan.variants[0]:
        kind, label = "variant", "Variant"
    elif len(body.axes) == 1 and sum(map(len, body.axes.values())) == 1:
        kind, label = "sweep_value", "Sweep Value"
    elif body.rows:
        kind, label = "row_exception", "Selected Runs"
    else:
        kind, label = "whole_step", "Whole Step"
    edit = body.edit if isinstance(body, TrainFieldRequest) else body.class_sweep.edit if body.class_sweep else None
    return choose_prepared_edit(
        plans, project, selected,
        body.model_dump(mode="json", exclude={"store_choice"}), body.store_choice, (kind, label, step, stored),
        copies_selection=new_rows_for_selection,
        retain_equivalent=edit is not None and edit.kind in {"to_sweep", "to_list", "to_value"},
    )
