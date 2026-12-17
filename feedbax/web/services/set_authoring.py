"""Make runs from a selection, and move a step's axis between inline values and a Set document."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import count
from typing import Any

from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.expression_storage import lower_expression
from feedbax.contracts.project_resolution import diagnostic_refusal
from feedbax.contracts.project import Project, RootDocument, RunBase, StepBase, member_name, step_set_fields
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.project_resolution import ProjectDiagnostic, ResolutionCode
from feedbax.planner.project_plan import RunKey, _sweep_problem
from feedbax.contracts.project_sweep import (
    DEFAULT_SWEEP_ROW, CooccurringSetTrials, ListedSetTrials, ManualCombination, NamedAxis, SetAxis,
    SweepExpansionError, TrialSetField, WeightedSetTrials, numbered_run_name, patched_set_fields,
)
from feedbax.contracts.set_document import (
    SET_DOCUMENT_SCHEMA_ID, SetMisfit, SetEntry, axis_from_set, check_fit, entry_pointer,
    MODELS_DIFFER, ModelsDiffer, StepModel, read_set, resolve_set_axes, set_from_axis, sets_offered, step_model, step_training,
)
from feedbax.contracts.studio_project import (
    AuthoredFileAddress, CreateNamedDocument, RemoveProjectValue, StudioProjectFilePatch,
)
from feedbax.contracts.step_kinds import STEP_KINDS
from feedbax.contracts.studio_scope import StudioSetEntryRef
from feedbax.contracts.studio_sets import (
    AddSetEntry, ApplySet, DuplicateRun, InlineSet, NewSet, RemoveAxisValue, RemoveSetEntry, RenameSetVariable,
    SaveSet, SetEntryTask, SetFieldWeight, SetToField, SetToSweep, SetFieldSampling, RemoveSetField,
    StudioAxisValue, StudioMemberKey, StudioSetEdit, StudioSetEditRequest, StudioSetMemberValue, StudioSetMembers,
    StudioSetMembersRequest, StudioSetPlacedMember, StudioSetsOffered, StudioSetsOfferedRequest,
)
from feedbax.contracts.model_edit import ListedRuns
from feedbax.contracts.member_family import ExpandedFamilyMember, FamilyPositions, FamilyProblem, family_member_count
from feedbax.contracts.studio_trials import StudioSetEntryParts, StudioSetField, StudioSetFieldEntry
from feedbax.execution.trial_record import SetChoices
from feedbax.project_members import generated_name, new_document_name
from feedbax.web.services.authored_scope import (
    choose_authored_store, choose_prepared_edit, selected_edit_runs, selection_steps,
)
from feedbax.web.services.axis_values import axis_values, gather_axes
from feedbax.project_location import ProjectFolderInvalid
from feedbax.web.services.store_choice import EditStore
from feedbax.web.services.set_entries import add_named_entry, entry_edit, rename_variable
from feedbax.web.services.trial_scope import (
    StoredEdit, SweepValuesRuns, _composed, content_edits, file_value, selected_value, selection_scope,
    preview_stored, reached_steps, set_document_write, set_fields_file, set_readers, trial_uses_file,
)


def set_entry_member_count(id: str, entry: SetEntry) -> int | None:
    if entry.over is None:
        return None
    try:
        return family_member_count(id, entry)
    except FamilyProblem:
        return None  # Plan reports the invalid rule on the authored entry.


def trial_set_fields(
    project: Project, uses: Mapping[str, TrialSetField], set_name: str | None = None,
) -> list[StudioSetField]:
    """Uses of Sets in trials (a step's, or its runs'), of ``set_name`` alone when it is given, with each entry's
    weight and chance."""
    fields = []
    for axis, field in uses.items():
        if set_name is not None and field.axis.set != set_name:
            continue
        try:
            entries = read_set(project.documents.get, field.axis.set).entries
        except ValueError:
            continue
        sampling = field.sampling
        counts = {id: set_entry_member_count(id, entry) or 1 for id, entry in entries.items()}
        total = (
            sampling.weight_for(None) + sum(sampling.weight_for(id) * counts[id] for id in entries)
            if isinstance(sampling, WeightedSetTrials) else 0
        )
        rows = []
        if isinstance(sampling, WeightedSetTrials):
            none = sampling.weight_for(None)
            rows.append(StudioSetFieldEntry(entry=None, label=None, weight=none, chance=none / total if total else 0.0))
        for id, entry in entries.items():
            chance = None
            if isinstance(sampling, ListedSetTrials):
                weight = None
            elif isinstance(sampling, CooccurringSetTrials):
                parts = sampling.weight_for(id)
                weight = StudioSetEntryParts(on=parts.on, off=parts.off)
                chance = parts.on / (parts.on + parts.off) if parts.on + parts.off else 0.0
            else:
                weight = sampling.weight_for(id)
                chance = weight / total if total else 0.0
            rows.append(StudioSetFieldEntry(
                entry=id, label=entry.label, weight=weight, over=entry.over, combination=entry.combination,
                member_count=set_entry_member_count(id, entry), chance=chance,
            ))
        fields.append(StudioSetField(
            axis=axis, set=field.axis.set, sampling=sampling,
            condition=lower_expression(field.condition) if field.condition is not None else None, entries=rows,
        ))
    return fields


def trial_set_choices(project: Project, uses: Mapping[str, TrialSetField]) -> list[SetChoices]:
    """Each Set in ``uses``, a run's uses in trials, as the choices a trial can get of it; one member is bound when a
    trial's choice is read."""
    choices = []
    for axis, field in uses.items():
        try:
            entries = read_set(project.documents.get, field.axis.set).entries
            choices.append(SetChoices(axis, field.axis.set, isinstance(field.sampling, CooccurringSetTrials), entries))
        except (FamilyProblem, ValueError):
            continue
    return choices


def set_members(folders, project_id: str, body: StudioSetMembersRequest) -> StudioSetMembers:
    """The members of one family entry of a Set that lie in a range, or the one with a key, each bound alone."""
    project = folders.read(project_id, revision=body.revision).project
    try:
        entries = read_set(project.documents.get, body.set).entries
    except ValueError as error:
        raise ProjectFolderInvalid(str(error)) from error
    entry = entries.get(body.entry)
    if entry is None or entry.over is None:
        raise ProjectFolderInvalid(f"{body.entry} is not a family of the Set {body.set}.")
    try:
        positions = FamilyPositions(body.entry, entry)
        if isinstance(body.members, StudioMemberKey):
            ordinal = positions.ordinal(body.members.key)
            if ordinal is None:
                raise ProjectFolderInvalid(f"{body.members.key} is not a member of the family {body.entry}.")
            ordinals = range(ordinal, ordinal + 1)
        else:
            first = min(body.members.first, positions.count)
            stop = positions.count if body.members.count is None else min(positions.count, first + body.members.count)
            ordinals = range(first, stop)
        members = [_placed_member(ordinal, positions.at(ordinal)) for ordinal in ordinals]
    except FamilyProblem as error:
        raise ProjectFolderInvalid(str(error)) from error
    return StudioSetMembers(count=positions.count, members=members)


def _placed_member(ordinal: int, member: ExpandedFamilyMember[SetEntry]) -> StudioSetPlacedMember:
    return StudioSetPlacedMember(
        ordinal=ordinal, key=member.key, label=member.value.label, indices=dict(member.coordinate_names),
        variables=[
            StudioSetMemberValue(label=variable.label, value=variable.model_dump(mode="json")["value"])
            for variable in member.value.task_variables.values()
        ],
    )


def sets_offered_to(folders, project_id: str, body: StudioSetsOfferedRequest) -> StudioSetsOffered:
    project = folders.read(project_id, revision=body.revision).project
    if body.step not in project.steps:
        raise ProjectFolderInvalid(f"{body.step} is not a step of this project.")
    return StudioSetsOffered(sets=list(sets_offered(project, body.step)))


def set_edit(folders, project_id: str, body: StudioSetEditRequest) -> StudioSetEdit:
    regions = folders.regions
    components = folders.registries.components
    project = folders.read(project_id, revision=body.revision).project
    command = body.command
    step = command.run.step if isinstance(command, DuplicateRun) and command.run else getattr(command, "step", None)
    if step not in project.steps:
        raise ProjectFolderInvalid(f"{step} is not a step of this project.")
    selected = None
    added = None
    diagnoses = []
    if isinstance(command, DuplicateRun):
        stored, selected = _duplicate_run(folders, project_id, body.revision, project, command)
    elif isinstance(command, SaveSet):
        stored = _save_set(project, command)
    elif isinstance(command, InlineSet):
        stored, diagnoses = _inline_set(project, command)
    elif isinstance(command, ApplySet):
        stored = _apply_set(project, command, components, _trial_uses(folders, project_id, project, step, body))
    elif isinstance(command, NewSet):
        stored = _new_set(project, command, _trial_uses(folders, project_id, project, step, body))
    elif isinstance(command, SetToField | SetToSweep):
        stored = _move_set(project, command, components)
    elif isinstance(command, SetFieldWeight):
        stored = _set_field_weight(project, command, _trial_uses(folders, project_id, project, step, body))
    elif isinstance(command, SetFieldSampling):
        stored = _set_field_sampling(project, command, _trial_uses(folders, project_id, project, step, body))
    elif isinstance(command, RemoveSetField):
        stored = _remove_set_field(project, command, _trial_uses(folders, project_id, project, step, body))
    elif isinstance(command, AddSetEntry) and command.set is not None:
        stored, key = add_named_entry(project, command, regions=regions)
        added = StudioSetEntryRef(set=command.set, entry=key)
    elif isinstance(command, AddSetEntry):
        stored, selected = _add_set_entry(project, command, regions=regions)
    elif isinstance(command, SetEntryTask):
        stored = _set_entry_task(project, command, regions=regions)
    elif isinstance(command, RenameSetVariable):
        stored = rename_variable(project, command, regions=regions)
    elif isinstance(command, RemoveAxisValue):
        stored = _remove_value(project, command, regions=regions)
    else:
        stored, key = entry_edit(project, command, folders.registries.expression_functions, regions=regions)
        added = StudioSetEntryRef(set=command.set, entry=key) if key is not None else None
    if isinstance(command, NewSet) and command.use is None:
        result = stored
    else:
        result = _set_store(folders, project_id, project, step, body, stored)
    if isinstance(result, list):
        return StudioSetEdit(revision=body.revision, files=[], store_choices=result)
    if isinstance(command, RemoveSetEntry | RemoveAxisValue):
        result = result.then(_weights_dropped(preview_stored(project, result)))
    if isinstance(command, AddSetEntry | ApplySet | RemoveAxisValue | SaveSet):
        preview = preview_stored(project, result)
        sweep = preview.steps[step].sweep
        if sweep is not None:
            if isinstance(command, ApplySet):
                previous = project.steps[step].sweep
                names = sweep.axes.keys() - (previous.axes.keys() if previous is not None else set())
            else:
                names = {command.axis}
            affected = sweep.model_copy(update={"axes": {name: axis for name, axis in sweep.axes.items() if name in names}})
            try:
                try:
                    model = step_model(preview, step)
                except ModelsDiffer as error:
                    raise ModelsDiffer(f"sweep.axes.{min(names)}.set") from error
                resolve_set_axes(affected, preview.documents.get, model, step_training(preview, step))
            except SweepExpansionError as error:
                diagnoses.append(_sweep_problem(error, step=step))
    return StudioSetEdit(
        revision=body.revision, files=result.files, created=list(result.created), selected=selected, entry=added,
        problems=[diagnostic_refusal(problem, declaration="") for problem in diagnoses],
    )


def _set_store(folders, project_id: str, project: Project, step: str, body: StudioSetEditRequest, stored: StoredEdit):
    command = body.command
    regions = folders.regions
    plans = folders.revision_plan(project_id, body.revision)
    scope = body.selection or (command if isinstance(command, DuplicateRun) else None)
    attached = reached_steps(project, {step})
    plan = plans.read(steps=selection_steps(plans, step, scope) | plans.steps(attached)).plan
    selected = selected_edit_runs(plan, step, scope)
    intent = body.model_dump(mode="json", exclude={"store_choice"})
    if isinstance(command, SaveSet | InlineSet | SetToField | SetToSweep):
        reached = frozenset(row.key for row in plan.rows if row.key.step in attached)
        if not selected and body.store_choice is None:
            return stored
        result = choose_authored_store(
            body.revision, intent, selected, EditStore("whole_step", "Whole Step", step, reached, stored),
            (), body.store_choice,
        )
        return result if isinstance(result, list) else result.value
    if isinstance(command, RemoveAxisValue) and (body.selection is None or not body.selection.rows):
        selected = frozenset(
            row.key for row in plan.rows if row.key in selected and row.axis_keys.get(command.axis) == command.value
        )
        if not selected:
            raise ProjectFolderInvalid("The selected axis value changed.")
    names = {
        file.address.id for file in stored.files if file.address.kind == "document"
        and project.documents[file.address.id].schema_id == SET_DOCUMENT_SCHEMA_ID
    }
    alternatives = []
    if names:
        content = preview_stored(project, stored)
        chosen = {key.step for key in selected} or {step}
        narrow = stored
        for name in sorted(names):
            readers = set_readers(project, name)
            targets = chosen & readers
            if not targets or targets == readers:
                continue
            edits = content_edits(_composed(project, name, regions=regions), _composed(content, name, regions=regions))
            narrowed = set_document_write(project, name, edits, targets, regions=regions)
            narrow = StoredEdit(
                [file for file in narrow.files if file.address.id != name
                 and (file.address.kind != "step" or file.address.id in targets)],
                narrow.created,
            ) + narrowed
        if narrow != stored:
            alternatives.append(("selected_readers", "Selected Readers", ",".join(sorted(names)), narrow))
    kind, label = ("set_entry", "Set Entry") if names else ("whole_step", "Whole Step")
    return choose_prepared_edit(
        plans, project, selected,
        intent, body.store_choice,
        (kind, label, ",".join(sorted(names)) or step, stored), alternatives,
        reader_steps=frozenset().union(*(set_readers(project, name) for name in names)),
        copies_selection=isinstance(command, DuplicateRun),
        retain_equivalent=isinstance(command, SetFieldWeight | SetFieldSampling) or bool(names),
    )


def _step_raw(project: Project, step: str) -> tuple[AuthoredFileAddress, dict[str, Any]]:
    return (
        AuthoredFileAddress(kind="step", id=step),
        project.steps[step].model_dump(mode="json", by_alias=True, exclude_unset=True),
    )


def _authored_axis(project: Project, step: str, axis: str):
    sweep = project.steps[step].sweep
    found = sweep.axes.get(axis) if sweep is not None else None
    if found is None:
        raise ProjectFolderInvalid(f"{axis} is not an axis authored on {member_name(project.steps, step)}.")
    return found


def _with_axes(address, raw, axes: dict[str, Any]) -> StudioProjectFilePatch:
    sweep = {name: value for name, value in (raw.get("sweep") or {}).items() if name != "axes"}
    if axes:
        sweep["axes"] = axes
    if sweep:
        return file_value(address, raw, ("sweep",), sweep)
    return StudioProjectFilePatch(address=address, patches=[RemoveProjectValue(op="remove", path="/sweep")])


def _copy_key(value: str, taken) -> str:
    """The first free ``<base>-N`` for a copy of ``value``, whose base is ``value`` without its suffix."""
    base = re.sub(r"-\d+$", "", value) or value
    return generated_name(base, lambda key: key == base or taken(key))


def _next_run_name(values: dict[str, Any]) -> str:
    used = {entry.get("label") for entry in values.values() if entry is not None}
    return next(name for number in count(2) if (name := numbered_run_name(number)) not in used)


def _divided(row: str, axis: str, value: str) -> str:
    """The id of the row an optional axis adds beside ``row`` for ``value``."""
    parts = [] if row == DEFAULT_SWEEP_ROW else row.split("--")
    return "--".join(sorted([*parts, f"{axis}={value}"], key=lambda part: part.partition("=")[0]))


def _recolumned(row: str, axis: str, value: str, copy: str) -> str:
    """The id of ``row`` with its value ``value`` on ``axis`` replaced by ``copy``."""
    return "--".join(f"{axis}={copy}" if part == f"{axis}={value}" else part for part in row.split("--"))


def _kept_rows(rows, axis: str) -> set[str]:
    """The rows an optional axis applies to: each is kept with no value on the axis, beside its copies."""
    ids = {row.key.row for row in rows}
    return {
        row.key.row for row in rows if axis not in row.coordinates and any(
            other.coordinates.get(axis) is not None and _divided(row.key.row, axis, other.coordinates[axis].value_id)
            == other.key.row for other in rows
        )
    } & ids


def _exceptions_copied(sweep: dict[str, Any], copies: dict[str, str]) -> dict[str, Any]:
    """The step's exceptions, each that names an original row by id also naming its copy."""
    exceptions = {}
    for name, exception in sweep.get("exceptions", {}).items():
        where = (exception or {}).get("where") or {}
        if where.get("rows"):
            named = [*where["rows"], *(copies[row] for row in where["rows"] if row in copies)]
            exception = exception | {"where": where | {"rows": list(dict.fromkeys(named))}}
        exceptions[name] = exception
    return exceptions


def _entry_copied(project: Project, name: str, readers, value: str, copy: str) -> list[StudioProjectFilePatch]:
    """Each reader of the set ``name`` with its own exceptions naming the copy of entry ``value`` beside its original."""
    axes = {
        axis for step in readers if (sweep := project.steps[step].sweep) is not None
        for axis, read in sweep.axes.items() if isinstance(read, SetAxis) and read.set == name
    }
    files = []
    for step in sorted(readers):
        address, raw = _step_raw(project, step)
        sweep = raw.get("sweep") or {}
        rows = {
            row for exception in sweep.get("exceptions", {}).values()
            for row in ((exception or {}).get("where") or {}).get("rows") or ()
        }
        copies = {
            row: copied for row in rows for axis in axes
            if (copied := _recolumned(row, axis, value, copy)) != row
        }
        if copies:
            files.append(_with_sweep(address, raw, sweep, copies))
    return files


def _with_sweep(address, raw, sweep: dict[str, Any], copies: dict[str, str]) -> StudioProjectFilePatch:
    exceptions = _exceptions_copied(sweep, copies)
    return file_value(address, raw, ("sweep",), sweep | ({"exceptions": exceptions} if exceptions else {}))


def _duplicate_run(folders, project_id, revision, project: Project, command: DuplicateRun):
    """Copy each selected run: a value is added to an axis, and no existing run changes its id."""
    if command.run is None:
        raise ProjectFolderInvalid("Duplicate Run names a run of the step.")
    key = RunKey(command.run.variant, command.run.step, command.run.row)
    plan = folders.read_plan(project_id, revision=revision, steps={(key.variant, key.step)}).plan
    stored, value, _ = copied_runs(
        project, plan, key, tuple(command.rows), command.axes or None, regions=folders.regions,
    )
    return stored, value


def copied_runs(
    project: Project, plan, key: RunKey, chosen: tuple[str, ...] = (), axes=None,
    patches: dict[str, Any] | None = None, *, regions: StoredRegionResolver,
) -> tuple[StoredEdit, StudioAxisValue, dict[str, str]]:
    """The edit Duplicate Run makes for ``chosen`` rows of ``key``'s step (``key``'s row when none), with ``patches`` on
    the value it adds; the value; and each copied row's copy."""
    if key.variant != plan.variants[0]:
        raise ProjectFolderInvalid("Duplicate Run is made in the default variant.")
    step = key.step
    rows = [row for row in plan.rows if (row.key.variant, row.key.step) == (key.variant, step)]
    ids = {row.key.row for row in rows}
    if key.row not in ids:
        raise ProjectFolderInvalid("The selected run no longer belongs to this step.")
    selected = set(chosen) or {key.row}
    whole = not chosen or selected == ids
    scope = None if whole else selection_scope(project, plan, key, chosen, axes)
    named = selected_value(project, step, scope) if scope is not None else None
    address, raw = _step_raw(project, step)
    sweep = raw.get("sweep") or {}
    axes_raw = sweep.get("axes", {})
    changes = {"patches": patches} if patches else {}
    if named is not None and named.set is not None:
        if patches:
            raise ProjectFolderInvalid("A run of a Set entry takes its changes in the Set.")
        content = _composed(project, named.set, regions=regions)
        entries = content["entries"]
        copy = _copy_key(named.value, entries.__contains__)
        entry = entries[named.value] | {"label": _next_run_name(entries)}
        edits = content_edits(content, content | {"entries": entries | {copy: entry}})
        readers = set_readers(project, named.set)
        stored = set_document_write(project, named.set, edits, readers, regions=regions)
        stored = stored.then(_entry_copied(project, named.set, readers, named.value, copy))
        copies = {row: _recolumned(row, named.axis, named.value, copy) for row in selected}
        return stored, StudioAxisValue(axis=named.axis, value=copy), copies
    if named is not None:
        values = axes_raw[named.axis]["values"]
        copy = _copy_key(named.value, values.__contains__)
        value = values[named.value] or {}
        value = value | {"label": _next_run_name(values)}
        if patches:
            value["patches"] = value.get("patches", {}) | patches
        copies = {row: _recolumned(row, named.axis, named.value, copy) for row in selected}
        updated = sweep | {"axes": axes_raw | {named.axis: axes_raw[named.axis] | {"values": values | {copy: value}}}}
        return (
            StoredEdit([_with_sweep(address, raw, updated, copies)]), StudioAxisValue(axis=named.axis, value=copy), copies,
        )
    authored = project.steps[step].sweep
    if authored is not None and isinstance(authored.combination, ManualCombination) or sweep.get("rows"):
        raise ProjectFolderInvalid("Duplicate Run needs a sweep whose axes are crossed.")
    for name, axis in (authored.axes.items() if authored is not None else ()):
        if isinstance(axis, NamedAxis | SetAxis) and axis.optional and selected == _kept_rows(rows, name):
            if isinstance(axis, SetAxis) and patches:
                raise ProjectFolderInvalid("A run of a Set entry takes its changes in the Set.")
            return _optional_value_added(project, address, raw, name, axis, selected, changes, regions=regions)
    # The step's runs may also vary along axes it takes from its base; a new axis of the same name would redefine one.
    taken = {axis.id for axis in gather_axes(rows)[0]} | set(axes_raw)
    name = generated_name("run", taken.__contains__)
    value = generated_name(name, name.__eq__)
    axis: dict[str, Any] = {"values": {value: {"label": numbered_run_name(2)} | changes}, "optional": True}
    if isinstance(scope, SweepValuesRuns):
        axis["where"] = {"rule": scope.rule}
        values = axis_values(rows)
        picked = {
            row.key.row for row in rows
            if all(values.get((row.key, other)) in chosen for other, chosen in scope.axes.items())
        }
    elif isinstance(scope, ListedRuns):
        axis["where"] = {"rows": sorted(set(scope.rows))}
        picked = set(scope.rows)
    elif scope is not None:
        raise ProjectFolderInvalid("Duplicate Run is made for runs of the default variant.")
    else:
        picked = ids
    copies = {row: _divided(row, name, value) for row in picked}
    updated = sweep | {"axes": axes_raw | {name: axis}}
    return StoredEdit([_with_sweep(address, raw, updated, copies)]), StudioAxisValue(axis=name, value=value), copies


def _optional_value_added(
    project: Project, address, raw, name: str, axis, kept: set[str], changes: dict[str, Any], *,
    regions: StoredRegionResolver,
):
    """Another copy of the rows an optional axis applies to: a value with ``changes``."""
    sweep = raw["sweep"]
    if isinstance(axis, SetAxis):
        stored, added_value = _insert_set_entry(project, name, axis.set, regions=regions)
        return stored, added_value, {row: _divided(row, name, added_value.value) for row in kept}
    values = sweep["axes"][name]["values"]
    value = generated_name(name, lambda key: key == name or key in values)
    added = values | {value: {"label": _next_run_name(values)} | changes}
    updated = sweep | {"axes": sweep["axes"] | {name: sweep["axes"][name] | {"values": added}}}
    copies = {row: _divided(row, name, value) for row in kept}
    return StoredEdit([_with_sweep(address, raw, updated, copies)]), StudioAxisValue(axis=name, value=value), copies


def _insert_set_entry(
    project: Project, axis: str, name: str, *, regions: StoredRegionResolver,
) -> tuple[StoredEdit, StudioAxisValue]:
    content = _composed(project, name, regions=regions)
    entries = content["entries"]
    value = generated_name(axis, lambda key: key == axis or key in entries)
    entry = {"label": _next_run_name(entries), "differences": {}}
    edits = content_edits(content, content | {"entries": entries | {value: entry}})
    return (
        set_document_write(project, name, edits, set_readers(project, name), regions=regions),
        StudioAxisValue(axis=axis, value=value),
    )


def _add_set_entry(
    project: Project, command: AddSetEntry, *, regions: StoredRegionResolver,
) -> tuple[StoredEdit, StudioAxisValue]:
    axis = _authored_axis(project, command.step, command.axis)
    if not isinstance(axis, SetAxis):
        raise ProjectFolderInvalid(f"{command.axis} reads no Set.")
    return _insert_set_entry(project, command.axis, axis.set, regions=regions)


def _set_entry_task(project: Project, command: SetEntryTask, *, regions: StoredRegionResolver) -> StoredEdit:
    if command.set is not None:
        return prepare_set_entry_task(project, command.set, command, regions=regions)
    assert command.axis is not None
    field = step_set_fields(project.steps, command.step).get(command.axis) or dict(
        patched_set_fields(project.steps[command.step].sweep),
    ).get(command.axis)
    axis = field.axis if field is not None else _authored_axis(project, command.step, command.axis)
    if not isinstance(axis, SetAxis):
        raise ProjectFolderInvalid(f"{command.axis} reads no Set.")
    return prepare_set_entry_task(project, axis.set, command, regions=regions)


def prepare_set_entry_task(
    project: Project, name: str, command: SetEntryTask, chosen=None, *, regions: StoredRegionResolver,
) -> StoredEdit:
    content = _composed(project, name, regions=regions)
    entries = content["entries"]
    if command.entry not in entries:
        raise ProjectFolderInvalid("That Set entry is no longer available.")
    additions = command.model_dump(
        mode="json", include={"task_variables", "task_links"}, exclude_none=True, exclude_unset=True,
    )
    entry = SetEntry.model_validate(entries[command.entry] | additions)
    changed = content | {"entries": entries | {command.entry: entry.model_dump(mode="json", exclude_unset=True)}}
    return set_document_write(
        project, name, content_edits(content, changed), set_readers(project, name) if chosen is None else chosen,
        regions=regions,
    )


def _set_model(project: Project, step: str) -> StepModel:
    """The Model a Set made or inlined on ``step`` is read against; refused when the step reads none or several."""
    try:
        model = step_model(project, step)
    except ModelsDiffer as error:
        raise ProjectFolderInvalid(f"{member_name(project.steps, step)}: {MODELS_DIFFER}") from error
    if model is None:
        raise ProjectFolderInvalid(f"{member_name(project.steps, step)} reads no Model document of its own.")
    return model


def _save_set(project: Project, command: SaveSet) -> StoredEdit:
    axis = _authored_axis(project, command.step, command.axis)
    if not isinstance(axis, NamedAxis):
        raise ProjectFolderInvalid("Only an axis of named values is saved as a set.")
    model = _set_model(project, command.step)
    try:
        document = set_from_axis(axis, model[0], train=project.steps[command.step].kind == "train")
    except ValueError as error:
        raise ProjectFolderInvalid(
            f"Only changes of the Model or of a Train step's training are saved as a Set: {diagnostic_detail(error)}",
        ) from error
    name = new_document_name(project.documents, SET_DOCUMENT_SCHEMA_ID)
    created = CreateNamedDocument(kind="document", id=name.id, document=RootDocument(
        schema=SET_DOCUMENT_SCHEMA_ID, label=name.label, payload=document.model_dump(mode="json", exclude_unset=True),
    ))
    address, raw = _step_raw(project, command.step)
    reading = (
        {"set": name.id} | ({"where": axis.where.model_dump(mode="json")} if axis.where is not None else {})
        | ({"optional": True} if axis.optional else {}) | ({"label": axis.label} if axis.label is not None else {})
    )
    file = file_value(address, raw, ("sweep", "axes", command.axis), reading)
    return StoredEdit([file], (created,))


def _inline_set(project: Project, command: InlineSet) -> tuple[StoredEdit, list[ProjectDiagnostic]]:
    axis = _authored_axis(project, command.step, command.axis)
    if not isinstance(axis, SetAxis):
        raise ProjectFolderInvalid(f"{command.axis} reads no set.")
    model = _set_model(project, command.step)
    try:
        document = read_set(project.documents.get, axis.set)
        if not document.entries:
            raise ValueError(f"{member_name(project.documents, axis.set)} has no entries to inline.")
        inline = axis_from_set(document, *model, axis.where, training=step_training(project, command.step))
        inline.optional = axis.optional
    except ValueError as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    address, raw = _step_raw(project, command.step)
    file = file_value(address, raw, ("sweep", "axes", command.axis), inline.model_dump(mode="json", exclude_unset=True))
    problems = []
    try:
        check_fit(document, model[1])
    except SetMisfit as error:
        target = next(path for path in inline.values[error.entry].patches if entry_pointer(model[0], path) == error.path)
        problems.append(ProjectDiagnostic(
            ResolutionCode.INVALID_SWEEP, f"sweep.axes.{command.axis}", str(error), step=command.step,
            authored_file=f"steps/{command.step}.json",
            authored_path=pointer(("sweep", "axes", command.axis, "values", error.entry, "patches", target)),
        ))
    return StoredEdit([file]), problems


@dataclass(frozen=True)
class _TrialUses:
    """The Sets the selected runs use in trials, as the first of them has them, and how a change to them is stored:
    in the step's ``set_fields`` for the step, else as sweep patches for the selected axis value, values or rows."""

    uses: dict[str, TrialSetField]
    write: Callable[[Mapping[str, TrialSetField]], StoredEdit]
    names: frozenset[str] = frozenset()
    """Names of uses that sweep patches of the step write, which a new use does not take."""


def _trial_uses(folders, project_id: str, project: Project, step: str, body: StudioSetEditRequest) -> _TrialUses:
    names = frozenset(name for name, _ in patched_set_fields(project.steps[step].sweep))
    selection = body.selection
    if selection is None or selection.run is None or not selection.rows:
        return _TrialUses(
            step_set_fields(project.steps, step), lambda uses: StoredEdit([set_fields_file(project, step, uses)]), names,
        )
    key = RunKey(selection.run.variant, selection.run.step, selection.run.row)
    plan = folders.read_plan(project_id, revision=body.revision, steps={(key.variant, key.step)}).plan
    if key.step != step or plan.row(key) is None:
        raise ProjectFolderInvalid("The selected runs changed.")
    scope = selection_scope(project, plan, key, tuple(selection.rows), selection.axes or None)
    return _TrialUses(
        dict(plan.run_set_fields(key)), lambda uses: trial_uses_file(project, plan, key, scope, uses, regions=folders.regions), names,
    )


def _apply_set(project: Project, command: ApplySet, components, trial: _TrialUses) -> StoredEdit:
    document = project.documents.get(command.set)
    if (
        document is None or document.schema_id != SET_DOCUMENT_SCHEMA_ID
        or not STEP_KINDS[project.steps[command.step].kind].sets_across_runs
    ):
        name, step = member_name(project.documents, command.set), member_name(project.steps, command.step)
        raise ProjectFolderInvalid(f"{step} cannot use the Set {name}.")
    return _use_set(project, command.step, command.set, command.use, components, trial)


def _use_set(project: Project, step: str, name: str, use: str, components, trial: _TrialUses) -> StoredEdit:
    address, raw = _step_raw(project, step)
    if use == "across_runs":
        axes = (raw.get("sweep") or {}).get("axes", {})
        axis = generated_name(name, axes.__contains__)
        return StoredEdit([_with_axes(address, raw, axes | {axis: {"set": name}})])
    if not STEP_KINDS[project.steps[step].kind].sets_in_trials:
        raise ProjectFolderInvalid("Only a Train or Evaluate step uses a Set in its trials.")
    _refuse_between_runs(project, step, name, components)
    fields = trial.uses
    axes = (raw.get("sweep") or {}).get("axes", {})
    axis = generated_name(name, lambda key: key in fields or key in axes or key in trial.names)
    field = TrialSetField(axis=SetAxis(set=name), sampling=WeightedSetTrials(kind="weighted"))
    return trial.write(fields | {axis: field})


def _refuse_between_runs(project: Project, step: str, name: str, components) -> None:
    from feedbax.web.services.set_view import entries_between_runs

    labels = entries_between_runs(project, step, name, components)
    if labels:
        raise ProjectFolderInvalid(
            f"{', '.join(labels)} change{'s' if len(labels) == 1 else ''} the Model or training between runs, so "
            f"{member_name(project.documents, name)} cannot be used in trials.",
        )


def _new_set(project: Project, command: NewSet, trial: _TrialUses) -> StoredEdit:
    name = new_document_name(project.documents, SET_DOCUMENT_SCHEMA_ID)
    created = CreateNamedDocument(kind="document", id=name.id, document=RootDocument(
        schema=SET_DOCUMENT_SCHEMA_ID, label=name.label, payload={"entries": {}},
    ))
    if command.use is None:
        return StoredEdit([], (created,))
    used = _use_set(preview_stored(project, StoredEdit([], (created,))), command.step, name.id, command.use, None, trial)
    return StoredEdit(used.files, (created,))


def _weights_dropped(project: Project) -> list[StudioProjectFilePatch]:
    """Remove each weight a step gives an entry that the Set it uses in trials no longer has."""
    files = []
    for step, authored in project.steps.items():
        patches = []
        for axis, field in authored.set_fields.items():
            weights = getattr(field.sampling, "weights", None) if field is not None else None
            if not weights:
                continue
            try:
                entries = read_set(project.documents.get, field.axis.set).entries
            except ValueError:
                continue
            patches.extend(
                RemoveProjectValue(op="remove", path=pointer(("set_fields", axis, "sampling", "weights", entry)))
                for entry in weights if entry not in entries
            )
        if patches:
            files.append(StudioProjectFilePatch(address=AuthoredFileAddress(kind="step", id=step), patches=patches))
    return files


def _move_set(project: Project, command: SetToField | SetToSweep, components) -> StoredEdit:
    step = project.steps[command.step]
    address, raw = _step_raw(project, command.step)
    field_sets = step_set_fields(project.steps, command.step)
    axes = dict((raw.get("sweep") or {}).get("axes", {}))
    if isinstance(command, SetToField):
        axis = _authored_axis(project, command.step, command.axis)
        if not STEP_KINDS[step.kind].sets_in_trials or not isinstance(axis, SetAxis):
            raise ProjectFolderInvalid("Only a Train or Evaluate step uses a Set in its trials.")
        if command.axis in field_sets:
            raise ProjectFolderInvalid("This step already uses the Set in its trials.")
        sweep = step.sweep
        assert sweep is not None
        if axis.where is not None or sweep.combination not in (None, "cross") or any(sweep.rows.values()):
            raise ProjectFolderInvalid(
                "The Set's runs are chosen by a condition or combined with other runs by Zip, so its entries cannot "
                "be moved into trials.",
            )
        _refuse_between_runs(project, command.step, axis.set, components)
        coordinates = (f"{command.axis}=",)
        if any(
            exception is not None and (
                any(part.startswith(coordinates) for part in key.split("--"))
                or exception.where is not None
            )
            for key, exception in sweep.exceptions.items()
        ):
            raise ProjectFolderInvalid("Some of the Set's runs have changes of their own, which cannot move into trials.")
        field = TrialSetField(axis=axis, sampling=WeightedSetTrials(kind="weighted"))
        field_sets[command.axis] = field
        if isinstance(step.base, StepBase | RunBase):
            axes[command.axis] = None
        else:
            axes.pop(command.axis)
    else:
        if command.axis not in field_sets:
            raise ProjectFolderInvalid(f"{member_name(project.steps, command.step)} does not use this Set in its trials.")
        if axes.get(command.axis) is not None:
            raise ProjectFolderInvalid("This step's runs already vary along an axis of this name.")
        axes[command.axis] = field_sets.pop(command.axis).axis.model_dump(mode="json", exclude_unset=True)
    fields = set_fields_file(project, command.step, field_sets)
    sweep_file = _with_axes(address, raw, axes)
    return StoredEdit([fields.model_copy(update={"patches": [*fields.patches, *sweep_file.patches]})])


def _used_set_field(project: Project, step: str, axis: str, trial: _TrialUses) -> TrialSetField:
    """The use ``axis`` of a Set in the selected runs' trials."""
    field = trial.uses.get(axis)
    if not STEP_KINDS[project.steps[step].kind].sets_in_trials or field is None:
        raise ProjectFolderInvalid(f"{member_name(project.steps, step)} does not use this Set in its trials.")
    return field


def _with_sampling(project: Project, step: str, axis: str, sampling: dict[str, Any], trial: _TrialUses) -> StoredEdit:
    field = _used_set_field(project, step, axis, trial)
    changed = TrialSetField.model_validate(field.model_dump(mode="json", exclude_unset=True) | {"sampling": sampling})
    return trial.write(trial.uses | {axis: changed})


def _set_entries(project: Project, field: TrialSetField):
    try:
        return read_set(project.documents.get, field.axis.set).entries
    except ValueError as error:
        raise ProjectFolderInvalid(str(error)) from error


def _set_field_sampling(project: Project, command: SetFieldSampling, trial: _TrialUses) -> StoredEdit:
    """Set a use's sampling, keeping each entry's chance where the new sampling can hold it.

    Weighted to Co-occurring writes each entry's chance as On over On and Off. Co-occurring to Weighted writes each
    chance as the entry's part and the rest as None's; where the chances sum past one, None gets no part and the
    entries keep their proportions. Listed has no weights or Condition, and leaving it starts from equal parts.
    """
    field = _used_set_field(project, command.step, command.axis, trial)
    old = field.sampling
    if old.kind == command.sampling:
        return StoredEdit([])
    if command.sampling == "listed" and field.condition is not None:
        raise ProjectFolderInvalid("Listed gives every trial an entry, so it takes no Condition. Clear the Condition first.")
    sampling: dict[str, Any] = {"kind": command.sampling}
    if command.sampling == "cooccurring" and isinstance(old, WeightedSetTrials):
        entries = _set_entries(project, field)
        counts = {id: set_entry_member_count(id, entry) or 1 for id, entry in entries.items()}
        total = old.weight_for(None) + sum(old.weight_for(id) * counts[id] for id in entries)
        weights = {}
        for id in entries:
            chance = old.weight_for(id) / total if total else 0.0
            if chance != 0.5:
                weights[id] = {"on": chance, "off": 1 - chance}
        if weights:
            sampling["weights"] = weights
    elif command.sampling == "weighted" and isinstance(old, CooccurringSetTrials):
        entries = _set_entries(project, field)
        counts = {id: set_entry_member_count(id, entry) or 1 for id, entry in entries.items()}
        chances = {}
        for id in entries:
            parts = old.weight_for(id)
            chances[id] = parts.on / (parts.on + parts.off) if parts.on + parts.off else 0.0
        none = max(0.0, 1 - sum(chance * counts[id] for id, chance in chances.items()))
        weights = {id: chance for id, chance in chances.items() if chance != 1.0}
        if weights:
            sampling["weights"] = weights
        if none != 1.0:
            sampling["none"] = none
    return _with_sampling(project, command.step, command.axis, sampling, trial)


def _remove_set_field(project: Project, command: RemoveSetField, trial: _TrialUses) -> StoredEdit:
    _used_set_field(project, command.step, command.axis, trial)
    return trial.write({axis: field for axis, field in trial.uses.items() if axis != command.axis})


def _set_field_weight(project: Project, command: SetFieldWeight, trial: _TrialUses) -> StoredEdit:
    field = _used_set_field(project, command.step, command.axis, trial)
    entry, part, weight = command.entry, command.part, command.weight
    if entry is not None:
        try:
            entries = read_set(project.documents.get, field.axis.set).entries
        except ValueError as error:
            raise ProjectFolderInvalid(str(error)) from error
        if entry not in entries:
            raise ProjectFolderInvalid("That Set entry is no longer available.")

    sampling = field.sampling.model_dump(mode="json", exclude_unset=True)
    weights = sampling.get("weights", {})
    if isinstance(field.sampling, WeightedSetTrials) and part is None:
        if field.sampling.weight_for(entry) == weight:
            return StoredEdit([])
        if entry is None:
            return _with_sampling(project, command.step, command.axis, sampling | {"none": weight}, trial)
        weights = weights | {entry: weight}
    elif isinstance(field.sampling, CooccurringSetTrials) and entry is not None and part is not None:
        if getattr(field.sampling.weight_for(entry), part) == weight:
            return StoredEdit([])
        weights = weights | {entry: weights.get(entry, {}) | {part: weight}}
    else:
        raise ProjectFolderInvalid("This Set sampling has no weight at that entry and part.")
    return _with_sampling(project, command.step, command.axis, sampling | {"weights": weights}, trial)


def _remove_value(project: Project, command: RemoveAxisValue, *, regions: StoredRegionResolver) -> StoredEdit:
    axis = _authored_axis(project, command.step, command.axis)
    address, raw = _step_raw(project, command.step)
    if isinstance(axis, SetAxis):
        content = _composed(project, axis.set, regions=regions)
        entries = content["entries"]
        if command.value not in entries:
            raise ProjectFolderInvalid(f"{member_name(project.documents, axis.set)} has no entry {command.value}.")
        if len(entries) == 1 and axis.optional:
            return StoredEdit([_with_axes(address, raw, {
                name: item for name, item in raw["sweep"]["axes"].items() if name != command.axis
            })])
        kept = {name: entry for name, entry in entries.items() if name != command.value}
        return set_document_write(
            project, axis.set, content_edits(content, content | {"entries": kept}), set_readers(project, axis.set),
            regions=regions,
        )
    if not isinstance(axis, NamedAxis) or axis.values.get(command.value) is None:
        raise ProjectFolderInvalid(f"{command.value} is not a named value of {command.axis}.")
    values = {name: value for name, value in raw["sweep"]["axes"][command.axis]["values"].items() if name != command.value}
    remaining = [value for value in values.values() if value is not None]
    axes = dict(raw["sweep"]["axes"])
    if not remaining or len(remaining) == 1 and not axis.optional and not remaining[0].get("patches") and remaining[
        0
    ].get("value") is None:
        axes.pop(command.axis)
    else:
        axes[command.axis] = axes[command.axis] | {"values": values}
    return StoredEdit([_with_axes(address, raw, axes)])
