"""Project and prepare edits for one saved trial pairing."""


from collections import Counter
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cache, partial

from pydantic import TypeAdapter, ValidationError
from pydantic_core import to_json

from feedbax.contracts.document_kinds import document_kind_named, role_schemas
from feedbax.contracts.step_kinds import STEP_KINDS
from feedbax.contracts.base import diagnostic_detail, sha256_bytes, validation_failures
from feedbax.execution.trial_resolution import TrialPair, compile_unpaired_task, lower_trial_model, pair_trial_source
from feedbax.contracts.expression_storage import (
    StoredExpression, StoredTime, lower_expression, rename_expression_references, stored_expression_value, stored_reference, stored_set_reference,
)
from feedbax.contracts.expression_values import (
    Level, LiteralValue, Problem, ProblemCode, ScopedValue, SequenceValue, Site, SweepList, SweepSample, TextSpan,
    UnresolvedValue, SetVariableOrigin, ValueBase, ValueType,
)
from feedbax.tasks.document import TrialSource, zero
from feedbax.tasks.registry import resolve_python_task_instance
from feedbax.tasks.structure import restructured_stored, shown_task
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.member_family import ExpandedFamilyMember, FamilyProblem, expand_family
from feedbax.contracts.studio_scope import StoreKind
from feedbax.compiler.model_document import complete_model_fields
from feedbax.compiler.model_reset import ModelResetField
from feedbax.compiler.model_signals import model_measure_scope
from feedbax.contracts.stored_members import scoped_set_member_id
from feedbax.compiler.set_fields import resolve_trial_set_condition, trial_set_condition_site
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_edit import AxisValueRuns, ListedRuns, VariantRuns
from feedbax.contracts.model_attachment import MODEL_ATTACHMENTS, MODEL_DIFFERENCE_BATCHES
from feedbax.compiler.model_attachment import lower_model_difference_values, resolve_effective_model
from feedbax.contracts.project import (
    LoadedModelDocument, Payload, Project, RemoveProjectValue, RootDocument, SetProjectValue,
    apply_differences, apply_document_edits, diff,
    OrderDocumentMembers, OrderProjectValue, base_chain, json_pointer_parts, member_name, step_set_fields, value_at,
)
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.contracts.project_resolution import BaseReaders, ProjectDiagnostic, compose_document, compose_step, resolve_step
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.project_sweep import SetAxis, TrialSetField
from feedbax.contracts.set_document import SetEntry, read_set
from feedbax.planner.project_plan import (
    EVALUATION_MODEL, EVALUATION_TASK, PlannedRow, PlannedRun, ProjectPlan, RunKey, resolve_authored_evaluation_task,
)
from feedbax.project_members import generated_name
from feedbax.project_model_selection import selected_model, stored_trial_task_slot, trial_document_slots
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_specs import DocumentTrainingConfig, DocumentTrainingRequestSpec, EvaluationRequestSpec, SynthesisRequestSpec
from feedbax.contracts.request_refs import BestRank
from feedbax.contracts.rollout import ROLLOUT_TYPE, RolloutParameters, authored_rollout_settings, authored_variation
from feedbax.contracts.project_sources import ValueSource, pointer
from feedbax.contracts.project_storage import stored_keyed_collection, stored_project_value
from feedbax.contracts.stored_members import project_member
from feedbax.contracts.studio_sets import SetEntryTask
from feedbax.contracts.studio_place import authored_task_link_path, task_start_path
from feedbax.studio.authoring import training_document_choice
from feedbax.studio.field_sites import FieldSiteIndex
from feedbax.training.evaluation_variant import resolve_evaluation_variant
from feedbax.contracts.studio_trials import (
    StudioDocumentChoice, StudioDocumentChoiceRequest, StudioObjectiveTermValues, StudioTaskChoice, StudioTaskType, StudioTrialAuthoring, StudioTrialAuthoringRequest, StudioTrialBindingEdit,
    StudioTrialDocumentEdit, StudioTrialDocumentReset, StudioTrialEpoch, StudioTrialEpochInstance,
    StudioTrialExpressionEdit, StudioTrialField,
    StudioSetVariableOrigin, StudioTrialInput, StudioTrialObjectiveSource, StudioTrialObjectiveTermAdd,
    StudioTrialOutput, StudioTrialRelate, StudioTrialReset, StudioTrialStepScope,
    StudioTrialStructureEdit, StudioTrialTaskStructure, StudioTrialUnresolvedLink, StudioTrialVariable,
)
from feedbax.contracts.task_document import (TaskSource, 
    PYTHON_TASK_SCHEMA_ID, STORED_TASK_DOCUMENT_SCHEMA_ID, PythonTaskSelection,
    StoredLength, StoredTaskDocument, StoredTaskDraftError, StoredUntil, StoredVariable, TaskAdditions, TaskDocument, Variable, add_to_task,
)
from feedbax.contracts.task_structure import RenameMember as RenameTaskMember
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.time_units import TimeValue, length_steps
from feedbax.contracts.objective_document import (
    ObjectiveDocument, StoredObjectiveDocument, StoredObjectiveTerm,
)
from feedbax.compiler.evaluated_model import EvaluatedGraph
from feedbax.contracts.training import TrialDocuments, lower_stored_trial_documents
from feedbax.contracts.trial_bindings import selected_signal_id
from feedbax.contracts.window import StoredWindowPosition, window_offset_sites
from feedbax.contracts.expression_check import check, references
from feedbax.contracts.expression_site import FieldKind, project_site, read_field
from feedbax.contracts.expression_text import parse, print_field
from feedbax.studio.value_structure import value_structure
from feedbax.objectives.document import ObjectiveExecutor, ObjectiveUse, compile_objective, epoch_outcome_references
from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.web.services.authored_scope import edited_authored_rows, preview_plan
from feedbax.web.services.evaluate_sources import (
    authored_pinned_model, evaluate_subject, evaluate_value_source,
)
from feedbax.web.services.pinned_model_labels import pinned_model_labels
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.project_location import ProjectFolderInvalid
from feedbax.execution.trial_record import SetChoices
from feedbax.web.services.set_authoring import prepare_set_entry_task, set_entry_member_count, trial_set_choices, trial_set_fields
from feedbax.web.services.trial_views import PreparedTrialView, TrialExpressionField
from feedbax.web.services.store_choice import EditStore, all_readers_store, choose_store
from feedbax.studio.selection import StoredEdit
from feedbax.studio.numeric_fields import project_numeric_field, time_conversion
from feedbax.web.services.trial_fields import (
    FamilyEditor, FamilyField, TrialFieldSweep, at, family_indices, family_problem, index_pointer,
    family_rule_edits, is_family_member_path, is_family_rule, is_family_rule_edit, is_window_offset, numeric_nodes,
    objective_editor, routes_to_sweep,
    site_expression, trial_field_sweep, trial_field_sweep_edit, trial_time_use, validation_editor, with_family_indices,
)
from feedbax.web.services.trial_scope import (
    authored_payload, base_value_edits, changed_from_base, content_edits, document_write, evaluation_document_write, lit_steps, preview_stored, scoped_file,
    selected_runs, set_fields_file, set_readers, source_value_file, trial_uses_file, variant_view,
)


_FAMILY_RULE_FIELDS = (("over",), ("combination",), ("label",), ("member_label",))


@dataclass(frozen=True)
class _InitialTrialDocuments:
    model: ModelDocument
    task_source: TaskSource | StoredTaskDocument
    objective: ObjectiveDocument | None
    input_bindings: dict[str, str | None]
    draft_additions: tuple[TaskAdditions, ...] = ()
    """What a draft Task gains for the view once it is projected: its Set entries' variables."""

    @property
    def task(self) -> TaskDocument | None:
        return self.task_source if isinstance(self.task_source, TaskDocument) else None


@dataclass(frozen=True)
class _DraftTrialDocuments:
    model: ModelDocument
    task_source: StoredTaskDocument
    objective: ObjectiveDocument | None
    input_bindings: dict[str, str | None]
    draft_additions: tuple[TaskAdditions, ...] = ()
    """What the draft Task gains for the view once it is projected: its Set entries' variables."""
    task = None


@dataclass(frozen=True)
class _SetVariableView:
    origin: SetVariableOrigin
    source: SetEntry
    generated: str
    preview: ExpandedFamilyMember[SetEntry] | None

    @property
    def scoped(self) -> bool:
        return self.preview is not None


@dataclass(frozen=True)
class _Projection:
    pair: TrialPair | None
    variables: tuple[ScopedValue, ...]
    signals: tuple[ScopedValue, ...]
    epochs: tuple[StudioTrialEpoch, ...]
    fields: dict[tuple[str | int, ...], Site]
    problems: tuple[Problem, ...]
    task_origins: dict[tuple[str, ...], str] = field(default_factory=dict)
    resets: tuple[ModelResetField, ...] = ()
    partial_task: TrialSource | None = None
    epoch_instances: tuple[StudioTrialEpochInstance, ...] = ()
    output_paths: dict[str, tuple[str, ...]] = field(default_factory=dict)
    set_condition_variables: tuple[Variable, ...] | None = None
    stored_task: StoredTaskDocument | PythonTaskSelection | None = None
    family_editor: FamilyEditor = field(default_factory=FamilyEditor)
    set_variables: dict[str, _SetVariableView] = field(default_factory=dict)


def _project(
    documents, bundle, *, show_objective=True, graph_override=None,
    objective_use: ObjectiveUse = ObjectiveUse.TRAIN,
) -> _Projection:
    task = documents.task_source
    if isinstance(task, StoredTaskDocument):
        return _project_task_drafts(
            documents, bundle, task, show_objective=show_objective, graph_override=graph_override,
            objective_use=objective_use,
        )
    fields = {}
    if isinstance(task, PythonTaskSelection):
        resolved = resolve_python_task_instance(task, bundle.python_tasks)
        if isinstance(resolved, tuple):
            return _Projection(None, (), (), (), {}, resolved)
        definition = resolved.definition
        template = resolved.template()
        signals = tuple(ScopedValue(id=name, name=name, type=kind, level=Level.STEP)
                        for name, kind in template.signals.items())
        epochs = ()
        variables = ()
        fields.update({("python_task", "params", name): site
                       for name, site in definition.parameter_sites.items()})
    else:
        signals = tuple(ScopedValue(id=signal.id, name=signal.name, type=signal.type, level=Level.STEP)
                        for signal in task.signals)
        variables = ()
        epochs = tuple(StudioTrialEpoch(id=epoch.id, name=epoch.name, steps=None) for epoch in task.epochs)
    resets = []

    task_sites = {}
    paired = pair_trial_source(
        complete_model_fields(documents.model, bundle.components), task, bundle.components, bundle.expression_functions,
        python_tasks=bundle.python_tasks, input_bindings=documents.input_bindings,
        task_sites=task_sites, graph_override=graph_override, reset_fields=resets, keyed_root_ports=True,
    )
    partial = None
    if isinstance(paired, tuple):
        problems = paired
        paired = None
        if all(problem.path[:1] == ("model",) for problem in problems):
            preview = compile_unpaired_task(
                documents.model, task, bundle.expression_functions, python_tasks=bundle.python_tasks, sites=task_sites,
            )
            if isinstance(preview, tuple):
                problems += preview
            else:
                partial = preview
    else:
        problems = paired.problems
    fields.update({("task", *path): site for path, site in task_sites.items()})
    if paired is None and partial is None:
        if show_objective and documents.objective is not None:
            fields.update(_unpaired_objective_sites(documents, signals))
        return _Projection(None, variables, signals, epochs, fields, problems, resets=tuple(resets))
    source = paired.task if paired is not None else partial.task
    variables, signals = source.interface.variables, source.interface.signals
    names = {epoch.id: epoch.name for epoch in epochs}
    epoch_instances = tuple(
        StudioTrialEpochInstance(id=epoch, name=names.get(epoch, epoch), steps=steps, occurrence=occurrence)
        for occurrence, (epoch, steps) in enumerate(zip(source.epochs, source.step_counts, strict=True))
    )
    epochs = tuple(
        StudioTrialEpoch(id=instance.id, name=instance.name, steps=instance.steps)
        for instance in {item.id: item for item in epoch_instances}.values()
    )
    output_paths = {}
    if documents.objective is not None:
        if paired is not None:
            measures = model_measure_scope(documents.model, paired.model.signals)
            outputs, output_paths = measures.names, measures.paths
        else:
            outputs = partial.outputs
        objective_sites = {} if show_objective else None
        objective = compile_objective(
            documents.objective, (*outputs, *variables, *signals), bundle.expression_functions,
            task=source, sites=objective_sites, use=objective_use,
        )
        if objective_sites:
            fields.update({("objective", *path): site for path, site in objective_sites.items()})
        if not isinstance(objective, ObjectiveExecutor):
            problems += tuple(problem.model_copy(update={"path": ("objective", *problem.path)})
                              for problem in objective)
    return _Projection(
        paired, variables, signals, epochs, fields, problems, resets=tuple(resets),
        partial_task=source if paired is None else None, epoch_instances=epoch_instances, output_paths=output_paths,
    )


def _project_task_drafts(documents, bundle, task: StoredTaskDocument, **options) -> _Projection:
    """Keep every authored Task field visible while a draft in it has no executable form: the Task's other fields are
    projected as they are, with each draft replaced by a stand-in that lowers and whose own Problems are not shown."""
    problems = []
    drafts = {}
    for key, epoch in task.epochs.items():
        if isinstance(epoch.end, StoredUntil) and isinstance(epoch.end.limit, UnresolvedValue):
            path = ("epochs", key, "end", "limit")
            drafts[path] = epoch.end.model_copy(update={"limit": _STAND_IN_LIMIT})
            problems.append(Problem(code=ProblemCode.MISSING_LIMIT, path=("task", *path),
                                    reason="An Until limit needs a literal time in seconds or steps."))
    stand_in = task.model_copy(update={"epochs": {
        key: epoch.model_copy(update={"end": drafts.get(("epochs", key, "end", "limit"), epoch.end)})
        for key, epoch in task.epochs.items()
    }})
    try:
        lowered = stand_in.lower(first=True)
    except StoredTaskDraftError as error:
        assert error.path[:1] == ("validation_trials",), error
        drafts[("validation_trials",)] = {}
        if error.path[2:3] not in _FAMILY_RULE_FIELDS:
            problems.append(Problem(code=ProblemCode.STRUCTURE, path=error.path, reason=str(error)))
        lowered = stand_in.model_copy(update={"validation_trials": {}}).lower(first=True)
    projected = _project(_with_task(documents, add_to_task(lowered, documents.draft_additions)), bundle, **options)
    shown = tuple(
        problem for problem in projected.problems
        if not any(problem.path[:len(draft)] == draft or problem.path[1:len(draft) + 1] == draft for draft in drafts)
    )
    added = {variable.id: StoredVariable.from_lowered(variable)
             for additions in documents.draft_additions for variable in additions.task_variables}
    return _Projection(
        None, projected.variables, projected.signals,
        tuple(epoch.model_copy(update={"steps": None}) for epoch in projected.epochs),
        projected.fields, (*shown, *problems), resets=projected.resets,
        stored_task=task.model_copy(update={"variables": task.variables | added}) if added else task,
    )


def _declared_output_names(model: ModelDocument) -> tuple[ScopedValue, ...]:
    return tuple(
        ScopedValue(
            id=_output_address(port.id).to_text(), name=port.name, level=Level.STEP,
            type=ValueType(base=ValueBase.REAL, shape=tuple(
                size for size in (port.type.shape if port.type and port.type.shape else ())
                if type(size) is int and size > 0
            )),
        )
        for port in model.ports.outputs
    )


def _unpaired_objective_sites(documents, signals, *, variables=None) -> dict[tuple[str | int, ...], Site]:
    """Each term's Measure and Weight over the names the documents declare, for a Model and Task that do not pair.

    A commit through one of these sites is parsed, not checked: the declared names have no resolved types."""
    if variables is None:
        variables = tuple(
            ScopedValue(id=variable.id, name=variable.name, type=variable.type, level=Level.STEP)
            for variable in (documents.task.variables if documents.task is not None else ())
        )
    names = (
        *_declared_output_names(documents.model),
        *((ScopedValue(id="time", name="time", type=ValueType(base=ValueBase.REAL), level=Level.STEP),)
          if isinstance(documents.task_source, TaskDocument | StoredTaskDocument) else ()),
        *variables,
        *signals,
    )
    t, *progress = (
        ScopedValue(id=name, name=name, type=ValueType(base=ValueBase.REAL), level=Level.STEP)
        for name in ("t", "T", "u")
    )
    measure_names = (*names, t)
    weight_names = (*measure_names, *progress)
    sites: dict[tuple[str | int, ...], Site] = {}
    for term in documents.objective.terms:
        path = ("objective", "terms", term.id)
        sites[(*path, "measure")] = Site(expected=term.measure_type, names=measure_names, finest=Level.STEP)
        sites[(*path, "weight")] = Site(expected=ValueType(base=ValueBase.REAL), names=weight_names, finest=Level.STEP)
        sites.update({(*path, "window", *at): site for at, site in window_offset_sites(term.window, names).items()})
    return sites


def _output_address(port: str) -> ModelAddress:
    return ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "port", "end": {"owner": "outputs", "port": port}},
    })


def _input_address(port: str) -> ModelAddress:
    return ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "port", "end": {"owner": "inputs", "port": port}},
    })


def _input_rows(documents, projection) -> list[StudioTrialInput]:
    paired = projection.pair
    resolved = {port.id: port.type for port in paired.model.inputs} if paired else {}
    signals = {signal.id for signal in projection.signals}
    return [
        StudioTrialInput(
            id=port.id, address=address, name=port.name, type=resolved.get(address.to_text()),
            required=port.default is None,
            signal_id=selected_signal_id(port.id, signals, documents.input_bindings),
            explicit=port.id in documents.input_bindings,
        )
        for port in documents.model.ports.inputs
        for address in (_input_address(port.id),)
    ]


def _authoring_task(task: StoredTaskDocument, *, first: bool = True) -> TaskDocument | StoredTaskDocument:
    try:
        return task.lower(first=first)
    except StoredTaskDraftError:
        return task


def _task_payload(entry: RootDocument) -> TaskSource | StoredTaskDocument:
    if entry.schema_id == STORED_TASK_DOCUMENT_SCHEMA_ID:
        return _authoring_task(StoredTaskDocument.model_validate(entry.payload))
    assert entry.schema_id == PYTHON_TASK_SCHEMA_ID
    return PythonTaskSelection.model_validate(entry.payload)


def _with_task(documents, task, *, input_bindings: dict[str, str | None] | None = None):
    bindings = documents.input_bindings if input_bindings is None else input_bindings
    if isinstance(documents, _InitialTrialDocuments):
        return replace(documents, task_source=task, input_bindings=bindings)
    if isinstance(task, StoredTaskDocument):
        return _DraftTrialDocuments(documents.model, task, documents.objective, bindings)
    if isinstance(documents, _DraftTrialDocuments):
        return TrialDocuments(
            model=documents.model, task=task if isinstance(task, TaskDocument) else None,
            python_task=task if isinstance(task, PythonTaskSelection) else None,
            objective=documents.objective, input_bindings=bindings,
        )
    if isinstance(task, PythonTaskSelection):
        return documents.model_copy(update={"task": None, "python_task": task, "input_bindings": bindings})
    return documents.model_copy(update={"task": task, "python_task": None, "input_bindings": bindings})


def _authored_trial_problem(problem: Problem) -> Problem:
    path = authored_task_link_path(problem.path)
    if path[:2] == ("task", "validation_trials"):
        path = path[1:]
    return problem if path is problem.path else problem.model_copy(update={"path": path})


def _task_choices(
    folders: ProjectFolderService, project: Project, documents: TrialDocuments | _InitialTrialDocuments,
    bundle: ApplicationRegistryBundle, graph: EvaluatedGraph | None, objective_use: ObjectiveUse,
) -> tuple[list[StudioTaskChoice], list[Problem]]:
    """Project the available Tasks and share equal problems across their pairings."""
    choices = []
    problems: list[Problem] = []
    indices: dict[str, int] = {}
    regions = folders.regions
    pairing_context = sha256_bytes(to_json((
        documents.model, documents.objective, graph, sorted(documents.input_bindings.items()), objective_use.value,
    )))

    def pair(entry: RootDocument) -> tuple[Problem, ...]:
        return _project(
            _with_task(documents, _task_payload(entry)), bundle,
            show_objective=False, graph_override=graph, objective_use=objective_use,
        ).problems

    for name, document in sorted(project.documents.items()):
        if document.schema_id not in role_schemas("task"):
            continue
        entry = compose_document(project.documents.get, name, regions=regions)
        if isinstance(entry, ProjectDiagnostic):
            continue
        key = (
            bundle.components, bundle.expression_functions, bundle.python_tasks, pairing_context,
            entry.schema_id, sha256_bytes(to_json(entry.payload)),
        )
        found = folders.task_choice_problems(key, partial(pair, entry))
        references = []
        for lowered in found:
            problem = _authored_trial_problem(lowered)
            index = indices.setdefault(problem.model_dump_json(), len(problems))
            if index == len(problems):
                problems.append(problem)
            references.append(index)
        choices.append(StudioTaskChoice(document=name, problem_indices=list(dict.fromkeys(references))))
    return choices, problems


def _field_document(documents, role):
    """The document of ``role`` whose fields the view edits as expressions, if the step reads one."""
    if role == "objective":
        return documents.objective
    return documents.task_source if role == "task" and isinstance(documents.task_source, TaskDocument) else None


def _one_expression_problem(path):
    return (Problem(code=ProblemCode.STRUCTURE, reason="This field takes one expression.", path=path),)


def _one_expression(text, site, functions, path):
    parsed = parse(text, site, functions, keep_unknown_names=True)
    value = UnresolvedValue(text=text) if isinstance(parsed, tuple) else parsed.value
    return _one_expression_problem(path) if isinstance(value, SweepList | SequenceValue | SweepSample) else value


_STORED_EXPRESSION = TypeAdapter(StoredExpression)
_STORED_TIME = TypeAdapter(StoredTime)
_STAND_IN_LIMIT = _STORED_TIME.validate_python("1 st")


def _set_spellings(names):
    return {
        name.id: stored_set_reference(origin)
        for name in names
        if (origin := name.set_entry) is not None
        and name.id == scoped_set_member_id(origin.axis, origin.entry, origin.variable)
    }


def _expression_edit(change, documents, stored_task, stored_objective, projection, bundle):
    role, *rest = json_pointer_parts(change.path)
    site = projection.fields.get((role, *rest))
    document = stored_objective if role == "objective" else stored_task if role == "task" else None
    if site is None or document is None or index_pointer(document.model_dump(mode="json"), tuple(rest[:-1])) is None:
        raise ProjectFolderInvalid("The selected field is unavailable.")
    one = _one_expression_problem((role, *rest))
    if change.edit.kind != "text" or change.edit.value_id is not None:
        return one
    text = change.edit.text
    raw = stored_project_value(document, keep_explicit=True)
    if is_family_rule((role, *rest)) and isinstance(at(raw, tuple(rest)), str):
        return StudioTrialDocumentEdit(kind=role, edits=[
            SetProjectValue(op="replace", path=index_pointer(raw, tuple(rest)), value=text),
        ])
    end = _end_of(document, role, rest)
    if end is not None and text.strip() == "rest":
        return StudioTrialDocumentEdit(kind=role, edits=_end_edits(raw, end, "rest", {}))
    window_offset = is_window_offset(role, tuple(rest))
    if window_offset and not text.strip() and isinstance(at(document, tuple(rest[:-1])), StoredWindowPosition):
        stored = index_pointer(raw, tuple(rest))
        return StudioTrialDocumentEdit(kind=role, edits=[RemoveProjectValue(op="remove", path=stored)]) if stored else ()
    condition, separator, limit = text.rpartition("≤") if end is not None else ("", "", "")
    if separator:
        condition_path = (role, *rest[:-1], "condition")
        condition_site = projection.fields[condition_path]
        value = _one_expression(condition.strip(), condition_site, bundle.expression_functions, condition_path)
        if isinstance(value, tuple):
            return value
        limit = _until_limit(limit.strip(), documents, (role, *rest[:-1], "limit"))
        if isinstance(limit, tuple):
            return limit
        return StudioTrialDocumentEdit(kind=role, edits=_end_edits(
            raw, end, "until", {
                "condition": stored_expression_value(value, scopes=_set_spellings(condition_site.names)),
                "limit": limit,
            },
        ))
    if _epoch_end_field((role, *rest), "limit"):
        limit = _until_limit(text, documents, (role, *rest))
        if isinstance(limit, tuple):
            return limit
        return StudioTrialDocumentEdit(kind=role, edits=[SetProjectValue(
            op="replace", path=index_pointer(raw, tuple(rest)), value=limit,
        )])
    value = _one_expression(text, site, bundle.expression_functions, (role, *rest))
    if isinstance(value, tuple):
        return value
    stored_value = stored_expression_value(value, scopes=_set_spellings(site.names))
    if end is not None and not isinstance(at(document, tuple(rest[:-1])), StoredLength):
        return StudioTrialDocumentEdit(kind=role, edits=_end_edits(
            raw, end, "length", {"length": stored_value},
        ))
    stored = index_pointer(raw, tuple(rest))
    path = stored or index_pointer(raw, tuple(rest[:-1])) + pointer(tuple(rest[-1:]))
    return StudioTrialDocumentEdit(kind=role, edits=[SetProjectValue(
        op="replace" if stored else "add", path=path, value=stored_value,
    )])


def _until_limit(text, documents, path):
    limit = _STORED_TIME.validate_python(text)
    period = documents.model.step_seconds
    if isinstance(limit, TimeValue) and (isinstance(period, float) or limit.unit == "st"):
        try:
            length_steps(limit, period if isinstance(period, float) else 1)
        except ValueError as error:
            return (Problem(code=ProblemCode.STRUCTURE, reason=str(error), path=path),)
    return _STORED_TIME.dump_python(limit, mode="json")


def _epoch_end_field(path: tuple[str | int, ...], field: str) -> bool:
    return path[:2] == ("task", "epochs") and path[3:] == ("end", field)


def _end_of(document, role, rest) -> str | None:
    """The pointer of the End whose length ``rest`` addresses in the task document, which ``rest`` makes Rest and a length
    makes a length again; None for any other field."""
    if role != "task" or len(rest) != 4 or rest[0] != "epochs" or tuple(rest[2:]) != ("end", "length"):
        return None
    return index_pointer(document.model_dump(mode="json"), tuple(rest[:-1]))


def _end_edits(raw, end: str, kind: str, fields: dict) -> list:
    """The edits that make the End at ``end`` of ``kind`` with ``fields``, each under the End so that it stays the
    field's edit: its kind, then each field it gains or loses."""
    held = raw
    for part in json_pointer_parts(end):
        held = held[int(part)] if isinstance(held, list) else held[part]
    edits = [SetProjectValue(op="replace" if "kind" in held else "add", path=f"{end}/kind", value=kind)]
    edits += [SetProjectValue(op="replace" if key in held else "add", path=f"{end}/{key}", value=value)
              for key, value in fields.items()]
    edits += [RemoveProjectValue(op="remove", path=f"{end}/{key}") for key in held if key != "kind" and key not in fields]
    if kind == "until":
        epoch = json_pointer_parts(end)[1]
        edits.extend(
            RemoveProjectValue(op="remove", path=pointer(("validation_trials", key, "epoch_steps", epoch)))
            for key, trial in raw.get("validation_trials", {}).items()
            if epoch in trial.get("epoch_steps", ())
        )
    return edits


def _field_label(path) -> str:
    return str(path[-1]).replace("_", " ").capitalize()


def _swept_document(plan, key, definition, role) -> str | None:
    """The document whose fields at ``role`` the run reads whole: a Train's own, and an Evaluate's own Task or else its
    subject's."""
    if plan.steps[key.variant, key.step].kind == "train":
        return _whole_document(definition, f"payload.trial_documents.{role}")
    if plan.steps[key.variant, key.step].kind == "synthesize":
        return _whole_document(definition, f"payload.{role}")
    if role != "task":
        return None
    if (own := _whole_document(definition, _evaluation_task_path(definition))) is not None:
        return own
    upstream = evaluate_subject(definition)
    producer = plan.row(upstream[0]) if upstream else None
    if producer is None:
        return None
    slot = "payload.task" if producer.kind == "synthesize" else "payload.trial_documents.task"
    return producer.document_ids.get(slot)


@dataclass(frozen=True)
class _SweepSource:
    document: str
    payload: Payload
    parsed: StoredTaskDocument | StoredObjectiveDocument


def _sweep_source(project, plan, key, definition, role, *, regions: StoredRegionResolver) -> _SweepSource | None:
    """Resolve and validate the authored document once for the view's numeric fields."""
    validate = {"objective": StoredObjectiveDocument.model_validate, "task": StoredTaskDocument.model_validate}.get(role)
    if validate is None or (document := _swept_document(plan, key, definition, role)) is None:
        return None
    entry = compose_document(project.documents.get, document, regions=regions)
    if isinstance(entry, ProjectDiagnostic) or not isinstance(entry.payload, dict):
        return None
    return _SweepSource(document, entry.payload, validate(entry.payload))


def _field_sweep(project, key, path, site, label, sweep_source) -> TrialFieldSweep | None:
    """The number at ``path`` of a document the step reads whole, when the step can sweep it."""
    role, *rest = path
    if (
        is_family_member_path(tuple(path)) and (role == "task" or rest[2:3] == ["over"])
        or is_window_offset(role, tuple(rest[:7]))
        or (source := sweep_source(role)) is None
    ):
        return None
    return trial_field_sweep(project.steps[key.step], source.payload, source.parsed, role, tuple(map(str, rest)), site, label)


def _task_field(task):
    return "python_task" if isinstance(task, PythonTaskSelection) else "task"


def _edit_value(value, change):
    raw = deepcopy(value)
    schema = document_kind_named(change.kind).schema_id
    apply_document_edits(raw, change.edits, keyed_collection=partial(stored_keyed_collection, schema))
    return raw


def _changed_value(documents, definition, kind):
    field = _task_field(documents.task_source) if kind == "task" else "objective"
    if isinstance(documents, _InitialTrialDocuments):
        return field, definition.input_documents[kind].payload
    slots, prefix = trial_document_slots(definition.payload)
    field = kind if not prefix else field
    return field, slots[field]


def _override(path, op, value=None):
    return OverridePatch(path=path, op=op, **({"value": value} if op != "remove" else {}))


def _edit_patches(prefix, change):
    patches = []
    for edit in change.edits:
        if isinstance(edit, OrderProjectValue):
            raise ProjectFolderInvalid("Ordering a collection needs a whole-step edit of a named document.")
        parts = json_pointer_parts(edit.path)
        if any(not part or "." in part for part in parts):
            raise ProjectFolderInvalid("This scoped edit needs path-safe field names.")
        path = ".".join((prefix, *parts))
        patches.append(_override(path, edit.op, edit.value if isinstance(edit, SetProjectValue) else None))
    return patches


def _value_writes(prefix, raw, change):
    edits = family_rule_edits(raw, change.kind, change.edits)
    change = change.model_copy(update={"edits": edits})
    if change.kind == "task" and any(json_pointer_parts(edit.path)[:1] == ("links",) for edit in change.edits):
        edited = _edit_value(raw, change)
        edits = content_edits(raw, edited, schema_id=STORED_TASK_DOCUMENT_SCHEMA_ID, dotted=True)
        change = _present_ops(raw, change.model_copy(update={"edits": edits}))
    return _edit_patches(prefix, change)


def _authored_task_entry(raw):
    if not isinstance(raw, (dict, list)):
        return None
    entries = raw.items() if isinstance(raw, dict) else enumerate(raw)
    names = [name for name, edit in entries if isinstance(edit, dict) and edit.get("path") == "task"]
    return names[-1] if names else None


def _restore_variation_refs(definition, index, edit):
    """Retain the authored references of a non-Task edit copied into a new array value."""
    prefix = f"payload.params.variation.{index}."
    references = {
        name.removeprefix(prefix): {"document": document}
        | ({"pointer": path} if (path := definition.document_pointers.get(name)) else {})
        for name, document in definition.document_ids.items() if name.startswith(prefix)
    }
    if not references:
        return edit
    preserved = deepcopy(edit)
    for path, ref in references.items():
        parts = path.split(".")
        if any(".".join(parts[:end]) in references for end in range(1, len(parts))):
            continue
        apply_document_edits(preserved, [SetProjectValue(op="replace", path=pointer(parts), value=ref)])
    return preserved


def _task_selection_writes(definition, value):
    params = definition.payload["params"]
    replacement = {"op": "replace", "path": "task", "value": value}
    if "variation" not in params:
        return [_override("params.variation", "add", {"task": replacement})]
    raw = params["variation"]
    if isinstance(raw, list):
        retained = [
            _restore_variation_refs(definition, index, edit) for index, edit in enumerate(raw)
            if edit["path"].partition(".")[0] != "task"
        ]
        return [_override("params.variation", "replace", [*retained, replacement])]
    entry = _authored_task_entry(raw)
    writes = [
        _override(f"params.variation.{name}", "remove")
        for name, edit in raw.items() if edit["path"].startswith("task.")
    ]
    target = entry or "task"
    if entry is None:
        while target in raw:
            target += "-selection"
    writes.append(_override(f"params.variation.{target}", "replace" if entry == target else "add", replacement))
    return writes


def _producer_trial_writes(change, project, definition, documents, projection):
    raw, prefix = trial_document_slots(definition.payload)
    if isinstance(change, StudioTrialBindingEdit):
        row = next((row for row in _input_rows(documents, projection) if row.id == change.input_id), None)
        if row is None:
            raise ProjectFolderInvalid("The ID is not a declared Model input for this row.")
        if "input_bindings" in raw:
            return [_override(
                f"{prefix}input_bindings.{row.id}", "replace" if row.explicit else "add", change.signal_id,
            )]
        return [_override(f"{prefix}input_bindings", "add", {row.id: change.signal_id})]
    field, value = _changed_value(documents, definition, change.kind)
    return _value_writes(f"{prefix}{field}", value, change)


def _chosen_document(project, document, role):
    entry = project.documents.get(document)
    if entry is None or entry.schema_id != document_kind_named(role).schema_id:
        raise ProjectFolderInvalid(
            f"{member_name(project.documents, document)} is not a{'n' if role == 'objective' else ''} {role.title()} document."
        )


def _chosen_task(project, document, regions: StoredRegionResolver):
    entry = compose_document(project.documents.get, document, regions=regions)
    if isinstance(entry, ProjectDiagnostic) or entry.schema_id not in role_schemas("task"):
        raise ProjectFolderInvalid(f"{member_name(project.documents, document)} is not a Task document.")
    return _task_payload(entry)


def _evaluation_task_path(definition):
    if "subject" in definition.input_documents:
        return "inputs.task"
    entry = _authored_task_entry(definition.payload.get("params", {}).get("variation"))
    return f"payload.params.variation.{entry}.value" if entry is not None else EVALUATION_TASK


def _initial_trial_documents(
    plan, key, definition, bundle, regions: StoredRegionResolver, *, first: bool, objective=None,
) -> _InitialTrialDocuments:
    subject = definition.input_documents["subject"]
    if subject.schema_id == LOADED_MODEL_SCHEMA_ID:
        model = definition.pinned_model
        if model is None:
            refusal = _lowering_refusal(plan, key)
            assert refusal is not None, "A Loaded Model row with no model reports why it did not lower."
            raise refusal
        if first:
            navigation = LoadedModelDocument.model_validate(subject.payload).model
            project = plan.variant_projects[key.variant]
            name = definition.document_ids.get(EVALUATION_MODEL, navigation.document)
            if name in project.documents and not navigation.unresolved and navigation.pointer is None:
                model = pinned_model_labels(model, authored_pinned_model(project, name, regions, selected_model(definition, name)))
    else:
        model = StoredModelDocument.model_validate(subject.payload).lower(bundle.components)
    task = definition.input_documents["task"]
    if task.schema_id == PYTHON_TASK_SCHEMA_ID:
        source = PythonTaskSelection.model_validate(task.payload)
    else:
        source = _authoring_task(StoredTaskDocument.model_validate(task.payload), first=first)
    if objective is None and (entry := definition.input_documents.get("objective")) is not None:
        objective = StoredObjectiveDocument.model_validate(entry.payload).lower(first=first)
    differences = MODEL_DIFFERENCE_BATCHES.validate_python(definition.payload.get(MODEL_ATTACHMENTS, {}))
    if differences and subject.schema_id != LOADED_MODEL_SCHEMA_ID:
        writes = tuple(item for batch in differences.values() for item in batch)
        model = resolve_effective_model(
            model, bundle.components, lower_model_difference_values(model, bundle.components, writes),
            functions=bundle.expression_functions,
        )
    params = authored_rollout_settings(definition.payload.get("params"))
    return _InitialTrialDocuments(
        model, source, objective,
        params.input_bindings,
    )


def _product_documents(
    plan, key, objective, *, authored_model: ModelDocument | None = None,
    authored_task: StoredTaskDocument | None,
):
    subject = plan.row(key)
    raw = plan.requests.get(subject.request_id) if isinstance(subject, PlannedRun) else None
    if raw is None:
        raise _lowering_refusal(plan, key) or ProjectFolderInvalid(
            "The selected Evaluate has no planned model-producing subject."
        )
    request = decode_request(raw, plan.documents.__getitem__).spec
    if not isinstance(request, (DocumentTrainingRequestSpec, SynthesisRequestSpec)):
        raise ProjectFolderInvalid("The selected Evaluate has no managed model-producing subject.")
    documents = request.trial_documents.product_documents()
    if authored_model is not None or objective is not None:
        documents = documents.model_copy(update={
            "model": authored_model if authored_model is not None else documents.model,
            "objective": objective if objective is not None else documents.objective,
        })
    if subject.train is not None:
        task = subject.train.task
    else:
        task = _authoring_task(authored_task) if authored_task is not None else None
    documents = _with_task(documents, _with_authored_task_details(documents.task_source, task))
    return documents


def _evaluation_product_preview(plan, key, definition) -> RunKey | None:
    if selected := evaluate_subject(definition):
        return selected[0]
    if (
        "objective" in definition.input_documents and isinstance(run := plan.row(key), PlannedRun)
        and (binding := run.inputs.get("subject")) is not None
    ):
        if isinstance(binding.member.reference, BestRank):
            # Plan checks the Objective on every candidate. The editor only needs one field scope.
            return binding.candidates[0]
    return None


def _evaluate_documents(plan, key, definition, bundle, regions: StoredRegionResolver, *, first: bool, objective):
    upstream = _evaluation_product_preview(plan, key, definition)
    if upstream:
        documents = _product_documents(
            plan, upstream, objective, authored_model=definition.subject_model if first else None,
            authored_task=definition.subject_task,
        )
    elif "subject" in definition.input_documents:
        documents = _initial_trial_documents(plan, key, definition, bundle, regions, first=first, objective=objective)
    else:
        raise ProjectFolderInvalid("The selected Evaluate has no authored trial pairing.")
    stored_source = None
    if first and upstream:
        stored_source = _stored_task_view(plan, definition, documents.task_source, regions, include_variation=False)
        if isinstance(stored_source, StoredTaskDocument):
            preview_task = _authoring_task(stored_source)
            task = documents.task_source
            if isinstance(task, TaskDocument) and isinstance(preview_task, TaskDocument):
                preview_task = task.model_copy(update={"validation_trials": preview_task.validation_trials})
            documents = _with_task(documents, preview_task)
    objective_use = ObjectiveUse.INHERITED if upstream and "objective" not in definition.input_documents else ObjectiveUse.TRAIN
    projection = None
    if first:
        projection = _project(documents, bundle, objective_use=objective_use)
        if projection.pair is None:
            return documents, projection, None
        source_graph = projection.pair.lowered.graph
    else:
        if isinstance(documents.task_source, StoredTaskDocument):
            return documents, None, None
        lowered_model = lower_trial_model(
            complete_model_fields(documents.model, bundle.components), documents.task_source, bundle.components,
            python_tasks=bundle.python_tasks, input_bindings=documents.input_bindings,
        )
        if isinstance(lowered_model, tuple):
            return documents, None, None
        source_graph = lowered_model.graph
    try:
        if definition.payload.get("evaluation_type") != ROLLOUT_TYPE:
            raise ValueError("Task authoring requires a saved rollout Evaluate.")
        params = authored_rollout_settings(definition.payload.get("params"))
        own = (definition.payload.get("trial_documents") or {}).get("task")
        if own is not None:
            stored_source = stored_trial_task_slot(own)
        elif stored_source is None:
            stored_source = _stored_task_view(plan, definition, documents.task_source, regions, include_variation=False)
        stored_task = resolve_authored_evaluation_task(stored_source, params.variation)
        authored_task = _authoring_task(stored_task, first=first) if isinstance(stored_task, StoredTaskDocument) else stored_task
        if isinstance(authored_task, StoredTaskDocument):
            draft = _with_task(documents, authored_task, input_bindings=documents.input_bindings | params.input_bindings)
            if projection is None:
                return draft, None, None
            return draft, replace(_project(draft, bundle), task_origins=_task_edit_origins(
                tuple(authored_variation(params.variation)),
            )), None
        task = authored_task
        authored_bindings = params.input_bindings
        edits = tuple(authored_variation(params.variation))
        graph_edits = tuple(patch for _, patch in edits if patch.path.split(".", 1)[0] != "task")
        graph = resolve_evaluation_variant(source_graph, task, graph_edits, components=bundle.components).evaluated if (
            graph_edits
        ) else EvaluatedGraph(graph=source_graph)
        run = plan.row(key)
        if isinstance(run, PlannedRun):
            effective = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
            if isinstance(effective.spec, EvaluationRequestSpec):
                settings = RolloutParameters.model_validate(effective.spec.params)
                subject_ref = effective.inputs["subject"][0].reference
                if upstream and isinstance(subject_ref, BestRank):
                    subject = run.inputs["subject"]
                    candidate = subject_ref.candidates[subject.candidates.index(upstream)]
                    settings = settings.for_best_candidate(candidate.request_id)
                if settings.variation and settings.variation != params.variation:
                    lowered = resolve_evaluation_variant(
                        source_graph, documents.task_source, settings.variation, components=bundle.components,
                    )
                    graph = lowered.evaluated
                    if any(patch.path.split(".", 1)[0] == "task"
                           for _, patch in authored_variation(settings.variation)):
                        task = _with_authored_task_details(lowered.task, authored_task)
                        if first and isinstance(task, TaskDocument) and isinstance(authored_task, TaskDocument):
                            task = task.model_copy(update={"validation_trials": authored_task.validation_trials})
                params = settings
    except ValueError as error:
        if projection is None:
            return documents, None, None
        return documents, _Projection(
            projection.pair, projection.variables, projection.signals, projection.epochs,
            projection.fields, (*projection.problems, Problem(
                code=ProblemCode.STRUCTURE, path=("variation",), reason=diagnostic_detail(error),
            )),
        ), None
    documents = _with_task(
        documents, task, input_bindings=documents.input_bindings | authored_bindings | params.input_bindings,
    )
    if projection is None:
        return documents, None, graph
    paired = _project(documents, bundle, graph_override=graph, objective_use=objective_use)
    project = plan.variant_projects[key.variant]
    if (
        isinstance(stored_task, StoredTaskDocument) and isinstance(task, TaskDocument)
        and (definition.task_additions or plan.run_set_fields(key))
    ):
        set_ids = {id for id, _ in _set_variables(project, key, plan.row(key), regions)}
        additions = {
            variable.id: project_member(variable, StoredVariable, label=variable.name)
            for variable in task.variables if variable.id in set_ids and variable.id not in stored_task.variables
        }
        if additions:
            stored_task = stored_task.model_copy(update={"variables": stored_task.variables | additions})
    return documents, replace(
        paired, task_origins=_task_edit_origins(edits), stored_task=stored_task,
        set_condition_variables=authored_task.variables if isinstance(authored_task, TaskDocument) else (),
    ), graph


def _with_authored_task_details(task, authored):
    """Keep authored names and Scene markers on the Task used by the runtime variant."""
    if not isinstance(task, TaskDocument) or not isinstance(authored, TaskDocument):
        return task
    source = {variable.id: variable for variable in authored.variables}
    signals = {signal.id: signal.name for signal in authored.signals}
    epochs = {epoch.id: epoch.name for epoch in authored.epochs}
    return task.model_copy(update={
        "variables": tuple(
            variable.model_copy(update={"name": item.name, "marker": item.marker})
            if (item := source.get(variable.id)) is not None else variable
            for variable in task.variables
        ),
        "signals": tuple(signal.model_copy(update={"name": signals.get(signal.id, signal.name)}) for signal in task.signals),
        "epochs": tuple(epoch.model_copy(update={"name": epochs.get(epoch.id, epoch.name)}) for epoch in task.epochs),
    })


def _task_edit_origins(edits):
    origins = {}
    for path, patch in edits:
        parts = tuple(patch.path.split("."))
        if parts[0] == "task":
            if len(parts) == 1:
                origins.clear()
            origins[parts] = path
    return origins


def _lowering_refusal(plan, key) -> ProjectFolderInvalid | None:
    """Why the row at ``key`` did not lower: its first diagnostic, else its first Problem."""
    problem = next((
        item for item in plan.diagnostics
        if item.step == key.step and item.row == key.row and item.variant in (None, key.variant)
    ), None) or next(iter(row.problems if (row := plan.row(key)) is not None else ()), None)
    return ProjectFolderInvalid(problem.detail) if problem is not None else None


def _definition(plan, key):
    """The run's definition; a run whose own definition is refused is refused with its problem."""
    definition = plan.selected_definitions.get(key)
    if definition is None:
        raise _lowering_refusal(plan, key) or ProjectFolderInvalid("The selected run no longer belongs to this step.")
    return definition


def _effective_task_payload(plan, definition, regions: StoredRegionResolver, *, include_variation=True):
    """The stored Task source, when the selected pairing still has an authored Task."""
    variation = definition.payload.get("params", {}).get("variation")
    if include_variation and (entry := _authored_task_entry(variation)) is not None:
        return variation[entry].get("value")
    if task := definition.input_documents.get("task"):
        return task.payload
    slots, _ = trial_document_slots(definition.payload)
    if task := slots.get("task"):
        return task
    if definition.subject_task is not None:
        return definition.subject_task.model_dump(mode="json", by_alias=True, exclude_unset=True)
    if not (upstream := evaluate_subject(definition)):
        return None
    if parent := plan.selected_definitions.get(upstream[0]):
        return _effective_task_payload(plan, parent, regions)
    row = plan.row(upstream[0])
    if row is None:
        return None
    slot = "payload.task" if row.kind == "synthesize" else "payload.trial_documents.task"
    if not (document := row.document_ids.get(slot)):
        return None
    project = plan.variant_projects[upstream[0].variant]
    task = compose_document(project.documents.get, document, regions=regions)
    return None if isinstance(task, ProjectDiagnostic) else task.payload


def _stored_task_view(plan, definition, task, regions: StoredRegionResolver, *, include_variation=True, scopes=None):
    if isinstance(task, PythonTaskSelection | StoredTaskDocument):
        return task
    payload = _effective_task_payload(plan, definition, regions, include_variation=include_variation)
    authored = StoredTaskDocument.model_validate(payload) if isinstance(payload, dict) else None
    if authored is not None and _authoring_task(authored) == task:
        return authored
    return StoredTaskDocument.from_lowered(
        task, validation_trials=authored.validation_trials if authored is not None else None, scopes=scopes,
    )


def _stored_objective_view(
    plan, key, definition, regions: StoredRegionResolver, objective=None,
) -> StoredObjectiveDocument | None:
    step = plan.steps[key.variant, key.step]
    if STEP_KINDS[step.kind].produces_model:
        slots, _ = trial_document_slots(definition.payload)
        value = slots.get("objective")
        return StoredObjectiveDocument.model_validate(value) if value is not None else None
    if entry := definition.input_documents.get("objective"):
        return StoredObjectiveDocument.model_validate(entry.payload)
    if subject := evaluate_subject(definition):
        parent = subject[0]
        if upstream := plan.selected_definitions.get(parent):
            return _stored_objective_view(plan, parent, upstream, regions, objective)
        row = plan.row(parent)
        if row is not None:
            slot = "payload.objective" if row.kind == "synthesize" else "payload.trial_documents.objective"
            project = plan.variant_projects[parent.variant]
            if (name := row.document_ids.get(slot)) and not isinstance(
                entry := compose_document(project.documents.get, name, regions=regions), ProjectDiagnostic,
            ):
                return StoredObjectiveDocument.model_validate(entry.payload)
    return StoredObjectiveDocument.from_lowered(objective) if objective is not None else None


def _planned_family_problems(plan, key, families, preview):
    """Use addressed Problems from the full Plan without expanding for authoring."""
    if not families.families:
        return ()
    row = plan.row(key)
    candidates = [
        (json_pointer_parts(problem.path), problem.detail, None)
        for problem in (row.problems if row is not None else ()) if problem.path.startswith("/")
    ]
    candidates.extend(
        (tuple(problem.path.split(".")), problem.detail, problem.span)
        for problem in plan.diagnostics
        if (problem.variant, problem.step, problem.row) == (key.variant, key.step, key.row)
        and problem.path.startswith(("payload.", "inputs."))
    )
    held = {(problem.path, problem.reason) for problem in preview}
    found = []
    for path, reason, span in candidates:
        if path[:1] == ("payload",):
            path = path[1:]
        if path[:1] in (("trial_documents",), ("inputs",)):
            path = path[1:]
        if not is_family_member_path(path) or pointer(path[:3]) not in families.families:
            continue
        if (path, reason) not in held:
            found.append(Problem(code=ProblemCode.STRUCTURE, path=path, reason=reason, span=span))
            held.add((path, reason))
        if path[3:4] in _FAMILY_RULE_FIELDS:
            family = pointer(path[:3])
            families.families[family] = families.families[family].model_copy(update={"member_count": None})
    return tuple(found)


def _authored_evaluate_documents(plan, key, definition, bundle, regions: StoredRegionResolver, objective):
    upstream = _evaluation_product_preview(plan, key, definition)
    if upstream is None:
        documents = _initial_trial_documents(plan, key, definition, bundle, regions, first=True, objective=objective)
        stored_task = stored_trial_task_slot(definition.input_documents["task"].payload)
    else:
        documents = _product_documents(
            plan, upstream, objective, authored_model=definition.subject_model, authored_task=definition.subject_task,
        )
        stored_task = _stored_task_view(plan, definition, documents.task_source, regions, include_variation=False)
        own, _ = trial_document_slots(definition.payload)
        model = documents.model
        if (content := own.get("model")) is not None:
            model = StoredModelDocument.model_validate(content).lower(bundle.components)
        differences = MODEL_DIFFERENCE_BATCHES.validate_python(definition.payload.get(MODEL_ATTACHMENTS, {}))
        if differences:
            writes = tuple(item for batch in differences.values() for item in batch)
            model = resolve_effective_model(
                model, bundle.components, lower_model_difference_values(model, bundle.components, writes),
                functions=bundle.expression_functions,
            )
        if model is not documents.model:
            documents = (
                documents.model_copy(update={"model": model}) if isinstance(documents, TrialDocuments)
                else replace(documents, model=model)
            )
        if own.get("task") is not None:
            stored_task = stored_trial_task_slot(own["task"])

    settings = authored_rollout_settings(definition.payload.get("params"))
    stored_task = resolve_authored_evaluation_task(stored_task, settings.variation)
    task = _authoring_task(stored_task) if isinstance(stored_task, StoredTaskDocument) else stored_task
    documents = _with_task(documents, task, input_bindings=documents.input_bindings | settings.input_bindings)
    return documents, stored_task, _task_edit_origins(tuple(authored_variation(settings.variation)))


def _trial_set_task(documents, origins):
    """Add one authored representative's variables for editor field inference; a draft Task gains them when it is
    projected."""
    if not isinstance(task := documents.task_source, TaskDocument | StoredTaskDocument):
        return documents
    variables = [_set_entry_variable(id, item) for id, item in origins.items() if item.preview is not None]
    if not variables:
        return documents
    additions = (TaskAdditions(task_variables=tuple(variables)),)
    if isinstance(task, StoredTaskDocument):
        return replace(documents, draft_additions=additions)
    return _with_task(documents, add_to_task(task, additions))


def _set_entry_variable(id: str, item: _SetVariableView) -> Variable:
    """The variable ``id`` of a Set entry's authored representative, reading its entry's other variables by their ids."""
    source = item.preview.value
    refs = {key: scoped_set_member_id(item.origin.axis, item.generated, key) for key in source.task_variables}
    variable = source.task_variables[item.origin.variable].lower(id)
    return variable.model_copy(update={
        "name": id,
        "value": rename_expression_references(variable.value, refs),
        "count": rename_expression_references(variable.count, refs) if variable.count is not None else None,
    })


def _pairing(plan, key, bundle, regions: StoredRegionResolver, *, definition=None):
    if definition is None:
        definition = _definition(plan, key)
    families = FamilyEditor()
    objective = (
        objective_editor(stored, families, bundle.expression_functions)
        if (stored := _stored_objective_view(plan, key, definition, regions)) is not None else None
    )
    step = plan.steps[key.variant, key.step]
    upstream = evaluate_subject(definition) if step.kind == "evaluate" else None
    uses_trial_sets = plan.run_set_fields(key)
    if uses_trial_sets:
        if step.kind == "evaluate":
            documents, stored_task, task_origins = _authored_evaluate_documents(plan, key, definition, bundle, regions, objective)
        else:
            documents = _authored_producer_documents(step.kind, definition, bundle, first=True, objective=objective)
            stored_task, task_origins = None, {}
        origins = _set_origins(plan, key, definition, task_origins, regions)
        condition_variables = documents.task.variables if documents.task is not None else ()
        documents = _trial_set_task(documents, origins)
        objective_use = (
            ObjectiveUse.INHERITED if upstream and "objective" not in definition.input_documents else ObjectiveUse.TRAIN
        )
        projected = replace(_project(documents, bundle, objective_use=objective_use), task_origins=task_origins)
        if isinstance(stored_task, StoredTaskDocument) and isinstance(documents.task_source, TaskDocument):
            stored_task = StoredTaskDocument.from_lowered(
                documents.task_source, validation_trials=stored_task.validation_trials,
            )
        elif isinstance(documents.task_source, StoredTaskDocument):
            stored_task = projected.stored_task
        projected = replace(projected, stored_task=stored_task, set_condition_variables=condition_variables)
        graph = None
    else:
        documents, projected, graph = _pairing_documents(plan, key, bundle, regions, definition, first=True, objective=objective)
        assert projected is not None
        origins = _set_origins(plan, key, definition, projected.task_origins, regions)
    stored_task = projected.stored_task or _stored_task_view(
        plan, definition, documents.task_source, regions, scopes=_set_spellings(projected.variables),
    )
    if isinstance(stored_task, StoredTaskDocument) and _effective_task_payload(plan, definition, regions) is not None:
        validation_editor(stored_task, families, projected.variables, bundle.expression_functions)
    fields = {
        path: with_family_indices(site, families.names.get(path[:3], ()))
        if path[:2] == ("objective", "terms") else site
        for path, site in projected.fields.items()
        if path[:2] != ("task", "validation_trials")
    }
    problems = (*map(families.problem, projected.problems), *families.problems)
    projected = replace(
        projected, fields=fields | {path: authored.site for path, authored in families.fields.items()},
        problems=(*problems, *_planned_family_problems(plan, key, families, problems)),
        family_editor=families, stored_task=stored_task,
    )

    def member(value: ScopedValue) -> ScopedValue:
        if (item := origins.get(value.id)) is None:
            return value
        label = item.source.task_variables[item.origin.variable].label
        return value.model_copy(update={"name": label, "set_entry": item.origin})

    if origins:
        @cache
        def indices(axis, name, key):
            item = next(
                item for item in origins.values()
                if (item.origin.axis, item.origin.set, item.origin.entry) == (axis, name, key)
            )
            path = ("set_fields", axis, "entries", key)
            try:
                preview = item.preview or next(expand_family(key, item.source, first=True))
                return family_indices(preview, bundle.expression_functions, path)
            except FamilyProblem as error:
                return (), (family_problem(error, path),)

        def site_names(site, item):
            def available(name):
                source = origins.get(name.id)
                if source is None or not source.scoped:
                    return True
                if item is None:
                    return source.source.over is None  # A plain entry has a durable cross-scope reference.
                return (item.origin.axis, item.origin.set, item.origin.entry) == (
                    source.origin.axis, source.origin.set, source.origin.entry,
                )

            names = tuple(member(name) for name in site.names if available(name))
            counts = Counter(name.name for name in names)
            return tuple(
                name.model_copy(update={"name": stored_set_reference(origin)})
                if counts[name.name] > 1 and (origin := name.set_entry) is not None else name
                for name in names
            )

        family_problems = []
        fields = {}
        for path, site in projected.fields.items():
            item = origins.get(path[2]) if path[:2] == ("task", "variables") and len(path) == 4 else None
            scoped = site.model_copy(update={"names": site_names(site, item)})
            if item is not None and path[-1] in ("value", "count") and item.source.over is not None:
                names, problems = indices(item.origin.axis, item.origin.set, item.origin.entry)
                family_problems.extend(problem for problem in problems if problem not in family_problems)
                scoped = with_family_indices(scoped, names)
            fields[path] = scoped
        projected = replace(
            projected, variables=tuple(map(member, projected.variables)), fields=fields,
            set_variables=origins, problems=(*projected.problems, *family_problems),
        )
    return documents, projected, graph


def _authored_producer_documents(kind, definition, bundle, *, first: bool, objective):
    slots, _ = trial_document_slots(definition.payload)
    if kind == "train":
        try:
            return lower_stored_trial_documents(slots, components=bundle.components, first=first, objective=objective)
        except StoredTaskDraftError:
            return _DraftTrialDocuments(
                model=StoredModelDocument.model_validate(slots["model"]).lower(bundle.components),
                task_source=StoredTaskDocument.model_validate(slots["task"]),
                objective=objective if objective is not None else StoredObjectiveDocument.model_validate(slots["objective"]).lower(first=first),
                input_bindings=slots.get("input_bindings", {}),
            )
    task = stored_trial_task_slot(slots.get("task"))
    if isinstance(task, StoredTaskDocument):
        task = _authoring_task(task, first=first)
    model = StoredModelDocument.model_validate(slots.get("model")).lower(bundle.components)
    if objective is None:
        objective = StoredObjectiveDocument.model_validate(slots.get("objective")).lower(first=first)
    bindings = slots.get("input_bindings", {})
    return _DraftTrialDocuments(model, task, objective, bindings) if isinstance(
        task, StoredTaskDocument,
    ) else TrialDocuments(
        model=model,
        task=task if isinstance(task, TaskDocument) else None,
        python_task=task if isinstance(task, PythonTaskSelection) else None,
        objective=objective, input_bindings=bindings,
    )


def _pairing_documents(plan, key, bundle, regions: StoredRegionResolver, definition, *, first: bool, objective):
    """The run's documents, what a view shows of them paired, and the graph its edits evaluate. Unless ``first``, the
    documents are to be run: none is replaced by its families' first members, and nothing is paired for a view."""
    kind = plan.steps[key.variant, key.step].kind
    if kind == "evaluate":
        return _evaluate_documents(plan, key, definition, bundle, regions, first=first, objective=objective)
    if not STEP_KINDS[kind].produces_model:
        raise ProjectFolderInvalid("The selected run has no authored trial pairing.")
    documents = _authored_producer_documents(kind, definition, bundle, first=first, objective=objective)
    if kind == "train" and not first and isinstance(documents, TrialDocuments):
        run = plan.row(key)
        task = run.train.task if isinstance(run, PlannedRun) and run.train is not None else None
        if isinstance(task, TaskDocument) and task != documents.task_source and (encoded := plan.requests.get(run.request_id)):
            spec = decode_request(encoded, plan.documents.__getitem__).spec
            if isinstance(spec, DocumentTrainingRequestSpec):
                documents = spec.trial_documents.model_copy(update={
                    "task": _with_authored_task_details(task, documents.task), "objective": documents.objective,
                })
    return documents, _project(documents, bundle) if first else None, None


def read_run_trial_sample(
    folders: ProjectFolderService, project: str, revision: str, key: RunKey, bundle: ApplicationRegistryBundle,
) -> tuple[TrialDocuments | _InitialTrialDocuments, EvaluatedGraph | None]:
    """Read the selected run's model and trial inputs, including its effective Set and Evaluate changes."""
    plan = folders.read_plan(project, revision=revision, source_runs=(key,), steps={(key.variant, key.step)}).plan
    definition = _definition(plan, key)
    run = plan.row(key)
    if isinstance(run, PlannedRun) and STEP_KINDS[run.kind].produces_model:
        spec = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
        if isinstance(spec, (DocumentTrainingRequestSpec, SynthesisRequestSpec)):
            documents = spec.trial_documents
            if run.train is not None and run.train.task is not None:
                documents = _with_task(documents, run.train.task)
            return documents, None
    try:
        objective = definition.input_documents.get("objective")
        documents, _, graph = _pairing_documents(
            plan, key, bundle, folders.regions, definition, first=False,
            objective=StoredObjectiveDocument.model_validate(objective.payload).lower() if objective is not None else None,
        )
        if isinstance(documents.task_source, StoredTaskDocument):
            documents.task_source.lower()
    except (ValueError, TypeError, KeyError) as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    return documents, graph


def read_run_set_choices(folders: ProjectFolderService, project: str, revision: str, key: RunKey) -> list[SetChoices]:
    """Each entry a trial of the selected run can get of each Set its step uses in trials."""
    plan = folders.read_plan(project, revision=revision, source_runs=(key,), steps={(key.variant, key.step)}).plan
    return trial_set_choices(plan.variant_projects[key.variant], plan.run_set_fields(key))


def _set_variables(
    project: Project, key: RunKey, row: PlannedRow | None, regions: StoredRegionResolver, *,
    include_placements: bool = True,
) -> Iterator[tuple[str, _SetVariableView]]:
    """Find each visible variable's authored Set entry, retaining its runtime key."""
    if row is None:
        return
    template = compose_step(project, key.step, readers=BaseReaders(stored_regions=regions))
    sweep = template.sweep if not isinstance(template, ProjectDiagnostic) else None
    arms = [(axis, read.set, row.axis_keys[axis]) for axis, read in (sweep.axes.items() if sweep is not None else ())
            if isinstance(read, SetAxis) and axis in row.axis_keys]
    if include_placements:
        uses = row.set_fields if row.set_fields is not None else step_set_fields(project.steps, key.step)
        arms.extend((axis, field.axis.set, None) for axis, field in uses.items())
    for axis, name, selected in arms:
        try:
            entries = read_set(project.documents.get, name).entries
        except ValueError:
            continue
        keys = entries if selected is None else (row.set_entries.get(axis, selected),)
        for entry in keys:
            source = entries.get(entry)
            if source is None:
                continue
            try:
                preview = next(expand_family(entry, source, first=True)) if selected is None else None
                generated = preview.key if preview is not None else selected
            except FamilyProblem:
                continue  # The Plan reports the invalid family at its authored rule.
            for variable in source.task_variables:
                id = scoped_set_member_id(axis, generated, variable) if selected is None else variable
                origin = SetVariableOrigin(step=key.step, axis=axis, set=name, entry=entry, variable=variable)
                yield id, _SetVariableView(origin, source, generated, preview)


def _set_origins(plan, key, definition, task_origins, regions: StoredRegionResolver) -> dict[str, _SetVariableView]:
    sources = [key]
    if (
        ("task",) not in task_origins
        and not definition.payload.get("trial_documents", {}).get("task")
        and (subject := evaluate_subject(definition)) is not None
    ):
        sources.insert(0, subject[0])
    return {
        id: item for source in sources
        for id, item in _set_variables(
            plan.variant_projects[source.variant], source, plan.row(source), regions, include_placements=source == key,
        )
    }


def _studio_variables(projected) -> list[StudioTrialVariable]:
    @cache
    def count(axis: str, name: str, key: str) -> int | None:
        source = next(
            item.source for item in projected.set_variables.values()
            if (item.origin.axis, item.origin.set, item.origin.entry) == (axis, name, key)
        )
        return set_entry_member_count(key, source)

    variables = []
    for variable in projected.variables:
        origin = None
        if item := projected.set_variables.get(variable.id):
            source = item.origin
            origin = project_member(
                source, StudioSetVariableOrigin, label=item.source.label,
                member_count=count(source.axis, source.set, source.entry),
            )
        variables.append(project_member(variable, StudioTrialVariable, set_entry=origin))
    return variables


def _set_variable_edit(project, plan, key, path, change, site, regions: StoredRegionResolver):
    if path[:2] != ("task", "variables") or len(path) != 4 or path[-1] not in ("value", "count"):
        return None
    choices = [item for id, item in _set_variables(project, key, plan.row(key), regions) if id == path[2]]
    if len(choices) > 1:
        raise ProjectFolderInvalid("The variable belongs to more than one selected Set entry.")
    if not choices:
        return None
    [item] = choices
    origin, source = item.origin, item.source
    (edit,) = change.edits
    assert isinstance(edit, SetProjectValue)
    value = edit.value
    if item.scoped:
        refs = {scoped_set_member_id(origin.axis, item.generated, key): key for key in source.task_variables}
        expression = lower_expression(_STORED_EXPRESSION.validate_python(value))
        value = stored_expression_value(expression, scopes=_set_spellings(site.names) | refs)
    previous = stored_project_value(source.task_variables[origin.variable], keep_explicit=True)
    variables = source.task_variables | {origin.variable: StoredVariable.model_validate(previous | {path[-1]: value})}
    return item, SetEntryTask(
        kind="set_entry_task", step=key.step, axis=origin.axis, entry=origin.entry, task_variables=variables,
    )


def _set_condition_site(definition, projection):
    variables = projection.set_condition_variables
    if variables is None:
        task = definition.payload.get("trial_documents", {}).get("task")
        if task is not None:
            authored = StoredTaskDocument.model_validate(task)
            variables = tuple(variable.lower(key) for key, variable in authored.variables.items())
        else:
            variables = ()
    resolved = {variable.id: variable for variable in projection.variables}
    return trial_set_condition_site(tuple(
        resolved.get(variable.id) or ScopedValue(id=variable.id, name=variable.name, type=variable.type, level=Level.TRIAL)
        for variable in variables
    ))


def _set_condition_edit(expression, path, body, folders, project, settled, key, bundle, definition, projection):
    scope = body.scope or StudioTrialStepScope(kind="step")
    whole = isinstance(scope, StudioTrialStepScope)
    fields = step_set_fields(project.steps, key.step) if whole else settled.plan.run_set_fields(key)
    if (
        not STEP_KINDS[project.steps[key.step].kind].sets_in_trials or len(path) != 3 or path[-1] != "condition"
        or path[1] not in fields
    ):
        raise ProjectFolderInvalid("The selected Set condition is unavailable.")
    edit = expression.edit
    if edit.kind != "text" or edit.value_id is not None:
        return StoredEdit([]), _one_expression_problem(path), None
    field = fields[path[1]]
    stored = field.model_dump(mode="json", exclude_unset=True)
    if edit.text.strip():
        site = _set_condition_site(definition, projection)
        condition = _one_expression(edit.text, site, bundle.expression_functions, path)
        if isinstance(condition, tuple):
            return StoredEdit([]), condition, None
        saved = stored_expression_value(condition, scopes=_set_spellings(site.names))
        if field.condition is not None and saved == _STORED_EXPRESSION.dump_python(field.condition, mode="json"):
            return StoredEdit([]), (), None
        stored["condition"] = saved
    elif field.condition is not None:
        del stored["condition"]
    else:
        return StoredEdit([]), (), None
    uses = dict(fields) | {path[1]: TrialSetField.model_validate(stored)}
    if whole:
        candidate = ("whole_step", "Whole Step", key.step, StoredEdit([set_fields_file(project, key.step, uses)]))
    else:
        kind, label = ("sweep_value", "Sweep Value") if isinstance(scope, AxisValueRuns) else ("row_exception", "Selected Runs")
        candidate = (kind, label, repr(scope), trial_uses_file(project, settled.plan, key, scope, uses, regions=folders.regions))
    selected = selected_runs(settled.plan, key, scope)
    return _validate_files(
        body, project, settled, key, selected, folders, bundle, [candidate], edited_rows=edited_authored_rows if whole else None,
    )


def _prepare_edits(
    body, folders, project_id, project, settled, key, bundle, definition, documents, projected,
    stored_task, stored_objective, *, change, sweep_source,
):
    scope = body.scope
    plan = settled.plan
    regions = folders.regions
    step = plan.steps[key.variant, key.step]
    expression = change if isinstance(change, StudioTrialExpressionEdit) else None
    if expression is not None:
        path = json_pointer_parts(expression.path)
        if path[:1] == ("set_fields",):
            return _set_condition_edit(expression, path, body, folders, project, settled, key, bundle, definition, projected)
        holder = next((path[:end] for end in range(len(path), 0, -1) if path[:end] in projected.fields), path)
        site = projected.fields.get(holder)
        swept = _field_sweep(project, key, path, site, _field_label(holder), sweep_source) if (
            site is not None and projected.pair is not None
        ) else None
        if holder != path and swept is None:
            raise ProjectFolderInvalid("The selected field is unavailable.")
        if swept is not None and (holder != path or routes_to_sweep(expression.edit, swept, site, bundle.expression_functions)):
            readers = lambda name: plan.document_users(key.variant, name)  # noqa: E731
            source = sweep_source(swept.role)
            assert source is not None
            shown = source.document
            variant = None if key.variant == plan.variants[0] else key.variant
            made = trial_field_sweep_edit(
                expression.edit, swept, key.step, source.payload, bundle.expression_functions,
                (lambda edits: document_write(project, shown, edits, {key.step}, readers, regions=regions))
                if STEP_KINDS[step.kind].produces_model
                else lambda edits: evaluation_document_write(
                    project, plan, shown, edits, {key.step}, "task", variant, regions=regions,
                ),
            )
            if isinstance(made, tuple):
                return StoredEdit([]), made, None
            selected = selected_runs(plan, key, scope or StudioTrialStepScope(kind="step"))
            return _validate_files(
                body, project, settled, key, selected, folders, bundle,
                [("whole_step", "Whole Step", key.step, made)],
            )
        change = _expression_edit(expression, documents, stored_task, stored_objective, projected, bundle)
        if not isinstance(change, StudioTrialDocumentEdit):
            return StoredEdit([]), change, None
        owner = key
        if path[:2] == ("task", "variables") and len(path) == 4:
            item = projected.set_variables.get(path[2])
            if item is not None and item.origin.step != key.step and (subject := evaluate_subject(definition)) is not None:
                owner = subject[0]
        entry = _set_variable_edit(plan.variant_projects[owner.variant], plan, owner, path, change, site, regions)
        if entry is not None:
            item, command = entry
            name = item.origin.set
            if owner != key and scope is not None:
                selected = selected_runs(plan, key, scope)
            elif scope is None and item.source.over is not None and not item.scoped:
                selected = {
                    row.key for row in plan.rows if (row.key.variant, row.key.step) == (owner.variant, owner.step)
                    and row.set_entries.get(item.origin.axis) == command.entry
                }
            else:
                selection = scope or (
                    StudioTrialStepScope(kind="step") if item.scoped
                    else AxisValueRuns(kind="axis_value", axis=item.origin.axis, value=item.generated)
                )
                selected = selected_runs(plan, owner, selection)
            if owner != key and scope is None:
                selected = selected | {key}
            stored = prepare_set_entry_task(project, name, command, regions=regions)
            candidates = [("set_entry", "Set Entry", name, stored)]
            chosen = {run.step for run in selected} & set_readers(project, name)
            if chosen:
                narrowed = prepare_set_entry_task(project, name, command, chosen, regions=regions)
                if narrowed != stored:
                    candidates.append(("selected_readers", "Selected Readers", name, narrowed))
            return _validate_files(body, project, settled, key, selected, folders, bundle, candidates)
    renames = ()
    structural = isinstance(change, StudioTrialStructureEdit)
    if structural:
        renames = tuple(item for item in change.changes if isinstance(item, RenameTaskMember))
        change = _structure_edit(change, documents.task_source, stored_task, _set_spellings(projected.variables))
        if not isinstance(change, StudioTrialDocumentEdit):
            return StoredEdit([]), change, None
    document = None
    document_path = None
    edited_role = (change.document if isinstance(change, StudioTrialDocumentReset)
                   else change.kind if isinstance(change, StudioTrialDocumentEdit) else None)
    if edited_role == "task" and isinstance(change, StudioTrialDocumentEdit) and any(
        json_pointer_parts(edit.path)[:1] == ("validation_trials",) for edit in change.edits
    ) and _effective_task_payload(plan, definition, regions) is None:
        raise ProjectFolderInvalid("This Task's validation rows have no authored keys to edit.")
    if edited_role is not None and (
        isinstance(documents, _InitialTrialDocuments) or step.kind == "evaluate" and edited_role == "objective"
    ):
        document_path = f"inputs.{edited_role}"
    elif STEP_KINDS[step.kind].produces_model and edited_role is not None:
        field, _ = _changed_value(documents, definition, edited_role)
        _, prefix = trial_document_slots(definition.payload)
        document_path = f"payload.{prefix}{field}"
    if document_path is not None:
        document = _whole_document(definition, document_path)
    if isinstance(change, StudioTrialDocumentReset):
        restored = document if document_path is not None else (
            _whole_document(definition, _evaluation_task_path(definition)) if change.document == "task" else None
        )
        if restored is None:
            raise ProjectFolderInvalid("Reset needs a value the step reads from a document.")
        change = StudioTrialDocumentEdit(kind=change.document, edits=base_value_edits(
            project, restored, change.paths, regions=regions,
        ))

    variant = None if key.variant == plan.variants[0] else key.variant

    def readers(name):
        return plan.document_users(key.variant, name)

    scope = scope or StudioTrialStepScope(kind="step")
    whole = isinstance(scope, StudioTrialStepScope)
    chosen = set(scope.chosen_steps) if whole and scope.chosen_steps else {key.step}
    view = variant_view(plan, project, variant if whole else None)
    users = set(lit_steps(view.documents, readers, document)) if document else set()
    if document and whole and (key.step not in chosen or not chosen <= users):
        raise ProjectFolderInvalid("The chosen steps no longer match this document.")
    selected = selected_runs(plan, key, scope, chosen_steps=chosen)
    evaluate_field = step.kind == "evaluate" and isinstance(change, StudioTrialDocumentEdit) and change.kind == "task"

    def store_for(target, members, *, step_id=key.step, selected_view=view):
        if step.kind == "evaluate":
            if evaluate_field and isinstance(target, StudioTrialStepScope | VariantRuns):
                return _evaluate_task_write(project, plan, key, members, change, variant, regions)
            elif evaluate_field:
                return _evaluate_field_files(project, key, target, change, stored_task, regions)
            else:
                raise ProjectFolderInvalid("Evaluate authoring edits the task variation.")
        else:
            writes = _producer_trial_writes(change, project, definition, documents, projected)
        return scoped_file(
            project, step_id, target, writes, chosen=members, users=readers, view=selected_view, regions=regions,
        ) if writes else StoredEdit([])

    stored_scope = VariantRuns(kind="variant", variant=variant) if whole and variant else scope
    if document is not None and whole:
        shown = stored_objective if change.kind == "objective" else stored_task
        raw = stored_project_value(shown, keep_explicit=True)

        def adapt(target):
            edits = family_rule_edits(target, change.kind, change.edits)
            if change.kind == "objective":
                return _objective_edits(target, change.model_copy(update={"edits": edits}))
            if structural:
                return _task_structure_edits(raw, target, change)
            return edits

        def write_for(members):
            return document_write(
                project, document, change.edits, members, readers, variant, view=view, adapt=adapt, regions=regions,
            )

        candidates = [("all_readers", "All Steps", document, write_for(users))]
        if chosen != users:
            candidates.append(("selected_readers", "Only This Step", document, write_for(chosen)))
    else:
        stored = store_for(stored_scope, chosen)
        kind, label = (
            ("sweep_value", "Sweep Value") if isinstance(scope, AxisValueRuns)
            else ("row_exception", "Selected Runs") if isinstance(scope, ListedRuns)
            else ("variant", "Variant") if variant
            else ("whole_step", "Whole Step")
        )
        candidates = [(kind, label, repr(stored_scope), stored)]

    def controlling(plan, missed):
        if not STEP_KINDS[step.kind].produces_model:
            return
        writes = _producer_trial_writes(change, project, definition, documents, projected)
        if not writes or any(write.op != "replace" for write in writes):
            return
        for run in sorted(missed, key=lambda item: (item.variant, item.step, item.row)):
            row = plan.selected_definitions.get(run)
            if row is None:
                continue
            origins = []
            for write in writes:
                indexed = index_pointer(row.payload, tuple(write.path.split(".")))
                origin = row.sources.get(f"/payload{indexed}") if indexed else None
                if origin is None:
                    break
                current = at(row.payload, json_pointer_parts(indexed))
                candidate = source_value_file(project, origin, current, write.value)
                if candidate is None:
                    break
                origins.append((origin, candidate))
            if len(origins) != len(writes):
                continue
            source = origins[0][0]
            if any(_source_store(origin) != _source_store(source) for origin, _ in origins[1:]):
                continue
            identity = repr(_source_store(source))
            label: dict[str, tuple[StoreKind, str]] = {
                "sweep_value": ("sweep_value", "Sweep Value"),
                "exception": ("row_exception", "Row Exception"),
                "variant": ("variant", "Variant"),
            }
            kind, name = label[source.kind]
            yield kind, name, identity, StoredEdit([]).then(file for _, file in origins)

    return _validate_files(
        body, project, settled, key, selected, folders, bundle, candidates,
        controlling=controlling if isinstance(change, StudioTrialDocumentEdit | StudioTrialBindingEdit) else None,
        other_runs=lambda rows: store_for(ListedRuns(kind="rows", rows=tuple(sorted(row.row for row in rows))), chosen),
        renames=renames,
    )


def _source_store(origin: ValueSource):
    return origin.kind, origin.step, origin.name, origin.variant, origin.axis, origin.value


def _structure_edit(change, task, stored_task, scopes) -> StudioTrialDocumentEdit | tuple[Problem, ...]:
    """Apply the structural commands atomically and store their keyed document edits."""
    if not isinstance(task, TaskDocument):
        raise ProjectFolderInvalid("A Python task has no structure to change.")
    after = restructured_stored(change.changes, task, stored_task, scopes)
    if isinstance(after, tuple):
        return after
    raw = stored_project_value(stored_task, keep_explicit=True)
    changed = stored_project_value(after, keep_explicit=True)
    edits = content_edits(raw, changed, schema_id=STORED_TASK_DOCUMENT_SCHEMA_ID)
    if not edits:
        raise ProjectFolderInvalid("The change leaves the task as it is.")
    return _present_ops(raw, StudioTrialDocumentEdit(kind="task", edits=_whole_trial_rules(raw, changed, edits)))


def _whole_trial_rules(raw, changed, edits):
    """``edits`` with those inside a validation trial's ``over`` written as one write of the whole ``over``, which is
    how a family's rules are stored and read back."""
    rules = {
        parts[:3] for parts in map(json_pointer_parts, (edit.path for edit in edits))
        if len(parts) >= 3 and parts[0] == "validation_trials" and parts[2] == "over"
    }
    if not rules:
        return edits
    kept = [edit for edit in edits if json_pointer_parts(edit.path)[:3] not in rules]
    return [*kept, *(
        RemoveProjectValue(op="remove", path=pointer(path)) if at(changed, path) is None
        else SetProjectValue(op="replace" if at(raw, path) is not None else "add", path=pointer(path), value=at(changed, path))
        for path in sorted(rules)
    )]


def _task_structure_edits(shown, target, change):
    """Carry the selected structural changes to a destination that has its own member values."""
    keyed = partial(stored_keyed_collection, STORED_TASK_DOCUMENT_SCHEMA_ID)
    differences = diff(shown, _edit_value(shown, change), keyed_collection=keyed)
    applicable = {
        path: difference for path, difference in differences.items()
        if isinstance(at(target, json_pointer_parts(path) if isinstance(difference, OrderDocumentMembers)
                         else json_pointer_parts(path)[:-1]), dict)
    }
    return content_edits(
        target, apply_differences(target, applicable, keyed_collection=keyed),
        schema_id=STORED_TASK_DOCUMENT_SCHEMA_ID,
    )


def _objective_edits(target, change):
    """Place edits on the same keyed terms, preserving each destination's own members."""
    terms = target.get("terms", {})
    edits = []
    for edit in change.edits:
        parts = json_pointer_parts(edit.path)
        if isinstance(edit, OrderProjectValue):
            if at(target, parts) is not None:
                edits.append(edit)
        elif parts == ("terms",) and edit.op == "add" and isinstance(edit.value, dict) and "terms" in target:
            edits.extend(SetProjectValue(op="add", path=pointer(("terms", key)), value=value)
                         for key, value in edit.value.items() if key not in terms)
        elif isinstance(at(target, parts[:-1]), dict):
            edits.append(edit)
    return edits


def _whole_document(definition, path: str) -> str | None:
    """The document the step reads whole at ``path``, its payload."""
    return None if definition.document_pointers.get(path) else definition.document_ids.get(path)


def _evaluate_task_write(
    project, plan, key, chosen, change, variant: str | None, regions: StoredRegionResolver,
) -> StoredEdit:
    """Store an Evaluate's Task edit in a document its chosen steps read."""
    row = plan.row(key)
    document = row.document_ids.get(EVALUATION_TASK) or row.document_ids.get("payload.trial_documents.python_task")
    if document is None:
        raise ProjectFolderInvalid("The selected Evaluate reads no Task document.")
    return evaluation_document_write(
        project, plan, document, change.edits, chosen, "task", variant,
        adapt=lambda target: family_rule_edits(target, "task", change.edits), regions=regions,
    )


def _present_ops(raw, change):
    """``change`` with each set written as a replace where ``raw`` holds its target and as an add where it does not."""
    return change.model_copy(update={"edits": [
        edit.model_copy(update={"op": "replace" if value_at(raw, json_pointer_parts(edit.path))[0] else "add"})
        if isinstance(edit, SetProjectValue) and not is_family_rule_edit(change.kind, json_pointer_parts(edit.path))
        else edit for edit in change.edits
    ]})


def _evaluate_field_files(project, key, scope, change, task, regions: StoredRegionResolver):
    """The step's writes of the selected runs' Task fields, at the Task's stored paths."""
    raw = stored_project_value(task, keep_explicit=True)
    return scoped_file(project, key.step, scope, _value_writes(
        f"trial_documents.{_task_field(task)}", raw, _present_ops(raw, change),
    ), regions=regions)


def _rename_scope_problem(
    task: TaskDocument | None, fields: dict[tuple[str | int, ...], Site], renames: tuple[RenameTaskMember, ...],
) -> Problem | None:
    """Refuse a rename that makes a Task reference ambiguous in an expression site."""
    if task is None:
        return None
    members = {
        "variable": ("variables", task.variables),
        "epoch": ("epochs", task.epochs),
        "signal": ("signals", task.signals),
    }
    for change in renames:
        section, group = members[change.member]
        if not any(item.id == change.id and item.name == change.name for item in group):
            continue
        references = epoch_outcome_references(change.id).keys() if change.member == "epoch" else {change.id}
        for site in fields.values():
            other_names = {item.name for item in site.names if item.id not in references}
            name = next((item.name for item in site.names if item.id in references and item.name in other_names), None)
            if name is not None:
                return Problem(
                    code=ProblemCode.DUPLICATE_NAME, reason=f"The name {name!r} is already in scope.",
                    path=(section, change.id, "name"),
                )
    return None


def _validate_files(
    body, project, settled, key, selected, folders, bundle, candidates,
    *, controlling=None, other_runs=None, edited_rows=None, renames: tuple[RenameTaskMember, ...] = (),
):
    """Calculate each store's reach on the authored definitions before preparing its files."""
    regions = folders.regions
    possible = {
        row.key for row in settled.plan.rows if STEP_KINDS[row.kind].trial_documents
    }
    if not selected <= possible:
        raise ProjectFolderInvalid("The selected runs no longer belong to this edit.")

    before = settled.plan
    if not possible <= before.selected_definitions.keys():
        before = folders.read_plan(settled.project_id, revision=body.revision, source_runs=possible).plan

    def preview(kind, label, source, stored):
        if not stored.files and not stored.created:
            return EditStore(kind, label, source, frozenset(), (stored, project, before))
        authored = preview_stored(project, stored)
        after = preview_plan(folders, settled, authored, source_runs=possible)
        runs = _changed_runs(before, after, stored.reached) if edited_rows is None else edited_rows(before, after)
        value = stored, authored, after
        if kind == "all_readers":
            return all_readers_store(source, runs, value)
        if kind == "selected_readers" and len({run.step for run in runs}) > 1:
            label = "Selected Steps"
        return EditStore(kind, label, source, runs, value)

    preferred, *alternatives = [preview(*candidate) for candidate in candidates]
    missed = selected - preferred.runs
    if controlling is not None and missed:
        sources = {candidate[2]: candidate for candidate in controlling(before, missed)}
        alternatives.extend(preview(*candidate) for candidate in sources.values())
    remaining = preferred.runs & selected
    if (
        other_runs is not None and remaining and preferred.runs != selected
        and not any(store.runs == remaining for store in alternatives)
        and all(run.step == key.step and run.variant == before.variants[0] for run in remaining)
    ):
        if isinstance(narrowed := other_runs(remaining), StoredEdit):
            option = preview("other_runs", "Other Runs" if missed else "Selected Runs", key.step, narrowed)
            if option.runs and option.runs <= remaining and option.runs != preferred.runs:
                alternatives.append(option)
    alternatives = [
        store for store in alternatives if store.runs != preferred.runs or store.value[0] != preferred.value[0]
    ]
    # A whole-step selection covers the rows that the edit creates in those same steps.
    if body.scope is None or isinstance(body.scope, StudioTrialStepScope):
        steps = {(run.variant, run.step) for run in selected}
        selected = selected | {
            run for store in (preferred, *alternatives) for run in store.runs - possible
            if (run.variant, run.step) in steps
        }
    decision = choose_store(
        body.revision, body.model_dump(mode="json", exclude={"store_choice"}), selected,
        preferred, alternatives, choice=body.store_choice,
    )
    if decision == "stale":
        raise ProjectFolderInvalid("The store choice is stale.")
    if decision == "unavailable":
        return StoredEdit([]), (), None
    if isinstance(decision, list):
        return StoredEdit([]), decision, None
    stored, authored, candidate = decision.value
    if renames:
        for reached in decision.runs & candidate.selected_definitions.keys():
            documents, projection, _ = _pairing(candidate, reached, bundle, regions)
            if (problem := _rename_scope_problem(documents.task, projection.fields, renames)) is not None:
                return StoredEdit([]), (problem,), None
    return stored, (), (authored, candidate)


def _trial_member_orders(definition):
    """The member orders that are part of resolved Task and Objective content."""
    def orders(value, schema, path=()):
        if not isinstance(value, dict):
            return
        if stored_keyed_collection(schema, path):
            yield path, tuple(value)
        for key, child in value.items():
            yield from orders(child, schema, (*path, key))

    slots, _ = trial_document_slots(definition.payload)
    return tuple(
        (role, tuple(orders(payload, document_kind_named(role).schema_id)))
        for role in ("task", "objective")
        if (payload := definition.input_documents[role].payload if role in definition.input_documents else slots.get(role))
        is not None
    )


def _changed_runs(before, after, reached) -> frozenset[RunKey]:
    """Run identities whose own resolved definition or sweep coordinates change."""
    authored = edited_authored_rows(before, after)

    def placement(plan: ProjectPlan, row: PlannedRow):
        if (
            row.kind == "evaluate" and isinstance(row, PlannedRun) and row.key in authored
            and plan.run_set_fields(row.key)
        ):
            # The rollout parameters contain this row's placements. Its subject also changes when the producer is edited.
            spec = decode_request(plan.requests[row.request_id], plan.documents.__getitem__).spec
            assert isinstance(spec, EvaluationRequestSpec)
            return spec.params
        return None

    def values(plan):
        return {
            row.key: (
                (definition.payload, definition.input_documents, definition.task_additions, _trial_member_orders(definition))
                if (definition := plan.selected_definitions.get(row.key)) is not None else None,
                row.document_ids, row.coordinates, row.train, placement(plan, row),
            )
            for row in plan.rows if STEP_KINDS[row.kind].trial_documents
            and (row.key in authored or row.key.step in reached)
        }

    old, new = values(before), values(after)
    return frozenset(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))


def _held_problems(path, problems) -> list[Problem]:
    """The problems about the field at ``path``: a task's are addressed within the task, an Objective's with its role."""
    own = (path, path[1:]) if path[0] == "task" else (path,)
    return [problem for problem in problems if any(problem.path[:len(at)] == at for at in own)]


def _field_problems(path, site: Site, text: str, functions, problems, *, family=False) -> list[Problem]:
    """The field's problems, each at the field's path; one about a term of its text carries the term's place there."""
    held = _held_problems(path, problems)
    if not held or not text:
        return [problem.model_copy(update={"path": path}) for problem in held]
    read = read_field(text, site, functions)
    if isinstance(read, tuple):
        if family:
            span = next((problem.span for problem in read if problem.span is not None), None)
            termed = [problem.model_copy(update={"span": problem.span or span}) for problem in held]
        else:
            termed = read if any(problem.span for problem in read) else held
        return [problem.model_copy(update={"path": path}) for problem in termed]
    within = len(path) - 1 if path[0] == "task" else len(path)
    return [
        problem.model_copy(update={"path": path, "span": problem.span or read.spans.get(problem.path[within:])})
        for problem in held
    ]


def _trial_fields(
    path, site: Site, expression, functions, sweep, row, problems, name_paths, period,
    menu_fields: dict[str, TrialExpressionField], sites: FieldSiteIndex,
    *, objective_use: ObjectiveUse = ObjectiveUse.TRAIN, authored: FamilyField | None = None, family=False,
) -> list[StudioTrialField]:
    """The field at ``path`` with its text, its structure where its value names only what is in scope, its problems,
    and each number in it the step can sweep: ``sweep`` gives the sweep of the number at a path, if the step can sweep it.

    A name no longer in scope is printed as its reference. A field that is a number carries its sweep; each number given
    to a draw in it is a field of its own.
    """
    missing = references(expression) - {item.id for item in site.names} if expression is not None else set()
    shown = expression is not None and not missing
    field_path = pointer(tuple(map(str, path)))
    projection = project_site(site, functions, expression, name_paths=name_paths, defer_parts=True)
    sequence_rule = is_family_rule(tuple(path)) and isinstance(expression, SequenceValue | UnresolvedValue)
    if not _epoch_end_field(path, "limit") and not sequence_rule:
        menu_fields[field_path] = TrialExpressionField(site, expression)
    fields = []
    for inner, label in numeric_nodes(expression, functions) if shown else ():
        swept = sweep((*path, *inner), site, label or _field_label(path))
        if swept is None:
            continue
        current = at(expression, inner)
        view = project_numeric_field(
            StudioTrialField, swept.field, swept.axis, functions, row, current.value,
            sites=sites, period=period, effective_unit=current.unit, defer_parts=True,
            path=pointer(tuple(map(str, (*path, *inner)))),
        )
        if inner:
            menu_fields[view.path] = TrialExpressionField(swept.field.site, None)
            fields.append(view)
        elif view.sweep is not None or view.can_sweep:
            return [view.model_copy(update={
                "site": sites.reference(projection), "problems": _field_problems(path, site, view.text, functions, problems, family=family),
            })]
    if _epoch_end_field(path, "limit"):
        projection = projection.model_copy(update={"kinds": (FieldKind.VALUE,), "functions": (), "parts": ()})
    elif sequence_rule:
        projection = projection.model_copy(update={"kinds": (FieldKind.SWEEP,), "functions": (), "parts": ()})
    else:
        projection = projection.model_copy(update={"kinds": tuple(kind for kind in projection.kinds if kind != FieldKind.SWEEP)})
    printed = site.model_copy(update={"names": (*site.names, *(
        ScopedValue(id=reference, name=stored_reference(reference), type=ValueType(base=ValueBase.REAL), level=Level.RUN)
        for reference in sorted(missing)
    ))})
    text = print_field(expression, printed, fragment=authored is not None) if expression is not None else ""
    marks = _field_problems(path, site, text, functions, problems, family=family)
    reports_missing = path[0] != "objective" or objective_use != ObjectiveUse.INHERITED
    if not marks and (missing and reports_missing or isinstance(expression, UnresolvedValue)):
        found = read_field(text, site, functions)
        if isinstance(found, tuple):
            marks = [problem.model_copy(update={"path": path}) for problem in found]
    return [StudioTrialField(
        path=field_path, label=authored.label if authored is not None else _field_label(path),
        site=sites.reference(projection), text=text,
        structure=value_structure(expression, site, functions) if shown else None,
        conversion=time_conversion(expression, period, trial_time_use(path[0], path[1:])),
        problems=marks,
    ), *fields]


def _condition_field(placement, site, functions, row, menu_fields, sites: FieldSiteIndex):
    path = "set_fields", placement.axis, "condition"
    condition = placement.condition
    problems = ()
    if condition is not None:
        parsed = resolve_trial_set_condition(condition, placement.sampling, site, functions)
        checked = parsed if isinstance(parsed, tuple) else check(parsed.value, site, functions, spans=parsed.spans)
        if isinstance(checked, tuple):
            problems = tuple(item.model_copy(update={"path": (*path, *item.path)}) for item in checked)
        elif row is not None:
            problems = tuple(
                Problem(code=ProblemCode.STRUCTURE, reason=item.detail, path=path)
                for item in row.problems if item.path == pointer(path)
            )
    (view,) = _trial_fields(path, site, condition, functions, lambda *_: None, row, problems, {}, None, menu_fields, sites)
    if view.text and view.problems:
        span = TextSpan(start=0, end=len(view.text))
        view = view.model_copy(update={"problems": [
            item if item.span else item.model_copy(update={"span": span})
            for item in view.problems
        ]})
    return view


def _batch_size(kind: str, payload) -> int | None:
    """How many trials the step runs at once: a Train's batch size, an Evaluate's sampled Trials; nothing for a value
    that is not one, which its own field reports."""
    if kind == "train":
        config = payload.get("training_config")
        count = (config if isinstance(config, dict) else {}).get(
            "batch_size", DocumentTrainingConfig.model_fields["batch_size"].default,
        )
    else:
        params = payload.get("params")
        rule = params.get("trial_set") if isinstance(params, dict) else None
        count = rule.get("count") if isinstance(rule, dict) and rule.get("kind") == "sample" else None
    return count if isinstance(count, int) and count >= 1 else None


def _objective_term_add(project, definition, step, objective, term, regions: StoredRegionResolver):
    """Allocate a term key once for the shown Objective and every possible based destination."""
    if objective is None:
        raise ProjectFolderInvalid("This step has no Objective document.")
    used = set(objective.terms)
    slot = ("inputs.objective" if step == "evaluate" else
            "payload.objective" if step == "synthesize" else "payload.trial_documents.objective")
    if document := definition.document_ids.get(slot):
        for name in project.documents:
            if document in base_chain(project.documents, name):
                entry = compose_document(project.documents.get, name, regions=regions)
                if not isinstance(entry, ProjectDiagnostic):
                    used.update(entry.payload.get("terms", {}))
    key = generated_name("term", used.__contains__)
    value = stored_project_value(term, keep_explicit=True)
    op = (SetProjectValue(op="add", path=pointer(("terms", key)), value=value)
          if "terms" in objective.model_fields_set
          else SetProjectValue(op="add", path="/terms", value={key: value}))
    return key, StudioTrialDocumentEdit(kind="objective", edits=[op])


def _stored_choice(project, document, role, regions: StoredRegionResolver):
    """The document ``document`` chosen as ``role``, refused unless it is a document of that role valid as stored."""
    if role == "task":
        return _chosen_task(project, document, regions)
    _chosen_document(project, document, role)
    entry = compose_document(project.documents.get, document, regions=regions)
    if isinstance(entry, ProjectDiagnostic):
        raise ProjectFolderInvalid(entry.detail)
    schema = StoredModelDocument if role == "model" else StoredObjectiveDocument
    try:
        schema.model_validate(entry.payload)
    except ValidationError as error:
        (failure, *_) = validation_failures(error)
        raise ProjectFolderInvalid(
            f"{member_name(project.documents, document)} is not valid at {failure.path()}: {failure.message}"
        ) from error
    return None


def _choice_writes(project, step_kind, step_id, role, document, slots, prefix, bundle, regions: StoredRegionResolver):
    """The writes that point a Train or Synthesize step's ``role`` slot, in ``slots`` at ``prefix``, at ``document``."""
    if role == "training":
        if step_kind != "train":
            raise ProjectFolderInvalid("Only a Train step reads a Training document.")
        return training_document_choice(project, step_id, bundle, document)
    task = _stored_choice(project, document, role, regions)
    reference = {"document": document}
    if role != "task":
        return [_override(f"{prefix}{role}", "replace" if role in slots else "add", reference)]
    if not prefix:
        return [_override("task", "replace" if "task" in slots else "add", reference)]
    if _task_field(task) == "python_task":
        return [
            _override("trial_documents.task", "replace" if "task" in slots else "add", None),
            _override("trial_documents.python_task", "replace" if "python_task" in slots else "add", reference),
        ]
    writes = [_override("trial_documents.task", "replace" if "task" in slots else "add", reference)]
    if "python_task" in slots:
        writes.append(_override("trial_documents.python_task", "remove"))
    return writes


def document_choice(
    folders: ProjectFolderService, project_id: str, body: StudioDocumentChoiceRequest,
    bundle: ApplicationRegistryBundle,
) -> StudioDocumentChoice:
    """The files that point a run's step at a document in one role, computed from the authored step without pairing.

    A choice is refused only for the chosen document; what it does to the rest of the step is a problem of the plan.
    """
    key = RunKey(body.run.variant, body.run.step, body.run.row)
    snapshot = folders.read(project_id, revision=body.revision)
    settled = folders.read_plan(
        project_id, revision=snapshot.revision, source_runs=(key,), steps={(key.variant, key.step)},
    )
    plan = settled.plan
    step = plan.steps.get((key.variant, key.step))
    if step is None or not STEP_KINDS[step.kind].trial_documents:
        raise ProjectFolderInvalid("The selected run has no authored trial pairing.")
    project = snapshot.project
    regions = folders.regions

    def users(name: str) -> frozenset[str]:
        variant_plan = folders.read_variant_plan(project_id, revision=snapshot.revision, variant=key.variant).plan
        return variant_plan.document_users(key.variant, name)

    scope = body.scope or StudioTrialStepScope(kind="step")
    whole = isinstance(scope, StudioTrialStepScope)
    variant = None if key.variant == plan.variants[0] else key.variant
    view = variant_view(plan, project, variant if whole else None)
    target = VariantRuns(kind="variant", variant=variant) if whole and variant else scope
    definition = plan.selected_definitions.get(key)
    if definition is None:
        authored = resolve_step(plan.variant_projects[key.variant], key.step, readers=settled.readers)
        definition = None if isinstance(authored, ProjectDiagnostic) else authored
    payload = definition.payload if definition is not None else authored_payload(view, key.step, regions=regions) or {}
    try:
        if step.kind == "evaluate":
            if body.role == "task" or body.role == "model" and whole:
                _stored_choice(project, body.document, body.role, regions)
            else:
                raise ProjectFolderInvalid("An Evaluate reads its Objective and Training from its subject.")
            reference = {"document": body.document}
            if whole:
                slots = (authored_payload(view, key.step, regions=regions) or {}).get("trial_documents")
                writes = [
                    _override(f"trial_documents.{body.role}", "replace" if body.role in slots else "add", reference)
                    if isinstance(slots, dict) else _override("trial_documents", "add", {body.role: reference}),
                ]
            else:
                writes = _task_selection_writes(definition or _definition(plan, key), reference)
        else:
            slots, prefix = trial_document_slots(payload)
            writes = _choice_writes(
                project, step.kind, key.step, body.role, body.document, slots, prefix, bundle, regions,
            )
        stored = scoped_file(
            project, key.step, target, writes, chosen={key.step},
            users=users, view=view, regions=regions,
        ) if writes else StoredEdit([])
    except (ValueError, TypeError, KeyError) as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    return StudioDocumentChoice(revision=snapshot.revision, files=stored.files)


def trial_authoring(
    folders: ProjectFolderService, project_id: str, body: StudioTrialAuthoringRequest,
    bundle: ApplicationRegistryBundle,
) -> StudioTrialAuthoring:
    key = RunKey(body.run.variant, body.run.step, body.run.row)
    regions = folders.regions
    snapshot = folders.read(project_id, revision=body.revision)
    # An edit compares the whole plan with its candidates to find the runs it reaches.
    settled = folders.read_plan(
        project_id, revision=snapshot.revision, source_runs=(key,),
        steps=None if body.change is not None else {(key.variant, key.step)},
    )
    plan = settled.plan
    step = plan.steps.get((key.variant, key.step))
    if step is None or not STEP_KINDS[step.kind].trial_documents:
        raise ProjectFolderInvalid("The selected run has no authored trial pairing.")
    try:
        project = snapshot.project
        definition = plan.selected_definitions.get(key)
        change = body.change
        if definition is None:
            definition = _definition(plan, key)
        sweep_source = cache(partial(_sweep_source, project, plan, key, definition, regions=regions))
        documents, projected, graph = _pairing(plan, key, bundle, regions, definition=definition)
        stored_task = projected.stored_task or _stored_task_view(
            plan, definition, documents.task_source, regions, scopes=_set_spellings(projected.variables),
        )
        stored_objective = _stored_objective_view(plan, key, definition, regions, documents.objective)
        stored, refused = StoredEdit([]), ()
        created_term = None
        store_choices = None
        if body.store_choice is not None and body.change is None:
            raise ProjectFolderInvalid("A store choice requires the edit it was offered for.")
        if isinstance(change, StudioTrialRelate):
            from feedbax.web.services.trial_relate import related_term

            if projected.pair is None or documents.objective is None:
                raise ProjectFolderInvalid("Relate needs a paired Model, Task, and Objective.")
            term = StoredObjectiveTerm.from_value(
                related_term(change, documents.model, projected.pair, bundle.components),
                label=None, scopes=_set_spellings(projected.variables),
            )
            created_term, change = _objective_term_add(project, definition, step.kind, stored_objective, term, regions)
        elif isinstance(change, StudioTrialObjectiveTermAdd):
            term = StoredObjectiveTerm.from_value(
                change.term, label=change.term.label, scopes=_set_spellings(projected.variables),
            )
            created_term, change = _objective_term_add(project, definition, step.kind, stored_objective, term, regions)
        if change is not None:
            stored, refused, preview = _prepare_edits(
                body, folders, project_id, snapshot.project, settled, key, bundle, definition, documents, projected,
                stored_task, stored_objective, change=change, sweep_source=sweep_source,
            )
            if isinstance(refused, list):
                store_choices, refused = refused, ()
            if preview is not None:
                project, plan = preview
                if changed := plan.selected_definitions.get(key):
                    definition = changed
                    documents, projected, graph = _pairing(plan, key, bundle, regions)
                    stored_task = projected.stored_task or _stored_task_view(
                        plan, definition, documents.task_source, regions, scopes=_set_spellings(projected.variables),
                    )
                    stored_objective = _stored_objective_view(plan, key, definition, regions, documents.objective)
                else:
                    problems = tuple(
                        Problem(code=ProblemCode.STRUCTURE, reason=item.detail)
                        for item in plan.diagnostics
                        if item.step == key.step and item.row in (None, key.row)
                        and item.variant in (None, key.variant)
                    )
                    projected = replace(projected, problems=problems)
                sweep_source = cache(partial(_sweep_source, project, plan, key, definition, regions=regions))
    except (ValueError, TypeError, KeyError) as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    paired = projected.pair
    compiled = paired.task if paired is not None else projected.partial_task
    task = documents.task_source
    own_prefix = "payload." if step.kind == "synthesize" else "payload.trial_documents."
    task_path = (
        _evaluation_task_path(definition) if step.kind == "evaluate"
        else "payload.task" if step.kind == "synthesize" else f"{own_prefix}{_task_field(task)}"
    )
    model_document = definition.document_ids.get(f"{own_prefix}model")
    objective_path = "inputs.objective" if step.kind == "evaluate" else f"{own_prefix}objective"
    objective_document = definition.document_ids.get(objective_path)
    objective_source = StudioTrialObjectiveSource(kind="own", step=key.step) if documents.objective is not None else None
    if isinstance(documents, _InitialTrialDocuments):
        model_document = definition.document_ids.get("inputs.subject")
        subject = definition.input_documents["subject"]
        if subject.schema_id == LOADED_MODEL_SCHEMA_ID:
            model_document = model_document or LoadedModelDocument.model_validate(subject.payload).model.document
    task_source = None
    task_field_sources = {}
    reset_model = documents.model
    if step.kind == "evaluate" and (upstream := evaluate_subject(definition)):
        producer = plan.row(upstream[0])
        if producer is not None:
            upstream_prefix = "payload." if producer.kind == "synthesize" else "payload.trial_documents."
            model_document = producer.document_ids.get(f"{upstream_prefix}model")
            if objective_document is None:
                objective_document = producer.document_ids.get(f"{upstream_prefix}objective")
        if model_document is not None:
            authored_model = compose_document(project.documents.get, model_document, regions=regions)
            if not isinstance(authored_model, ProjectDiagnostic):
                reset_model = StoredModelDocument.model_validate(authored_model.payload).lower(bundle.components)
        if "objective" not in definition.input_documents:
            objective_source = StudioTrialObjectiveSource(
                kind="synthesize" if producer is not None and producer.kind == "synthesize" else "train",
                step=upstream[0].step,
            )
        task_source = evaluate_value_source(plan, upstream[1], variant=key.variant)
        for target, origin_path in projected.task_origins.items():
            if target[0] != "task":
                continue
            origin = definition.sources.get(f"/payload{origin_path}/value") or definition.sources.get(
                f"/payload{origin_path}/op",
            )
            if origin is not None:
                source = evaluate_value_source(plan, origin, variant=key.variant, evaluate_step=key.step)
                if target == ("task",):
                    task_source = source
                else:
                    task_field_sources[target[-1]] = source
    row = plan.row(key)
    output_paths = {_output_address(port.id).to_text(): (port.name,)
                    for port in documents.model.ports.outputs} | projected.output_paths
    authored_signals = (
        {signal.id: signal for signal in task.signals} if isinstance(task, TaskDocument)
        else task.signals if isinstance(task, StoredTaskDocument) else {}
    )

    def expression(path):
        if (authored := projected.family_editor.fields.get(path)) is not None:
            return authored.expression
        document = _field_document(documents, path[0])
        if (path[:2] == ("task", "variables") and len(path) == 4 and path[3] in ("value", "count")
                and (entry := projected.set_variables.get(path[2])) is not None):
            if entry.source.over is not None:
                value = getattr(entry.source.task_variables[entry.origin.variable], path[3])
                return lower_expression(value) if value is not None else None
            if isinstance(task, StoredTaskDocument) and entry.preview is not None:
                return getattr(_set_entry_variable(path[2], entry), path[3])
        if path[0] == "objective" and stored_objective is not None:
            found = site_expression(stored_objective, tuple(map(str, path[1:])))
            return lower_expression(found) if found is not None else None
        raw_path = tuple(map(str, path[1:]))
        if document is None:
            if path[0] != "task" or not isinstance(task, StoredTaskDocument):
                return None
            stored = site_expression(task, raw_path)
            found = lower_expression(stored) if stored is not None else None
        else:
            if _epoch_end_field(path, "limit"):
                stored_limit = at(document, raw_path)
                if isinstance(stored_limit, TimeValue):
                    return LiteralValue(value=stored_limit.value, unit=stored_limit.unit)
            found = site_expression(document, raw_path)
        if found is None and path[0] == "task" and path[1] == "signals" and path[3:] == ("absent",):
            signal = authored_signals[path[2]]
            return zero(signal.type.base, signal.type.shape)
        return found

    def sweep(path, site, label):
        if paired is None or _epoch_end_field(path, "limit"):
            return None
        return _field_sweep(project, key, path, site, label, sweep_source)

    clock = documents.model.step_seconds
    period = clock if isinstance(clock, float) else None
    fields = []
    sites = FieldSiteIndex()
    menu_fields: dict[str, TrialExpressionField] = {}
    objective_use = (
        ObjectiveUse.INHERITED if objective_source is not None and objective_source.kind != "own"
        else ObjectiveUse.TRAIN
    )
    for path, site in projected.fields.items():
        if path[:2] == ("task", "signals") and path[2] not in authored_signals:
            continue  # Internal gate and operand signals are not editable Task fields.
        fields.extend(_trial_fields(
            path, site, expression(path), bundle.expression_functions, sweep, row, projected.problems,
            output_paths, period, menu_fields, sites, objective_use=objective_use,
            authored=projected.family_editor.fields.get(path),
            family=pointer(path[:3]) in projected.family_editor.families,
        ))
    set_fields = trial_set_fields(plan.variant_projects[key.variant], plan.run_set_fields(key))
    if set_fields:
        site = _set_condition_site(definition, projected)
        fields.extend(
            _condition_field(placement, site, bundle.expression_functions, row, menu_fields, sites)
            for placement in set_fields
        )
    field_problems = [
        problem for field in fields for problem in field.problems
        if not _held_problems(problem.path, projected.problems)
    ]
    tasks, task_problems = _task_choices(folders, project, documents, bundle, graph, objective_use)
    resets = [
        StudioTrialReset(
            address=field.address, address_text=field.address.to_authored_text(),
            path=task_start_path(reset_model, field.address), type=field.type, finest=field.finest,
            required=field.required,
        )
        for field in projected.resets
    ]
    reset_keys = {reset.address_text for reset in resets}
    structure = None
    if isinstance(stored_task, StoredTaskDocument):
        scoped = {
            id: item.source.task_variables[item.origin.variable]
            for id, item in projected.set_variables.items() if item.scoped
        }
        if isinstance(task, TaskDocument):
            structure = StudioTrialTaskStructure(
                task=task, stored=stored_task, spellings=_set_spellings(projected.variables), scoped=scoped,
            )
        stored_task = shown_task(stored_task, scoped)
    unresolved_links = [
        StudioTrialUnresolvedLink(key=key, path=task_start_path(reset_model, ModelAddress.from_authored_text(key)))
        for key in stored_task.links if key not in reset_keys
    ] if isinstance(stored_task, StoredTaskDocument) else []
    return StudioTrialAuthoring(
        revision=snapshot.revision, run=body.run,
        view=folders.trial_views.remember(
            PreparedTrialView(project_id, snapshot.revision, key, dict(menu_fields)), read=body.change is None,
        ),
        structure=structure,
        model=model_document,
        task_document=definition.document_ids.get(task_path) if task_path else None,
        objective_document=objective_document,
        task=stored_task, objective=stored_objective, objective_source=objective_source,
        objective_term_values={
            key: StudioObjectiveTermValues(enabled=term.enabled, reduction=term.reduction)
            for key, term in (stored_objective.terms.items() if stored_objective is not None else ())
        },
        families=projected.family_editor.families,
        task_changed=changed_from_base(
            project, _whole_document(definition, task_path) if task_path else None, regions=regions,
        ),
        objective_changed=changed_from_base(project, _whole_document(
            definition, objective_path,
        ), regions=regions) if objective_source is not None and objective_source.kind == "own" else [],
        task_source=task_source, task_field_sources=task_field_sources,
        set_fields=set_fields,
        task_types=[StudioTaskType(type=key, label=entry.label, parameter_schema=entry.parameters.model_json_schema())
                    for key in bundle.python_tasks.keys() if (entry := bundle.python_tasks.resolve(key))],
        variables=_studio_variables(projected), signals=list(projected.signals), epochs=list(projected.epochs),
        epoch_instances=list(projected.epoch_instances),
        period_seconds=period,
        n_steps=compiled.n_steps if compiled else None,
        batch_size=_batch_size(step.kind, definition.payload),
        reads_model=compiled.reads_model if compiled else False,
        tasks=tasks, task_problems=task_problems,
        input_bindings=documents.input_bindings, inputs=_input_rows(documents, projected),
        outputs=[StudioTrialOutput(
            address=ModelAddress.from_text(value.id),
            value=value.model_copy(update={"name": ".".join(output_paths.get(value.id, (value.name,)))}),
        ) for value in paired.model.outputs] if paired else [],
        resets=resets, unresolved_links=unresolved_links,
        fields=fields, **sites.tables(fields), problems=[
            *(_authored_trial_problem(problem) for problem in (*projected.problems, *field_problems)), *refused,
        ],
        created_term=created_term if stored.files or stored.created else None,
        files=stored.files, created=list(stored.created),
        store_choices=store_choices,
    )

