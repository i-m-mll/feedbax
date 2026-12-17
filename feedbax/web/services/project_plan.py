"""Join the acknowledged compiler projection to observed Jobs attempts."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from datetime import timedelta
from functools import cache, cached_property, partial
from itertools import chain, count
import logging
import weakref
from math import isfinite, prod
import json
from mimetypes import guess_type
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict
from uuid import UUID
from urllib.parse import quote

import numpy as np
from pydantic import JsonValue
from pydantic_core import to_json

from feedbax._secure_fs import directory_operation
from feedbax.contracts.base import StrictModel, diagnostic_detail
from feedbax.feeds import Journal, ReadAgain, weakly
from feedbax.analysis.report_document import PLOTLY_SCRIPT_NAME, REPORT_HTML_NAME, report_content_security_policy
from feedbax.execution.trial_resolution import evaluation_conditions
from feedbax.contracts._request_codec import same_typed_value
from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetDescriptor, FieldDescriptor, OutputNotKept
from feedbax.contracts.effective_success import (
    BoundMember, NotKeptProduct, ReceiptProduct, Success, read_effective_request, success_content_ref,
)
from feedbax.contracts.expression_values import Expression
from feedbax.contracts.execution_target import LOCAL_TARGET_ID, SessionTarget, TargetId
from feedbax.contracts.figure_document import PLOTLY_FIGURE_ROLE, FigureDocument, PlotlyFigurePort
from feedbax.contracts.method_checkpoint import TRAIN_METRIC_HISTORY_MEDIA_TYPE
from feedbax.contracts.step_numbers import STEP_LABELS, StepNames, StepNumber
from feedbax.contracts.studio_figure import FigureTaskNames
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.table_document import (
    TABLE_MEDIA_TYPE, TABLE_ROLE, StoredTableContent, TableDocument, TablePort, TableProduct,
)
from feedbax.contracts.model_address import FieldElement
from feedbax.contracts.objective_document import ObjectiveDocument
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.intent_diff import first_request_change
from feedbax.contracts.jobs import (
    JobProgress,
    StudioJobEvent,
    StudioVenueStream,
    StudioEvaluationCheckpointAttempt,
    StudioActivityJob,
    StudioBoundBestSubject,
    StudioJobSubmission,
    StudioSubmissionActor,
    JobStatus,
    RunAction,
    StudioBestRankGroup,
    StudioPlanEdge,
    StudioPlanElement,
    StudioPlanElementRequest,
    StudioPlanEvaluationRow,
    StudioPlanFollowedInput,
    StudioRunFollowed,
    StudioRunFollowedMember,
    StudioPlanInput,
    StudioPlanMap,
    StudioPlanMapRow,
    StudioPlanRequest,
    StudioPlanStep,
    StudioSetUse,
    StudioPlanStepAddress,
    StudioPlanCheckFailed,
    StudioPlanStepCheck,
    StudioPlanStepChecked,
    StudioPlanStepCompiled,
    StudioCheckFailure,
    StudioPlanStepFailure,
    StudioPlanStructure,
    StudioStoppedCheckpoint,
    StudioPlanSubset,
    StudioPlanTrainRow,
    StudioProjectWindowMap,
    StudioProjectWindowMapAxis,
    StudioProjectWindowMapCoordinate,
    StudioProjectWindowMapInputAxis,
    StudioProjectWindowMapEdge,
    StudioProjectWindowMapElement,
    StudioProjectWindowMapRequest,
    StudioProjectWindowMapException,
    StudioFigureRole, StudioProjectWindowMapFigure, StudioProjectWindowMapVariant,
    StudioProjectWindowMapInput,
    StudioDefinitionChange,
    StudioProjectWindowMapRow,
    StudioProjectWindowMapStep,
    StudioStepEditor,
    StudioProjectWindowMapSubset,
    StudioEvaluationCheckpointSeries,
    StudioEvaluationObjectiveSeries,
    StudioSavedEvaluationRead,
    StudioSavedEvaluationReplayRequest,
    StudioSavedEvaluationResult,
    StudioRunAttempt,
    StudioSavedEvaluationRow,
    StudioResultNotice,
    StudioRunDetails,
    StudioEvaluationResultDetail,
    StudioRunDetail,
    StudioStepTrials,
    StudioSavedLightHistory,
    StudioSavedLightResult,
    StudioSavedTrainAttempt,
    StudioSavedTrainChange,
    StudioSavedTrainKey,
    StudioSavedTrainResult,
    StudioSavedTrainRow,
    StudioSavedTrainRuns,
    StudioTrialName,
)
from feedbax.contracts.project import InlineBase, Step
from feedbax.contracts.rollout import ROLLOUT_TYPE
from feedbax.contracts.project_inputs import (
    BatchCheckpoint, BoundRank, FollowedReference, InputBinding, SelectedAxisValue, StepReference, SubsetTerms,
    producer_member_key, step_selections, subset_to_rows,
)
from feedbax.contracts.studio_analyze import StudioOperationDatasetPage, StudioRemovedName
from feedbax.contracts.studio_place import (
    StudioStepPlace, definition_place, document_path, path_parts, variation_targets,
)
from feedbax.contracts.studio_project import AuthoredFileAddress
from feedbax.contracts.studio_subset import (
    StudioRunRuleCheck, StudioRunRuleChosen, StudioRunRuleRefused, StudioRunRuleRequest, StudioSubsetToRowsEdit,
    StudioSubsetToRowsRequest,
)
from feedbax.contracts.project_io import project_declaration_name
from feedbax.planner.project_plan import (
    DefinitionMember, ElementKey, LabelName, PlannedAnalyzeRun, PlannedElement, PlannedInput, PlannedRow, PlannedRun, PlannedSubset,
    ProjectPlan, RunKey, row_inputs,
    RunProblem,
    authored_request_change, common_train_metrics, planned_input_groups,
)
from feedbax.planner.compile_session import Advanced, CompiledSteps, StepAt
from feedbax.planner.figure_names import dataset_view_names
from feedbax.planner.plan_requests import run_key
from feedbax.planner.stored_step_names import Maker, RemovedName, StoredName, stored_step_names
from feedbax.planner.trial_names import TrialNameParts, numbered_trial_parts, trial_labels
from feedbax.contracts.project_resolution import ProjectDiagnostic, ResolutionCode, diagnostic_refusal
from feedbax.contracts.receipt_validity import VersionNotice
from feedbax.contracts.refusal import defect_ref, CannotRunRequest, DatasetFieldMissing, JobMissing, NotReproducible, ObjectInTrash, PlanHasNoRun, PlanHasNoStep, Place, Refusal, Refused, UndeclaredMetric
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.result_address import parse_labels
from feedbax.contracts.project_sweep import (
    Axis, CheckpointRuleAxis, GeneratedAxis, InputAxis, NamedAxis, SetAxis, authored_sweep_axis_name, axis_kind, axis_coordinates, model_field_target,
    PatchValue, Sweep, SweepCoordinate, patched_bindings, patched_set_fields, set_field_target, set_field_use,
    sweep_value_name,
)
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.contracts.run_rule import (
    METRIC_CONDITION_FALSE, RuleRefusal, bind_metric_conditions, choose, metric_condition_holds,
)
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import (
    BatchMember, BatchSetMember, BestRank, ConditionalProduct, ContentRef, LastMember, ProductRef, RequestId, RequestInputs,
    UpdateSeriesMember, is_synthesized_model_product,
)
from feedbax.contracts.request_specs import (
    DocumentTrainingRequestSpec, EvaluationRequestSpec, RenderRequestSpec, SynthesisRequestSpec,
)
from feedbax.contracts.task_document import TaskSource
from feedbax.contracts.trial_clock import StudioSavedFigureMeanRequest
from feedbax.contracts.trial_record import StudioTrialReplayResponse
from feedbax.dataset import Dataset
from feedbax.persistence.dataset import dataset_member, open_stored_dataset, read_descriptor_object
from feedbax.host.job_completion import read_stored_training_binding
from feedbax.host.held_outputs import HELD_DIRECTORY, RELEASED
from feedbax.contracts.train_guard import Guard
from feedbax import phases
from feedbax.job_requests import JobConflict, ResumedRun
from feedbax.jobs import (
    EVALUATION_SUBJECT_REQUIRED,
    admission_steps,
    counted,
    AutomaticRuns,
    StepGuards,
    resumed_run,
    job_missing,
    StoreReads,
    JobService,
    PlanRunAdmission,
    SideRunAdmission,
    PlanJobAttempt,
    PlanJobAttempts,
    PlanJobReader,
    active_plan_attempt,
    plan_attempt_key,
    saved_request_status,
    stream_events,
)
from feedbax.job_status import host_absent
from feedbax.keeping import noted, underway, wait_for_reads
from feedbax.orchestration.session_jobs import ApprovedRowStatus
from feedbax.project_folder import KEPT_COMPILE_SESSIONS, PlanProgress, SavedProjectPlans
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import read_result
from feedbax.persistence.store_damage import Unreadable, inspect_without_recording
from feedbax.persistence.trash import unreadable
from feedbax.result_accounts import UNREAD, BoundBest, EvaluationDetail, ResultView, store_followed
from feedbax.persistence.canonical_evaluate import (
    EvaluationResult, decode_evaluation_request, decode_rollout_request, read_evaluation_objective,
)
from feedbax.host.live_evaluate import live_objective_series
from feedbax.contracts.rollout import CannotRun
from feedbax.project_model_selection import trial_document_slots
from feedbax.tasks.registry import PythonTaskRegistry
from feedbax.validity.admission import retired_form
from feedbax.web.services.axis_values import gather_axes
from feedbax.web.services.set_authoring import trial_set_choices
from feedbax.web.services.job_activity import HostEvent, JobActivity
from feedbax.web.services.kept_statuses import KeptStatuses
from feedbax.web.services.plan_parts import PlanPart, held_parts, joined_lists, next_part
from feedbax.web.services.project_folder import ProjectFolderService, SettledProjectPlan
from feedbax.project_location import ProjectFolderInvalid
from feedbax.project_members import figure_role_names

if TYPE_CHECKING:
    from feedbax.web.services.remote_runs import ProjectRemoteRuns

_log = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class TrainRowHistory:
    status: JobStatus
    reason: str | None
    result: StudioSavedTrainResult | None
    previous_of: Callable[[], StudioSavedTrainResult | None]
    """The previous result, read when a response shows it."""
    change: StudioSavedTrainChange | None

    @cached_property
    def previous(self) -> StudioSavedTrainResult | None:
        return self.previous_of()

    def _shown(self) -> tuple:
        return self.status, self.reason, self.result, self.previous, self.change

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TrainRowHistory) and self._shown() == other._shown()

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class PlanStatusRow:
    key: RunKey | ElementKey
    label: str
    status: JobStatus
    reason: str | None
    requests: tuple[PlanStatusRow, ...] = ()
    """The requests of an element that maps over labels, whose summary this row is."""
    element_action: RunAction | None = None

    @property
    def on_run(self) -> RunAction:
        return self.element_action or run_action(self.status)

    def flattened(self) -> Iterator[PlanStatusRow]:
        yield self
        yield from self.requests


@dataclass(frozen=True)
class LightHistory:
    status: JobStatus
    reason: str | None
    result: StudioSavedLightResult | None
    previous: StudioSavedLightResult | None
    changed: StudioDefinitionChange | None = None


@dataclass(frozen=True)
class SavedLightProduct:
    content: bytes
    media_type: str
    content_security_policy: str | None = None


@dataclass(frozen=True)
class ProjectPlanRead:
    settled: SettledProjectPlan
    jobs: PlanJobAttempts
    attempts_by_run: Mapping[RunKey, tuple[PlanJobAttempt, ...]]
    history: Mapping[RunKey, TrainRowHistory]
    evaluations: EvaluationRows
    evaluation_problems: tuple[Refusal, ...]
    light: Mapping[RunKey | ElementKey, LightHistory]
    openings: Mapping[RunKey, ApprovedRowStatus] = field(default_factory=dict)
    steps: frozenset[StepAt] | None = None
    """The steps whose requests were read; none for every step of the plan."""

    @cached_property
    def upstream_edges(self) -> dict[RunKey, dict[RunKey, bool]]:
        return self.upstream_edges_of(None)

    def upstream_edges_of(self, steps: Collection[StepAt] | None) -> dict[RunKey, dict[RunKey, bool]]:
        """Group prerequisites by consumer and mark the bindings already held by the current producer: of the
        consumers of ``steps``, or of every step."""
        return {
            row.key: upstream for row in self.settled.plan.rows_of(steps) if (upstream := self.upstream_of(row.key))
        }

    def upstream_of(self, key: RunKey) -> dict[RunKey, bool]:
        """The rows row ``key`` reads, each marked when the current producer already holds every binding of it."""
        plan = self.settled.plan
        upstream: dict[RunKey, bool] = {}
        for binding in plan.inputs_of(key):
            for source in binding.sources:
                upstream[source] = upstream.get(source, True) and _settled_checkpoint(binding, plan.row(source), self.jobs)
        return upstream

    def status_rows(self, steps: Collection[StepAt] | None = None) -> Iterator[PlanStatusRow]:
        """Project saved attempt states and the compiler's refused rows and elements: of ``steps``, or of every step
        this read read."""
        plan = self.settled.plan
        steps = self.steps if steps is None else steps

        for row in plan.rows_of(steps):
            label = row.label or row.key.row
            observed = (
                self.history.get(row.key) or self.evaluations.standings.get(row.key) or self.light.get(row.key)
            )
            if observed is not None:
                yield PlanStatusRow(row.key, label, observed.status, observed.reason)
                continue

            row_problems = []
            element_problems: dict[str, list[ProjectDiagnostic]] = defaultdict(list)
            for problem in plan.row_problems(row.key):
                if problem.element is None:
                    row_problems.append(problem)
                else:
                    element_problems[problem.element].append(problem)
            if isinstance(row, PlannedAnalyzeRun):
                states = []
                for name in dict.fromkeys((*(key.name for key in row.elements), *element_problems)):
                    requests = [
                        PlanStatusRow(element.key, label, observed.status, observed.reason)
                        if (observed := self.light.get(element.key)) is not None
                        else _planned_status(element.key, label, element_problems[name])
                        for element in row.requests(name)
                    ]
                    key = ElementKey(row.key, name)
                    if not requests:
                        states.append(_planned_status(key, label, element_problems[name]))
                    elif len(requests) == 1 and requests[0].key == key:
                        states.append(requests[0])
                    else:
                        states.append(replace(
                            _analysis_status(key, label, element_problems[name], requests), requests=tuple(requests),
                        ))
                yield _analysis_status(row.key, label, list(plan.row_problems(row.key)), states)
                yield from states
            elif isinstance(row, PlannedRun):
                yield _planned_status(row.key, label, [*row_problems, *row.problems])
            else:
                reason = None if row_problems or row.problems else "No request could be planned."
                yield PlanStatusRow(row.key, label, JobStatus.CANNOT_RUN, reason)

    @cached_property
    def _step_statuses(self) -> dict[StepAt, dict[RunKey, PlanStatusRow]]:
        return {}

    def status_of(self, key: RunKey) -> PlanStatusRow:
        """Planned run ``key``'s status, as `status_rows` gives its step's."""
        at = key.variant, key.step
        if (statuses := self._step_statuses.get(at)) is None:
            statuses = self._step_statuses[at] = {
                row.key: row for row in self.status_rows((at,)) if isinstance(row.key, RunKey)
            }
        return statuses[key]

    def trash_problems(self, steps: Collection[StepAt] | None) -> Iterator[ObjectInTrash]:
        """For each run of ``steps`` whose result has an object in the trash, the removal that holds it, once."""
        for row in self.settled.plan.rows_of(steps):
            if not isinstance(row, (PlannedRun, PlannedAnalyzeRun)):
                continue
            at = Place(variant=row.key.variant, step=row.key.step, row=row.key.row)
            yield from dict.fromkeys(
                trash.within(at) for request in _row_requests(row)
                if (attempts := self.jobs.by_request.get(request)) and (trash := attempts[-1].trash) is not None
            )

    def remade_problems(self, steps: Collection[StepAt] | None) -> Iterator[NotReproducible]:
        """For each run of ``steps``, and each Analyze element of one, whose result made an output again differently
        from the result it superseded, the Problem naming that output."""
        for row in self.settled.plan.rows_of(steps):
            if isinstance(row, PlannedRun):
                places = ((row.request_id, Place(variant=row.key.variant, step=row.key.step, row=row.key.row)),)
            elif isinstance(row, PlannedAnalyzeRun):
                places = tuple((element.request_id, Place(
                    variant=row.key.variant, step=row.key.step, row=row.key.row,
                    path=key.payload_path("analyze"), part=definition_place(
                        tuple(key.payload_path("analyze").split(".")), lambda _slot: None, element=key.name, element_name=element.label,
                    ),
                )) for key, element in row.elements.items())
            else:
                continue
            for request, at in places:
                result = next((
                    attempt for attempt in reversed(self.jobs.by_request.get(request, ()))
                    if attempt.status is JobStatus.SUCCEEDED
                ), None)
                if result is not None and result.differs:
                    yield NotReproducible(output=result.differs[0], at=at)

    def latest_attempt(self, key: RunKey | ElementKey) -> PlanJobAttempt | None:
        """The latest attempt of a run's Train or Evaluate request, or of a Report, Synthesize or Analyze element's."""
        attempts = self.attempts_by_run.get(key) if isinstance(key, RunKey) else None
        if not attempts and (node := self.settled.plan.light_requests.get(key)) is not None:
            attempts = self.jobs.by_request.get(node.request_id)
        return attempts[-1] if attempts else None

    def live(self, key: RunKey) -> tuple[str | None, JobProgress | None, int | None]:
        """The phase, progress and running start of the run's live work. An Analyze run's is that of its requests:
        one request's own, or of several, the share of requests done with each running one's share counted in."""
        row = self.settled.plan.row(key)
        if not isinstance(row, PlannedAnalyzeRun):
            latest = self.latest_attempt(key)
            return (latest.phase, latest.progress, latest.running_since_ms) if latest is not None else (None, None, None)
        latest = {element: self.latest_attempt(element) for element in row.elements}
        live = [attempt for attempt in latest.values() if attempt is not None and attempt.status in _LIVE_ANALYSIS]
        if not live:
            return None, None, None
        started = [attempt.running_since_ms for attempt in live if attempt.running_since_ms is not None]
        since = min(started) if started else None
        if len(latest) == 1:
            return live[0].phase, live[0].progress, since
        done = sum(
            (observed := self.light.get(element)) is not None and observed.status is JobStatus.SUCCEEDED
            for element in latest
        )
        running = sum(attempt.progress.fraction for attempt in live if attempt.progress is not None)
        progress = JobProgress(fraction=(done + running) / len(latest), completed=done, total=len(latest))
        return live[0].phase, progress, since

    def live_target(self, key: RunKey, status: PlanStatusRow) -> TargetId | None:
        if status.on_run != "live":
            return None
        if (opening := self.openings.get(key)) is not None:
            return opening.target
        attempt = active_plan_attempt(self.attempts_by_run.get(key, ()))
        if attempt is not None and isinstance(attempt.target, SessionTarget):
            return attempt.target.profile
        return None

    @classmethod
    def without_history(cls, settled: SettledProjectPlan) -> ProjectPlanRead:
        jobs = PlanJobAttempts({}, host_answered=False)
        return cls(
            settled, jobs, {}, _train_history(settled, jobs, ResultView(settled.store_path)), EvaluationRows({}), (), {},
        )

    def response(
        self, *, include_window_map: bool, variants: tuple[str, ...] | None = None,
        evaluation_tasks: PythonTaskRegistry | None = None,
        steps: Collection[StepAt] | None = None, planned: StudioPlanMap | None = None,
    ) -> StudioSavedTrainRuns:
        """The reply for every step this read read, or for ``steps`` with ``planned`` as their plan map."""
        steps = self.steps if steps is None else steps
        result = StudioSavedTrainRuns(
            revision=self.settled.revision,
            host_answered=self.jobs.host_answered,
            rows=[
                _with_results(
                    StudioSavedTrainRow, _planned_train(run),
                    attempts=[
                        StudioSavedTrainAttempt.model_validate(attempt.read(), from_attributes=True)
                        for attempt in self.attempts_by_run.get(run.key, ())
                    ],
                    status=self.history[run.key].status,
                    reason=self.history[run.key].reason,
                    result=self.history[run.key].result,
                    previous=self.history[run.key].previous,
                    change=self.history[run.key].change,
                    previous_attempts=[
                        StudioSavedTrainAttempt.model_validate(attempt.read(), from_attributes=True)
                        for attempt in self.previous_train_attempts(run)
                    ],
                )
                for run in self.settled.plan.runs_of(steps)
                if run.kind == "train" and (variants is None or run.key.variant in variants)
            ],
        )
        if include_window_map:
            result.window_map = self.window_map(
                variants=variants, evaluation_tasks=evaluation_tasks, steps=steps, planned=planned,
            )
        return result

    def previous_train_attempts(self, run: PlannedRun) -> tuple[PlanJobAttempt, ...]:
        previous = self.history[run.key].previous
        if previous is None or previous.request_id == run.request_id:
            return ()
        attempts = self.jobs.by_request[previous.request_id]
        by_id = {attempt.job_id: attempt for attempt in attempts}
        lineage = []
        job_id: str | None = previous.job_id
        while job_id is not None:
            attempt = by_id.pop(job_id, None)
            if attempt is None:
                break
            lineage.append(attempt)
            job_id = attempt.continues
        return tuple(reversed(lineage))

    def window_map(
        self, *, variants: tuple[str, ...] | None = None,
        evaluation_tasks: PythonTaskRegistry | None = None,
        steps: Collection[StepAt] | None = None, planned: StudioPlanMap | None = None,
    ) -> StudioProjectWindowMap:
        """Add what the results say to the plan's own map: of every step this read read, or of ``steps``, whose map
        is ``planned`` when given."""
        plan = self.settled.plan
        steps = self.steps if steps is None else steps
        if planned is None:
            planned = plan_map(
                self.settled, variants=variants, evaluation_tasks=evaluation_tasks, steps=steps,
                diagnostics=None if steps is None else [
                    problem for problem in plan.diagnostics
                    if any(problem.step == step and problem.variant in (None, variant) for variant, step in steps)
                ],
            )
        statuses = {item.key: item for row in self.status_rows(steps) for item in row.flattened()}

        counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        for key, status in statuses.items():
            if isinstance(key, RunKey) and status.status is not JobStatus.NOT_CHOSEN:
                counts[key.variant, key.step][status.status.value] += 1

        rule_metrics: dict[tuple[str, str], set[str]] = defaultdict(set)
        for key, attempts in (
            self.attempts_by_run.items() if steps is None else (
                (run.key, attempts) for run in plan.runs_of(steps)
                if (attempts := self.attempts_by_run.get(run.key)) is not None
            )
        ):
            # An attempt not read is of the same request as the read result, and reports the same metrics.
            for attempt in attempts:
                rule_metrics[key.variant, key.step].update(attempt.metric_names)

        check_metric = _final_metric_check(self.settled, self.history)

        def subset_of(step: StudioPlanStep, item: StudioPlanInput) -> StudioProjectWindowMapSubset | None:
            if item.subset is None:
                return None
            subset = plan.subsets.get((step.variant, step.step_id, item.id))
            if subset is None or (conditions := subset.metric_conditions) is None:
                return _with_results(StudioProjectWindowMapSubset, item.subset)
            members = _settled_metric_members(subset.members, lambda key: (
                check_metric(key, condition.request_id, condition.conditions)
                if (condition := conditions.get(key)) is not None else None
            ))
            return _with_results(StudioProjectWindowMapSubset, item.subset, **_subset_members(
                subset, members,
                listed=evaluation_tasks is not None and step.kind == "evaluate" and item.id.partition(".")[0] == "subject",
            ))

        def row_results(row: StudioPlanMapRow) -> StudioProjectWindowMapRow:
            key = RunKey(row.key.variant, row.key.step, row.key.row)
            status, light, opening = statuses[key], self.light.get(key), self.openings.get(key)
            phase, progress, since = self.live(key)
            return _with_results(
                StudioProjectWindowMapRow, row,
                status=status.status, on_run=status.on_run, reason=status.reason,
                live_target=self.live_target(key, status),
                opening_step=opening.opening_step if opening is not None else None,
                phase=phase, progress=progress, running_since_ms=since,
                collection_progress=next((
                    attempt.collection_progress for attempt in reversed(self.attempts_by_run.get(key, ()))
                    if attempt.status == JobStatus.COLLECTING
                ), None),
                light=StudioSavedLightHistory(result=light.result, previous=light.previous, changed=light.changed)
                if light is not None else None,
            )

        def element_results(
            planned: StudioPlanElement, requests: Sequence[PlannedElement],
        ) -> StudioProjectWindowMapElement:
            status = statuses[ElementKey(requests[0].key.run, planned.name)]
            return _with_results(
                StudioProjectWindowMapElement, planned, status=status.status, reason=status.reason,
                requests=[
                    _with_results(
                        StudioProjectWindowMapRequest, request,
                        status=statuses[element.key].status, reason=statuses[element.key].reason,
                        **({"result": light.result, "previous": light.previous, "changed": light.changed}
                           if (light := self.light.get(element.key)) is not None else {}),
                    )
                    for request, element in zip(planned.requests, requests, strict=True)
                ],
            )

        def includes(variant: str | None, step: str | None) -> bool:
            return (variants is None or variant is None or variant in variants) and (
                steps is None or (variant, step) in steps
            )

        return _with_results(
            StudioProjectWindowMap, planned,
            steps=[
                _with_results(
                    StudioProjectWindowMapStep, step,
                    inputs=[
                        _with_results(StudioProjectWindowMapInput, item, subset=subset_of(step, item))
                        for item in step.inputs
                    ],
                    status_counts=dict(counts[step.variant, step.step_id]),
                    rule_metrics=sorted(rule_metrics[step.variant, step.step_id]),
                )
                for step in planned.steps
            ],
            rows=[row_results(row) for row in planned.rows],
            edges=[
                _with_results(StudioProjectWindowMapEdge, edge, settled=settled)
                for edge, settled in zip(planned.edges, (
                    settled for consumer, upstream in (
                        self.upstream_edges if steps is None else self.upstream_edges_of(steps)
                    ).items() if includes(consumer.variant, consumer.step)
                    for settled in upstream.values()
                ), strict=True)
            ],
            problems=[
                *planned.problems,
                *(problem for problem in self.evaluation_problems if includes(problem.at.variant, problem.at.step)),
                *(problem for problem in self.remade_problems(steps) if includes(problem.at.variant, problem.at.step)),
                *(problem for problem in self.trash_problems(steps) if includes(problem.at.variant, problem.at.step)),
                *(UndeclaredMetric(detail=attempts[-1].metric_problem, at=Place(
                    variant=row.key.variant, step=row.key.step, row=row.key.row, path="method",
                    part=definition_place(("method",), row.document_ids.get),
                )) for row in plan.rows_of(steps) if includes(row.key.variant, row.key.step)
                    if (attempts := self.attempts_by_run.get(row.key)) and attempts[-1].metric_problem is not None),
            ],
            evaluations=[
                row for row in (
                    self.evaluations.values() if steps is None
                    else (self.evaluations[run.key] for run in plan.runs_of(steps) if run.key in self.evaluations)
                ) if includes(row.key.variant, row.key.step)
            ],
            analysis_elements=[
                element_results(element, requests)
                for element, requests in zip(planned.analysis_elements, (
                    requests for (run, _), requests in _by_element(plan.elements_of(steps)).items()
                    if includes(run.variant, run.step)
                ), strict=True)
            ],
        )


def _within(key: RunKey | ElementKey, steps: Collection[StepAt] | None) -> bool:
    run = key.run if isinstance(key, ElementKey) else key
    return steps is None or (run.variant, run.step) in steps


def _with_results[T: StrictModel](kind: type[T], planned: StrictModel, **results: object) -> T:
    """``planned`` as the ``kind`` that also states ``results``."""
    return kind(**{name: getattr(planned, name) for name in planned.model_fields_set} | results)


def _subset_members(subset: PlannedSubset, members: Sequence[RunKey], *, listed: bool) -> dict[str, Any]:
    return {
        "count": len(subset.ranks or members),
        "members": [
            StudioSavedTrainKey.model_validate(member, from_attributes=True) for member in members
        ] if listed else None,
    }


def _read_outputs(consumer: PlannedRow, producer: RunKey) -> list[str]:
    """The outputs of ``producer`` that ``consumer`` names, through its own members and its elements' members."""
    elements = consumer.elements.values() if isinstance(consumer, PlannedAnalyzeRun) else ()
    bindings = chain(row_inputs(consumer), *(chain.from_iterable(element.inputs.values()) for element in elements))
    return list(dict.fromkeys(item for binding in bindings if producer in binding.sources for item in binding.items))


def _planned_train(run: PlannedRun) -> StudioPlanTrainRow:
    return StudioPlanTrainRow(
        key=StudioSavedTrainKey.model_validate(run.key, from_attributes=True),
        name=run.name, label=run.label, request_id=run.request_id,
    )


def _planned_evaluation(run: PlannedRun) -> StudioPlanEvaluationRow:
    series = None
    rule = None
    planned = run.inputs.get("subject")
    reference = planned.member.reference if planned is not None else None
    if isinstance(reference, ProductRef):
        match reference.select:
            case UpdateSeriesMember(rule=rule, updates=updates):
                assert planned is not None
                series = StudioEvaluationCheckpointSeries(
                    subject=StudioSavedTrainKey.model_validate(planned.producer, from_attributes=True),
                    requested=list(updates),
                )
            case BatchMember(batch=batch):
                rule = BatchCheckpoint(at=batch)
            case LastMember():
                rule = "last"
    return StudioPlanEvaluationRow(
        key=StudioSavedTrainKey.model_validate(run.key, from_attributes=True),
        request_id=run.request_id, trials=len(run.evaluation_trials),
        kept_bytes=run.kept_bytes,
        checkpoint_series=series, checkpoint_rule=rule,
        subject_rank_key=planned.member.key if planned is not None and isinstance(reference, BestRank) and planned.ranked_per
        else None,
    )


def plan_structure(
    settled: SettledProjectPlan, *, evaluation_tasks: PythonTaskRegistry | None = None,
) -> StudioPlanStructure:
    """Project a compiled plan without reading its results."""
    return StudioPlanStructure(
        revision=settled.revision,
        rows=[_planned_train(run) for run in settled.plan.runs if run.kind == "train"],
        window_map=plan_map(settled, evaluation_tasks=evaluation_tasks),
    )


def plan_step_structure(
    settled: SettledProjectPlan, at: tuple[str, str], diagnostics: Sequence[ProjectDiagnostic], *,
    evaluation_tasks: PythonTaskRegistry | None = None,
) -> StudioPlanStructure:
    """A compiled step's share of its revision's plan structure, with ``diagnostics`` as its Problems."""
    window_map = plan_map(settled, steps={at}, diagnostics=diagnostics, evaluation_tasks=evaluation_tasks)
    return StudioPlanStructure(
        revision=settled.revision,
        rows=[_planned_train(run) for run in settled.plan.runs_of({at}) if run.kind == "train"],
        window_map=window_map.model_copy(update={"variants": [], "regroup_refused": []}),
    )


_LIVE_ANALYSIS = frozenset({JobStatus.STARTING, JobStatus.RUNNING})


def _with_packages(window_map, settled: SettledProjectPlan, whole: StudioPlanMap):
    """What is sent of ``whole``, a step's share of the window map, alone: with the Problem of each package its own
    name, which belongs to no step and is known only once one that names it has compiled, so the header may lack it."""
    named = {problem.package for problem in whole.problems if problem.code == "missing_package"}
    if not named:
        return window_map
    return window_map.model_copy(update={"problems": [
        *(diagnostic_refusal(problem, declaration=project_declaration_name(settled.configuration.project))
          for problem in settled.plan.project_diagnostics
          if problem.code == ResolutionCode.PACKAGE_UNAVAILABLE and problem.package in named),
        *window_map.problems,
    ]})


def _step_packages(settled: SettledProjectPlan, part: PlanPart, sent):
    """``sent``, what a reader is sent of ``part`` alone, with the Problem of each package the part names."""
    return sent.model_copy(update={"window_map": _with_packages(sent.window_map, settled, part.share.window_map)})


def joined_structure(
    header: StudioPlanStructure, parts: Iterable[StudioPlanStructure], pending: Iterable[StepAt],
    order: Iterable[StepAt],
) -> StudioPlanStructure:
    """``header`` with what is sent of each step added in pipeline ``order``, and ``pending`` the steps that have no
    part yet."""
    parts = tuple(parts)
    return StudioPlanStructure(
        revision=header.revision,
        rows=[*header.rows, *(row for part in parts for row in part.rows)],
        window_map=StudioPlanMap(**joined_lists((part.window_map for part in parts), header.window_map)),
        pending=_addresses(pending),
        order=_addresses(order),
        parts=[stated for part in parts for stated in part.parts],
    )


def _rows_of(
    plan: ProjectPlan, steps: Collection[StepAt], *, requests: Collection[RequestId] | None, also: Iterable[RequestId],
) -> tuple[set[RequestId], set[str]]:
    """The requests and addresses of the rows of ``steps``, or of those rows that hold one of ``requests``, with the
    requests ``also``."""
    found, addresses = set(also), set()
    rows = chain(
        ((run.key, run.request_id) for run in plan.runs_of(steps)),
        ((key, node.request_id) for key, node in plan.light_requests_of(steps).items()),
    )
    for key, request in rows:
        if requests is None or request in requests:
            found.add(request)
            addresses.add(plan_attempt_key(key))
    return found, addresses


def _addresses(steps: Iterable[StepAt]) -> list[StudioPlanStepAddress]:
    return [StudioPlanStepAddress(variant=variant, step_id=step) for variant, step in steps]


_checks = count(1)


@dataclass(eq=False)
class _Check:
    """The checks of one compile session's statuses, which one thread reads a batch of steps at a time.

    A check that starts takes a new number and adds its steps to those not yet read; what the checks before it read
    stays, and the batch being read when it starts is kept under the number it was read for.
    """

    number: int
    """The latest check's number."""
    project_id: str
    queue: list[StepAt]
    """Steps compiled and not yet read."""
    maintains: bool
    """Whether a reader has asked for automatic runs: until one has, nothing admits any."""
    admits: bool
    """Whether automatic runs are admitted once every step has been read since the latest whole check started."""
    whole: int = 0
    """The number of whole checks started: a batch taken under an earlier one adds nothing to ``first`` or
    ``automatic``, and admits nothing."""
    draining: bool = False
    anew: bool = True
    """Whether the next batch reads anew, as the first of a whole check, rather than adding to ``read``."""
    read: ProjectPlanRead | None = None
    """What the checks have read so far."""
    first: ResultView | None = None
    automatic: AutomaticRuns = AutomaticRuns()
    admitting: set[StepAt] = field(default_factory=set)
    """Steps queued by a recheck that admits the automatic runs of the steps it reads."""


@dataclass(frozen=True)
class _Batch:
    """What one batch of a session's checks is read under, taken with its steps."""

    number: int
    whole: int
    admits: bool
    checked: ProjectPlanRead | None
    scope: frozenset[StepAt] = frozenset()
    """The steps of the batch whose automatic runs it admits by itself, outside a whole check."""


_RUN_JOB_EVENTS = frozenset({"phase", "progress"})
"""The job events after which the steps that hold their request are checked again."""
_READ_JOB_EVENTS = frozenset({"publication", RELEASED})
"""The job events after which the steps that hold their request, and the steps that read those, are checked again:
a result published, and a held output released."""
_LIFECYCLE_JOB_EVENTS = frozenset({
    "activity", "queued", "assigned", "accepted", "stopping", "blocked", "terminal", "reused",
})
"""The job events after which the steps that hold their request and the steps that read those are checked again, and
the automatic runs of those steps admitted."""


@dataclass(frozen=True)
class MachineFactsChanged:
    """A journal value of ``ProjectRemoteRuns``: the requests of one project and Store whose facts changed, those
    whose lifecycle part changed apart from those whose progress alone did."""

    project: str
    store: Path
    lifecycle: frozenset[RequestId]
    progress: frozenset[RequestId]


@dataclass(frozen=True)
class VenuesMoved:
    """A journal value of ``ProjectRemoteRuns``: each venue's event cursor before and after a move of the followed
    state; no ``before`` when the following started, whose cursors are where a follower begins."""

    before: Mapping[tuple[UUID, str], int] | None
    after: Mapping[tuple[UUID, str], int]

    def ranges(self) -> Iterator[tuple[StudioVenueStream, int, int]]:
        """Each venue's stream with the events it appended in the move: after one position and up to another."""
        if self.before is None:
            return
        for (session, stream), cursor in self.after.items():
            if (position := self.before.get((session, stream), 0)) != cursor:
                yield StudioVenueStream(session_id=session, stream_id=stream), position, cursor


VENUES = "venues"
"""The journal name of a move of a venue's event cursor, and of the start of the following."""
MACHINES = "machines"
"""The journal name of any move of the followed state of the machines."""


class JobEventRechecks:
    """What a page of job events and machine facts changed, by project and recheck scope: each request, with the
    addresses its events' jobs were made at."""

    def __init__(self) -> None:
        self.runs: dict[tuple[str, bool, bool], dict[RequestId, set[str]]] = {}

    def add(self, event: StudioJobEvent) -> None:
        if event.kind in _RUN_JOB_EVENTS:
            scope = False, False
        elif event.kind in _READ_JOB_EVENTS:
            scope = True, False
        elif event.kind in _LIFECYCLE_JOB_EVENTS:
            scope = True, True
        else:
            return
        addresses = self.runs.setdefault((event.project_id, *scope), {}).setdefault(event.request_id, set())
        if event.activity is not None:
            addresses.add(event.activity.run_key)

    def add_facts(self, project: str, lifecycle: Iterable[RequestId], progress: Iterable[RequestId]) -> None:
        """Requests whose machine facts changed: a change of state has a lifecycle event's scope, of progress alone a
        progress event's."""
        for requests, wide in ((lifecycle, True), (progress, False)):
            for request in requests:
                self.runs.setdefault((project, wide, wide), {}).setdefault(request, set())

    def run(self, plans: ProjectPlanService) -> None:
        for (project, readers, admits), requests in self.runs.items():
            plans.recheck(project, requests.keys(), readers=readers, admits=admits, addresses=requests)


def _address_step(address: str) -> StepAt | None:
    """The step of a job's address, a run key (`plan_run_key`); None for another form."""
    try:
        key = json.loads(address)
    except ValueError:
        return None
    if isinstance(key, list) and len(key) == 3 and all(isinstance(part, str) for part in key):
        return key[0], key[1]
    return None


def _address_maker(address: str | None) -> Maker | None:
    """The step, and for an element's address the element, of a job's address (`plan_attempt_key`)."""
    run, _, element = (address or "").partition("]/elements/")
    if (at := _address_step(f"{run}]" if element else run)) is None:
        return None
    return Maker(*at, element.partition("/members/")[0] or None)


@dataclass
class _SessionStructure:
    """What one compile session has said of its revision's plan structure, and its latest statuses."""

    header: StudioPlanStructure | None = None
    steps: dict[StepAt, PlanPart[StudioPlanStructure]] = field(default_factory=dict)
    steps_before: dict[StepAt, PlanPart[StudioPlanStructure]] = field(default_factory=dict)
    """For each step the state did not carry, the part the state before it held: what its own part is sent against."""
    published: list[StepAt] = field(default_factory=list)
    settled: SettledProjectPlan | None = None
    """The plan once the steps published so far had compiled."""
    order: tuple[StepAt, ...] = ()
    checked: dict[StepAt, tuple[int, PlanPart[StudioSavedTrainRuns]]] = field(default_factory=dict)
    """Each step's part of the checked plan, with the number of the latest check that gave it."""
    checked_before: dict[StepAt, PlanPart[StudioSavedTrainRuns]] = field(default_factory=dict)
    """The checked part each step had before that one: in this state, or in the state before it."""
    check: _Check | None = None
    """The session's checks, once its statuses have been asked for."""
    failed: dict[StepAt, tuple[int, StudioCheckFailure]] = field(default_factory=dict)
    """Each step whose check failed, with the number of that check and why."""
    lock: Lock = field(default_factory=Lock)


def _held_check(kept: _SessionStructure, at: StepAt) -> int:
    """The number of the latest check whose share or failure of ``at`` is kept; 0 for none."""
    share, failure = kept.checked.get(at), kept.failed.get(at)
    return max(share[0] if share is not None else 0, failure[0] if failure is not None else 0)


def joined_runs(
    revision: str, header: StudioPlanMap, shares: Iterable[tuple[StepAt, int, StudioSavedTrainRuns]],
    failed: Iterable[tuple[StepAt, int, StudioCheckFailure]], pending: Iterable[StepAt], started_check: int, order: Iterable[StepAt],
) -> StudioSavedTrainRuns:
    """The variants of ``header`` with what is sent of each checked step added in pipeline ``order``, ``failed`` the
    steps whose latest check failed, ``pending`` the steps that have neither, and ``started_check`` the check the
    request started."""
    shares = tuple(shares)
    maps = [share.window_map for _, _, share in shares if share.window_map is not None]
    return StudioSavedTrainRuns(
        revision=revision,
        host_answered=all(share.host_answered for _, _, share in shares),
        rows=[row for _, _, share in shares for row in share.rows],
        window_map=StudioProjectWindowMap(**joined_lists(maps, header)),
        parts=[stated for _, _, share in shares for stated in share.parts],
        pending=_addresses(pending),
        step_checks=[
            StudioPlanStepCheck(variant=variant, step_id=step, check=check) for (variant, step), check, _ in shares
        ],
        failed=[
            StudioPlanStepFailure(variant=variant, step_id=step, check=check, refusals=failure.refusals, defect=failure.defect)
            for (variant, step), check, failure in failed
        ],
        started_check=started_check,
        order=_addresses(order),
    )


def plan_map(
    settled: SettledProjectPlan, *, variants: tuple[str, ...] | None = None,
    evaluation_tasks: PythonTaskRegistry | None = None,
    steps: Collection[tuple[str, str]] | None = None, diagnostics: Sequence[ProjectDiagnostic] | None = None,
) -> StudioPlanMap:
    """Project authored steps and compiler facts from the acknowledged Plan, without reading a result.

    With ``steps``, only those steps and what belongs to them, and ``diagnostics`` in place of the plan's.
    """
    plan = settled.plan

    rows = [row for row in plan.rows_of(steps) if variants is None or row.key.variant in variants]
    runs = [run for run in plan.runs_of(steps) if variants is None or run.key.variant in variants]
    document_ids: dict[tuple[str, str], dict[str, str]] = {}
    document_uses: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        if not row.resolved:
            continue
        key = row.key.variant, row.key.step
        document_uses[key].update(row.document_uses - row.followed_documents)
        shared = document_ids.get(key)
        document_ids[key] = (
            dict(row.document_ids)
            if shared is None
            else {path: name for path, name in shared.items() if row.document_ids.get(path) == name}
        )
    elements = tuple(
        element for element in plan.elements_of(steps) if variants is None or element.key.run.variant in variants
    )
    conditions = _task_conditions(plan, evaluation_tasks)

    def step_rows(at: tuple[str, str]) -> Sequence[PlannedRow]:
        return plan.rows_of((at,))

    def bindings(variant: str, step_id: str) -> Iterator[tuple[str, InputBinding | None, bool]]:
        """Each role's authored binding, and each binding a sweep patch gives it, numbered per role."""
        step = plan.steps[variant, step_id]
        for role, binding in (step.inputs if step.inputs is not None else step.authored_inputs).items():
            yield role, binding, False
        numbers: Counter[str] = Counter()
        for role, binding in patched_bindings(step.sweep):
            numbers[role] += 1
            yield f"{role}:{numbers[role]}", binding, True

    def followed(variant: str, step_id: str) -> Iterator[StudioPlanFollowedInput]:
        step = plan.steps[variant, step_id]
        for input_id, binding, patched in bindings(variant, step_id):
            if isinstance(binding, FollowedReference):
                yield StudioPlanFollowedInput(
                    id=input_id, of=binding.of, input=binding.input,
                    definition=input_id.partition(":")[0] in step.definition_roles, patched=patched,
                )

    def inputs(variant: str, step_id: str) -> Iterator[StudioPlanInput]:
        step = plan.steps[variant, step_id]
        for bound_id, binding, patched in bindings(variant, step_id):
            role = bound_id.partition(":")[0]
            for input_id, reference in _step_references(bound_id, binding):
                subset = plan.subsets.get((variant, step_id, input_id))
                axis = next((
                    (name, item) for name, item in step.sweep.axes.items()
                    if isinstance(item, CheckpointRuleAxis)
                ), None) if step.kind == "evaluate" and role == "subject" and step.sweep else None
                yield StudioPlanInput(
                    id=input_id,
                    source_step_id=reference.step,
                    definition=role in step.definition_roles,
                    patched=patched,
                    checkpoint=(
                        axis[1].checkpoint_rule if axis is not None
                        else reference.checkpoint
                    ),
                    checkpoint_axis=axis[0] if axis is not None else None,
                    can_sweep_checkpoint=input_id == "subject" and step.can_sweep_checkpoint,
                    metric_names=sorted(common_train_metrics(
                        row for source_variant in (
                            plan.variant_projects if reference.variants == "all"
                            else reference.variants or (variant,)
                        ) for row in step_rows((source_variant, reference.step))
                    )),
                    subset=StudioPlanSubset(
                        terms=subset.terms, total=subset.candidates,
                        ranks=list(subset.ranks),
                        rank_groups=[
                            StudioBestRankGroup(coordinates=dict(group.coordinates), ranks=list(group.ranks))
                            for group in subset.rank_groups if group.coordinates
                        ],
                        document=subset.document,
                        **(_subset_members(
                            subset, subset.members,
                            listed=evaluation_tasks is not None and step.kind == "evaluate" and role == "subject",
                        ) if subset.metric_conditions is None else {}),
                    ) if subset is not None else StudioPlanSubset(
                        terms=reference.where, count=0,
                        total=len(step_rows((variant, reference.step))), document=None,
                    ) if isinstance(reference.where, SubsetTerms) else None,
                )

    def trial_set_label(
        variant: str, step_id: str, sweep: Sweep, name: str, patch: PatchValue,
    ) -> str | None:
        """The label of the Set a sweep patch at ``set_fields.<name>…`` uses in trials."""
        if (project := plan.variant_projects.get(variant)) is None:
            return None
        try:
            use = set_field_use(patch)
        except ValueError:
            use = plan.set_fields(variant, step_id).get(name) or dict(patched_set_fields(sweep)).get(name)
        document = project.documents.get(use.axis.set) if use is not None else None
        return document.label if document is not None else None

    def set_uses(variant: str, step_id: str) -> Iterator[StudioSetUse]:
        sweep = plan.steps[variant, step_id].sweep
        if sweep is None and (project := plan.variant_projects.get(variant)) is not None:
            sweep = project.steps[step_id].sweep
        for axis, read in (sweep.axes.items() if sweep is not None else ()):
            if isinstance(read, SetAxis):
                yield StudioSetUse(set=read.set, axis=axis, use="across_runs")
        uses = plan.set_fields(variant, step_id)
        for axis, use in uses.items():
            yield StudioSetUse(set=use.axis.set, axis=axis, use="in_trials", sampling=use.sampling.kind)
        patched = {}
        for axis, use in patched_set_fields(sweep):
            if uses.get(axis) != use:
                patched.setdefault((axis, use.axis.set), use.sampling.kind)
        for (axis, name), sampling in patched.items():
            yield StudioSetUse(set=name, axis=axis, use="in_trials", sampling=sampling, some_runs=True)

    def exceptions(variant: str, step_id: str) -> Iterator[StudioProjectWindowMapException]:
        at = variant, step_id
        step = plan.steps[at]
        sweep = step.sweep
        if sweep is None and (project := plan.variant_projects.get(variant)) is not None:
            sweep = project.steps[step_id].sweep
        if sweep is not None:
            matches = plan.exception_matches.get(at, {})
            for name, rule in sweep.exceptions.items():
                if rule is None:
                    continue
                field_labels = {}
                for path, patch in rule.patches.items():
                    if patch is None:
                        continue
                    if (use := set_field_target(path)) is not None:
                        if (label := trial_set_label(variant, step_id, sweep, use.name, patch)) is not None:
                            field_labels[path] = label
                    elif label := step.exception_field_labels.get(path):
                        field_labels[path] = label
                    elif (target := model_field_target(path)) is not None and isinstance(
                        target.address.element, FieldElement,
                    ):
                        field = str(target.address.element.path[-1]).replace("_", " ")
                        field_labels[path] = field[:1].upper() + field[1:]
                yield StudioProjectWindowMapException(
                    id=name, count=len(matches.get(name, ())), rule=rule, field_labels=field_labels,
                )

    def includes(variant: str | None) -> bool:
        return variants is None or variant is None or variant in variants

    shown = [
        (at, step) for at, step in plan.steps_of(steps) if variants is None or at[0] in variants
    ]
    gathered = {at: gather_axes(at_rows) for at, _ in shown if (at_rows := step_rows(at))}
    axis_values = {
        at: value for _, values in gathered.values() for at, value in values.items()
    }

    def axes(variant: str, step_id: str) -> list[StudioProjectWindowMapAxis]:
        at = variant, step_id
        projected = {axis.id: axis for axis in gathered.get(at, ([], {}))[0]}
        step = plan.steps[at]
        sweep = step.sweep
        project = plan.variant_projects.get(variant)
        if sweep is None and project is not None:
            sweep = project.steps[step_id].sweep
        if sweep is not None:
            for number, (key, axis) in enumerate(sweep.axes.items(), 1):
                if axis is None or key in sweep.untaken_axes:
                    continue
                if key not in projected:
                    title = step.unexpanded_axis_titles.get(key)
                    if isinstance(axis, SetAxis) and project is not None:
                        document = project.documents.get(axis.set)
                        if document is not None and document.schema_id == SET_DOCUMENT_SCHEMA_ID:
                            title = document.label
                    projected[key] = StudioProjectWindowMapAxis(
                        id=key, name=axis.label or title or authored_sweep_axis_name(axis, number), values=[],
                    )
                elif axis.label is not None:
                    projected[key] = projected[key].model_copy(update={"name": axis.label})
                projected[key] = projected[key].model_copy(update={
                    "kind": axis_kind(axis), "optional": isinstance(axis, NamedAxis | SetAxis) and axis.optional,
                })
        return list(projected.values())

    def view_reference(
        key: RunKey, element: str, outputs: Mapping[str, DatasetPort | PlotlyFigurePort | TablePort],
    ) -> StepReference | None:
        role = next((name for name, port in outputs.items() if isinstance(port, (PlotlyFigurePort, TablePort))), None)
        if role is None:
            return None
        candidates = [
            row.selection_coordinates
            for row in step_rows((key.variant, key.step))
        ]
        row = plan.row(key)
        assert row is not None
        axes = {}
        for axis, value in row.selection_coordinates.items():
            others = [
                values for values in candidates if axis in values and values[axis].value_id == value.value_id
            ]
            if len(others) != len(candidates):
                axes[axis] = [SelectedAxisValue(id=value.value_id, label=sweep_value_name(value))]
                candidates = others
        if len(candidates) != 1:
            return None
        return StepReference(
            step=key.step, **({"where": SubsetTerms(clauses=[axes])} if axes else {}),
            element=element, product=role,
        )

    problems = [
        *(diagnostic_refusal(
            problem, declaration=project_declaration_name(settled.configuration.project),
        ) for problem in (plan.diagnostics if diagnostics is None else diagnostics) if includes(problem.variant)),
        *row_problems(plan, variants, steps),
    ]
    return StudioPlanMap(
        variants=[
            StudioProjectWindowMapVariant(id=variant, label=plan.variant_labels[variant])
            for variant in plan.variants if includes(variant)
        ],
        steps=[
            StudioPlanStep(
                variant=variant, step_id=step_id, label=step.label,
                kind=step.kind, group=list(step.group),
                inputs=list(inputs(variant, step_id)),
                followed=list(followed(variant, step_id)),
                document_ids=document_ids.get((variant, step_id), {}),
                document_uses=sorted(document_uses[variant, step_id]),
                exceptions=list(exceptions(variant, step_id)),
                axes=axes(variant, step_id),
                set_uses=list(set_uses(variant, step_id)),
                keep=step.keep,
                editors=step_editors(
                    project.steps.get(step_id) if (project := plan.variant_projects.get(variant)) else None,
                    objective_required=any(
                        isinstance(row, PlannedAnalyzeRun) and row.objective_required
                        for row in step_rows((variant, step_id))
                    ),
                ),
            )
            for (variant, step_id), step in shown
        ],
        rows=[
            StudioPlanMapRow(
                key=StudioSavedTrainKey.model_validate(row.key, from_attributes=True),
                name=row.name,
                label=row.label,
                evaluation_conditions=len(stated) if (stated := conditions(row)) is not None else None,
                origin=row.train.origin if row.train is not None else None,
                target_total=row.train.target_total if row.train is not None else None,
                resolved=row.resolved,
                member_key=producer_member_key(row.key.variant, row.key.row, gathers_variants=False)
                if row.kind in {"train", "evaluate", "synthesize"} else None,
                coordinates={
                    axis: StudioProjectWindowMapCoordinate(
                        value_id=coordinate.value_id, label=sweep_value_name(coordinate), value=coordinate.value,
                        axis_value=axis_values[row.key, axis],
                    )
                    for axis, coordinate in axis_coordinates(row.coordinates, {}, row.kept_axes).items()
                },
                input_axes={
                    axis: StudioProjectWindowMapInputAxis(
                        value_id=member.value_id, label=member.label, carries=list(member.carries),
                        axis_value=axis_values[row.key, axis],
                    )
                    for axis, member in row.input_axes.items()
                },
            )
            for row in rows
        ],
        edges=[
            StudioPlanEdge(
                from_key=StudioSavedTrainKey.model_validate(producer, from_attributes=True),
                to_key=StudioSavedTrainKey.model_validate(consumer.key, from_attributes=True),
                outputs=_read_outputs(consumer, producer),
            )
            for consumer in rows
            for producer in dict.fromkeys(source for binding in row_inputs(consumer) for source in binding.sources)
        ],
        problems=problems,
        requests=[
            StudioPlanRequest(**plan_request_address(request.key), request_id=request.request_id)
            for request in chain(runs, elements)
        ],
        evaluations=[_planned_evaluation(run) for run in runs if run.kind == "evaluate"],
        analysis_elements=[
            StudioPlanElement(
                key=StudioSavedTrainKey.model_validate(run, from_attributes=True),
                name=name, label=requests[0].label, kind=requests[0].kind,
                view=view_reference(run, name, requests[0].outputs),
                requests=[
                    StudioPlanElementRequest(
                        labels=dict(parse_labels(element.key.member or "")),
                        request_id=element.request_id,
                    )
                    for element in requests
                ],
                keep=requests[0].keep,
            )
            for (run, name), requests in _by_element(elements).items()
        ],
        analysis_figures=[
            StudioProjectWindowMapFigure(
                key=StudioSavedTrainKey.model_validate(row.key, from_attributes=True),
                name=name, caption=figure.caption,
                data=[StudioFigureRole(id=role, name=label) for role, label in figure_role_names(figure.data).items()],
            )
            for row in rows if isinstance(row, PlannedAnalyzeRun)
            for name, figure in row.figures.items()
        ],
        regroup_refused=sorted(settled.regroup_refused),
    )


def _synthesis_task(plan: ProjectPlan, run: PlannedRun) -> TaskSource | None:
    spec = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
    return spec.trial_documents.task_source if isinstance(spec, SynthesisRequestSpec) else None


def _task_conditions(
    plan: ProjectPlan, tasks: PythonTaskRegistry | None,
) -> Callable[[PlannedRow], Collection[str] | None]:
    """The ids of the trials a row's Task states: none when the Task samples its trials, and no answer when the row's
    Task is unresolved."""
    read: dict[str, Collection[str] | None] = {}

    def conditions(row: PlannedRow) -> Collection[str] | None:
        if tasks is None:
            return None
        if row.trial_names is not None:
            return row.trial_names
        task = row.train.task if row.train is not None else None
        if isinstance(row, PlannedRun) and row.kind == "synthesize":
            task = plan.once(("synthesis_task", row.key), lambda: _synthesis_task(plan, row))
        if task is None:
            return None
        identity = to_json(task.model_dump(mode="json")).decode()
        if identity not in read:
            try:
                read[identity] = evaluation_conditions(task, tasks)
            except ValueError:
                # An unresolved Task has no authorable trial domain.
                read[identity] = None
        return read[identity]

    return conditions


def row_problems(
    plan: ProjectPlan, variants: tuple[str, ...] | None = None, steps: Collection[tuple[str, str]] | None = None,
) -> Iterator[Refusal]:
    """Each Problem that keeps a row of ``plan`` from running, once, at its own path."""
    for row in plan.rows_of(steps):
        if variants is not None and row.key.variant not in variants:
            continue
        fields = plan.run_set_fields(row.key)
        documents = row.document_ids.get

        def document(slot: str, fields=fields, documents=documents) -> str | None:
            if slot.startswith("set_fields."):
                field = fields.get(slot.removeprefix("set_fields."))
                return field.axis.set if field is not None else None
            return documents(slot)

        for problem in row.problems:
            parts = path_parts(problem.path)
            place = definition_place(
                parts, document, member=problem.model_address, variable=problem.variable, start=problem.start,
                variation=lambda _name, target=problem.variation_target: target,
            )
            source = problem.sweep_source
            yield problem.refusal.model_copy(update={"at": Place(
                variant=row.key.variant, step=row.key.step, row=row.key.row,
                path=".".join(path_parts(source.path)[:5]) if source is not None else problem.path,
                part=place, document_pointer=document_path(parts, place),
                file=f"steps/{source.step if source is not None else row.key.step}.json",
                pointer=source.path if source is not None else None,
            )})


def _by_element(elements: Iterable[PlannedElement]) -> dict[tuple[RunKey, str], list[PlannedElement]]:
    grouped: dict[tuple[RunKey, str], list[PlannedElement]] = {}
    for element in elements:
        grouped.setdefault((element.key.run, element.key.name), []).append(element)
    return grouped


class PlanRequestAddressFields(TypedDict):
    key: StudioSavedTrainKey
    element: NotRequired[str]
    member: NotRequired[str]


def plan_request_address(key: RunKey | ElementKey) -> PlanRequestAddressFields:
    address: PlanRequestAddressFields = {
        "key": StudioSavedTrainKey.model_validate(run_key(key), from_attributes=True),
    }
    if isinstance(key, ElementKey):
        address["element"] = key.name
        if key.member is not None:
            address["member"] = key.member
    return address


_TRIAL_SET_KINDS = {"every_condition": None, "conditions": "ids", "sample": "count"}


def _own_field(path: str) -> bool:
    """Whether a sweep path is one of an Evaluate's own fields: its Model's by address, its Task's, its Seed and
    its sampled Trials."""
    return path.startswith(("{", "trial_documents.")) or path in {"params.seed", "params.trial_set.count"}


def _own_field_axis(axis: Axis) -> bool:
    paths = (
        [axis.path] if isinstance(axis, GeneratedAxis)
        else [path for value in axis.values.values() if value is not None for path in value.patches]
        if isinstance(axis, NamedAxis) else []
    )
    return bool(paths) and all(_own_field(path) for path in paths)


def step_editors(step: Step | None, *, objective_required: bool = False) -> list[StudioStepEditor]:
    """The editors offered for the authored step and its planned rows."""
    if step is not None and step.kind == "analyze":
        return ["objective"] if objective_required or step.inputs.get("objective") is not None else []
    if step is None or step.kind != "evaluate":
        return []
    editors: list[StudioStepEditor] = ["objective"]
    if step.deltas:
        return editors
    payload = step.base.inline if isinstance(step.base, InlineBase) else None
    params = payload.get("params") if isinstance(payload, dict) and payload.get("evaluation_type") == ROLLOUT_TYPE else None
    rule = params.get("trial_set") if isinstance(params, dict) and "trials" not in params else None
    if isinstance(rule, dict) and (kind := rule.get("kind")) in _TRIAL_SET_KINDS:
        member = _TRIAL_SET_KINDS[kind]
        value = rule.get(member) if member is not None else None
        if member is None or member == "count" and isinstance(value, int) or (
            member == "ids" and isinstance(value, list) and all(isinstance(item, str) for item in value)
        ):
            editors.append("trials")
    subject = step.inputs.get("subject")
    selections = step_selections(subject)
    sweep = step.sweep
    axes = [axis for axis in sweep.axes.values() if axis is not None] if sweep is not None else []
    subject_axis = sweep.axes.get("subject") if sweep is not None else None
    if (
        selections and all(reference.variants is None for reference in selections)
        and isinstance(subject_axis, InputAxis) and subject_axis.input == "subject"
        and sweep is not None and not sweep.rows and sweep.combination is None
        and all(isinstance(axis, (InputAxis, CheckpointRuleAxis)) or _own_field_axis(axis) for axis in axes)
    ):
        editors.append("subject_runs")
    return editors


def _step_references(
    role: str, binding: InputBinding | None,
) -> Iterator[tuple[str, StepReference]]:
    if isinstance(binding, StepReference):
        yield role, binding
    elif isinstance(binding, list):
        for index, reference in enumerate(step_selections(binding)):
            yield f"{role}.{index}", reference


def run_action(status: JobStatus) -> RunAction:
    match status:
        case JobStatus.CANNOT_RUN:
            return "cannot"
        case (JobStatus.QUEUED | JobStatus.AWAITING_AUTHORIZATION | JobStatus.STARTING | JobStatus.RUNNING
              | JobStatus.STOPPING | JobStatus.COLLECTING):
            return "live"
        case JobStatus.SUCCEEDED | JobStatus.NOT_CHOSEN:
            return "settled"
        case _:
            return "submit"


@dataclass(frozen=True)
class RunSelectionRow:
    key: RunKey
    action: RunAction
    target: bool
    live_target: TargetId | None
    label: str
    reason: str | None
    prerequisites: tuple[RunKey, ...] = ()


def _held_checkpoint_updates(jobs: PlanJobAttempts, request: RequestId) -> tuple[int, ...]:
    return jobs.finished_checkpoints.get(request, jobs.retained_checkpoints.get(request, ()))


def _settled_checkpoint(binding: PlannedInput, producer: PlannedRow | None, jobs: PlanJobAttempts) -> bool:
    reference = binding.member.reference
    if (
        not isinstance(producer, PlannedRun) or producer.kind != "train"
        or not isinstance(reference, ProductRef) or reference.role != "checkpoint"
        or reference.request_id != producer.request_id
    ):
        return False
    match reference.select:
        case BatchMember(batch=update):
            updates = (update,)
        case BatchSetMember(batches=updates):
            if not set(updates).issubset(jobs.checkpoint_catalogs.get(reference.request_id, ())):
                return False
        case UpdateSeriesMember(updates=updates):
            pass
        case _:
            return False
    return bool(updates) and set(updates).issubset(_held_checkpoint_updates(jobs, reference.request_id))


def run_selection(read: ProjectPlanRead, targets: Collection[RunKey]) -> tuple[RunSelectionRow, ...]:
    """Select a saved plan's dependencies in the same order as the submitted targets."""
    plan = read.settled.plan
    evaluation_problems: dict[RunKey, str] = {}
    for problem in read.evaluation_problems:
        at = problem.at
        if at.variant is not None and at.step is not None and at.row is not None:
            evaluation_problems.setdefault(RunKey(at.variant, at.step, at.row), problem.text())
    seen = set()
    rows = []
    selected = set(targets)

    def visit(key: RunKey) -> None:
        if key in seen:
            return
        seen.add(key)
        row = plan.row(key)
        if row is None:
            rows.append(RunSelectionRow(key, "cannot", key in selected, None, key.step,
                                        "No saved run matches the selection."))
            return
        prerequisites = tuple(producer for producer, settled in read.upstream_of(key).items() if not settled)
        for producer in prerequisites:
            visit(producer)
        status = read.status_of(key)
        reason = status.reason
        if status.on_run == "cannot":
            problems = plan.row_problems(key)
            reason = (
                problems[0].detail if problems else evaluation_problems.get(key)
            ) or (row.problems[0].detail if row.problems else reason)
        rows.append(RunSelectionRow(
            key, status.on_run, key in selected, read.live_target(key, status), status.label, reason, prerequisites,
        ))

    for key in targets:
        visit(key)
    return tuple(rows)


def run_refusals(
    rows: Sequence[RunSelectionRow], target: TargetId,
    labels: Mapping[TargetId, str] | None = None,
) -> dict[RunKey, str]:
    refused: dict[RunKey, str] = {}
    for row in rows:
        upstream = next((refused[source] for source in row.prerequisites if source in refused), None)
        if upstream is not None:
            refused[row.key] = upstream
        elif row.action == "cannot":
            refused[row.key] = row.reason or "This row cannot run."
        elif row.action == "live" and (target != LOCAL_TARGET_ID or row.live_target is not None):
            live = row.live_target or LOCAL_TARGET_ID
            machine = "This Mac" if live == LOCAL_TARGET_ID else (labels or {}).get(live, live)
            refused[row.key] = f"Waiting for {row.label} on {machine}."
    return refused


def saved_step_guards(folders: ProjectFolderService) -> StepGuards:
    """The guards of a project's step as its files hold them now."""
    def guards(project: str, step: str) -> tuple[Guard, ...]:
        saved = folders.read_authored_snapshot(project, revision=None).project.steps.get(step)
        return saved.guards if saved is not None else ()

    return guards


def saved_resumed_run(folders: SavedProjectPlans, project: str, key: RunKey) -> ResumedRun:
    """Saved Train row ``key`` as a Resume of its attempt continues it, compiling only its step and the steps it
    reads."""
    return resumed_run(folders.read_plan(project, revision=None, steps=((key.variant, key.step),)), key)


def admit_run_selection(
    read: ProjectPlanRead, targets: Sequence[RunKey], folders: SavedProjectPlans, jobs: JobService, *,
    token: str, long_run: timedelta, named: Collection[RunKey], confirmed: Collection[RunKey] = (),
    again: Collection[RunKey | ElementKey] = (), viewed: Mapping[RunKey, Collection[str]] = MappingProxyType({}),
    actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"), until: int | None = None,
    side_run: tuple[SettledProjectPlan, SideRunAdmission] | None = None,
    status: Callable[[str], None] = lambda text: None,
) -> StudioJobSubmission:
    """Admit ``targets`` and the rows they wait for, making each current: a current result is reused, except for the
    rows ``again``, and a run that is long by ``long_run``, the home's Long Run Threshold now, starts only if the user
    ``named`` or ``confirmed`` it; an Evaluate that starts makes the outputs ``viewed`` names of it for a window
    (`JobService.admit_plan`). With ``side_run``, the one target is the row a side run was launched from, and the side
    run's row in its edited plan is admitted in its place. ``status`` hears what the admission waits for."""
    named = set(named)
    again = set(again)
    selected = run_selection(read, targets)
    reviewed = read.settled
    if side_run is not None:
        reviewed, admission = side_run
        origin, = targets
        selected = tuple(
            replace(row, key=admission.row, action="submit", live_target=None, reason=None) if row.key == origin else row
            for row in selected
        )
        targets = (admission.row,)
        named = {admission.row} if origin in named else set()
        again = {admission.row} if origin in again else set()
    labels = {option.profile.id: option.profile.label for option in jobs.execution_targets().targets}
    refused = run_refusals(selected, LOCAL_TARGET_ID, labels)
    keys = tuple(row.key for row in selected)
    confirmed = set(confirmed).intersection(keys)
    trains = {
        key for key in keys if isinstance(row := reviewed.plan.row(key), PlannedRun) and row.kind == "train"
    }
    to_confirm = tuple(
        row.key for row in selected
        if row.action == "submit" and not row.live_target
        and row.key in trains and row.key not in refused and row.key not in named and row.key not in confirmed
    )
    phases.mark("selection", rows=len(keys))
    return jobs.admit_plan(
        folders, reviewed, run_keys=keys, token=token, actor=actor,
        again=again, viewed=viewed, until=until,
        expanded=PlanRunAdmission(targets, named, confirmed, refused, to_confirm, long_run),
        side_run=side_run[1] if side_run is not None else None, steps=read.steps, status=status,
    )


def _planned_status(
    key: RunKey | ElementKey, label: str, problems: Sequence[ProjectDiagnostic | RunProblem],
) -> PlanStatusRow:
    status = JobStatus.CANNOT_RUN if problems else JobStatus.NOT_RUN
    return PlanStatusRow(key, label, status, None)


def _analysis_status(
    key: RunKey | ElementKey, label: str, problems: list[ProjectDiagnostic], elements: list[PlanStatusRow],
) -> PlanStatusRow:
    """The summary status of a card's elements, or of a mapped element's requests, as a swept step's runs have."""
    if problems or not elements:
        return _planned_status(key, label, problems)
    actions = {child.on_run for child in elements}
    action = next(value for value in ("cannot", "submit", "live", "settled") if value in actions)
    for status in (
        JobStatus.CORRUPT, JobStatus.CANNOT_RUN, JobStatus.FAILED, JobStatus.BLOCKED,
        JobStatus.STOPPING, JobStatus.RUNNING, JobStatus.STARTING, JobStatus.QUEUED,
        JobStatus.INTERRUPTED, JobStatus.STOPPED, JobStatus.STALE, JobStatus.WAITING, JobStatus.NOT_RUN,
    ):
        if (child := next((row for row in elements if row.status == status), None)) is not None:
            return PlanStatusRow(key, label, status, child.reason, element_action=action)
    return PlanStatusRow(key, label, JobStatus.SUCCEEDED, None, element_action=action)


@dataclass(frozen=True)
class _SavedLightReceipt:
    settled: SettledProjectPlan
    view: ResultView
    ref: ContentObjectRef
    receipt: Success
    nodes: tuple[PlannedRun | PlannedElement, ...]
    """The planned runs and elements whose current or previous result this is."""
    made_at: Callable[[Collection[RequestId]], Mapping[RequestId, Collection[Maker]]]

    @property
    def plan(self) -> ProjectPlan:
        return self.settled.plan

    @property
    def store(self) -> ImmutableArtifactBlobProvider:
        return self.view.store

    @property
    def elements(self) -> tuple[PlannedElement, ...]:
        return tuple(node for node in self.nodes if isinstance(node, PlannedElement))

    def view_names(self) -> dict[str, FigureTaskNames]:
        return dataset_view_names(self.plan.row, self.elements)

    def step_names(self) -> StepNames[LabelName] | StepNames[StoredName]:
        """What the step labels in this result's outputs name: as the plan made its request, or one that states the same
        inputs and so numbers them alike; otherwise as the requests it read say."""
        if (node := next((node for node in self.nodes if node.request_id == self.receipt.request.id), None)) is not None:
            return node.step_names
        stated = self.view.read_request(self.receipt.request).inputs
        if (node := next((node for node in self.nodes if self._planned_inputs(node.request_id) == stated), None)) is not None:
            return node.step_names
        return stored_step_names(self.plan, stated, read_inputs=self._inputs, made_at=self.made_at)

    def _planned_inputs(self, request: RequestId) -> RequestInputs:
        return decode_request(self.plan.requests[request], self.plan.documents.__getitem__).inputs

    def _inputs(self, request: RequestId) -> RequestInputs:
        """What a request this result follows from states: as the plan has it, or as its stored result does."""
        if request in self.plan.requests:
            return self._planned_inputs(request)
        ref = self.view.result_ref(request)
        if ref is None or (receipt := self.view.held_receipt(ref)) is None:
            raise ValueError(f"The Store holds no result of {request}, which a saved result read.")
        return self.view.read_request(receipt.request).inputs


def _source_trial_names(plan: ProjectPlan, key: RunKey | ElementKey | None) -> dict[str, tuple[str, ...]]:
    """The authored trial labels of the rows an element's or row's inputs come from."""
    if isinstance(key, ElementKey):
        return {
            id: parts
            for bindings in plan.elements[key].inputs.values() for binding in bindings
            for id, parts in _source_trial_names(plan, binding.element or binding.producer).items()
        }
    row = plan.row(key) if key is not None else None
    return dict(row.trial_names) if isinstance(row, PlannedRun) and row.trial_names is not None else {}


def _labelled_operation_descriptor(
    saved: _SavedLightReceipt, descriptor: DatasetDescriptor,
) -> tuple[DatasetDescriptor, Callable[[str, JsonValue], JsonValue]]:
    """The descriptor of an output of ``saved`` with each value the Plan names, of a coordinate or a step field, read as
    its name, and trials as their labels; and how it reads a value of a field, for those the descriptor does not hold. A
    step or operation the project no longer holds is a `StudioRemovedName`."""
    plan, elements = saved.plan, saved.elements
    names: dict[str, dict[str, str]] = {}
    for element in elements:
        for axis, values in element.names.items():
            if axis in STEP_LABELS:
                continue
            for value_id, name in values.items():
                names.setdefault(axis, {}).setdefault(value_id, name.outside)
    labels = descriptor.steps
    steps = saved.step_names() if labels else None
    removed: dict[str, list[RemovedName]] = {}
    if (trial := descriptor.coords.get("trial")) is not None and trial.inline_values is not None:
        trials = tuple(dict.fromkeys(value for value in trial.inline_values if isinstance(value, str)))
        parts = {
            id: label for element in elements for bindings in element.inputs.values() for binding in bindings
            for id, label in _source_trial_names(plan, binding.element or binding.producer).items()
        }
        names["trial"] = {
            named.id: named.name for named in _named_trials(trials, parts or numbered_trial_parts(trials))
            if named.name is not None
        }

    def read(name: str, value: JsonValue) -> JsonValue:
        if (label := labels.get(name)) is not None:
            if value is None:
                return None
            assert steps is not None and isinstance(value, int)
            named = steps[label, StepNumber(value)]
            if isinstance(named, LabelName):
                return named.outside
            if named not in (others := removed.setdefault(named.kind, [])):
                others.append(named)
            return StudioRemovedName(removed=named.kind, number=others.index(named) + 1).model_dump(mode="json")
        return names[name].get(value, value) if name in names and isinstance(value, str) else value

    def named(fields: Mapping[str, FieldDescriptor], chosen: Collection[str]) -> dict[str, FieldDescriptor]:
        return {
            name: field.model_copy(update={"inline_values": tuple(read(name, value) for value in field.inline_values)})
            if name in chosen and field.inline_values is not None else field
            for name, field in fields.items()
        }

    return descriptor.model_copy(update={
        "coords": named(descriptor.coords, names.keys() | labels.keys()),
        "variables": named(descriptor.variables, labels.keys()),
    }), read


def _check_base_rule(rule: str, runs: tuple[tuple[str, Mapping[str, SweepCoordinate]], ...]) -> StudioRunRuleCheck:
    """What a base rule chooses among the runs its step has without it, as expansion chooses them."""
    try:
        chosen = choose(rule, runs, coordinates=lambda run: run[1], producer="this step", ranked=False)
    except RuleRefusal as refusal:
        return StudioRunRuleCheck(total=len(runs), result=StudioRunRuleRefused(kind="refused", reason=refusal.detail, span=refusal.span))
    return StudioRunRuleCheck(
        total=len(runs), result=StudioRunRuleChosen(kind="chosen", runs=[row for row, _ in chosen.rows], count=len(chosen.rows)),
    )


class ProjectPlanService:
    def __init__(
        self, folders: ProjectFolderService, jobs: JobService,
        remote: ProjectRemoteRuns | None = None, activity: JobActivity | None = None,
    ) -> None:
        """With ``activity``, the checks keep each request's status until a name drops it, and follow the host's
        events in the backend's journal to drop and check again what they name; without, every check reads anew. With
        ``remote``, they read the machines' facts too, and follow its journal and its venues' events likewise."""
        self.folders = folders
        self.jobs = jobs
        self._remote = remote
        self._activity = activity
        self._structures: OrderedDict[int, _SessionStructure] = OrderedDict()
        self._structures_lock = Lock()
        self._closing = Event()
        self._checks: set[Thread] = set()
        self._checks_lock = Lock()
        self._shown: dict[str, _SessionStructure] = {}
        """By project, the session whose statuses were asked for last: the saved revision's, as a window shows it."""
        self._statuses: dict[tuple[str, Path], KeptStatuses] = {}
        """By project and Store, the statuses its checks keep."""
        folders.on_steps_compiled(self._steps_compiled, self._states_advanced)
        self._followed = ExitStack()
        self._followed.enter_context(jobs.kept_validity.subscribed(weakly(self._files_changed)))
        # Without a follower thread, nothing but its holders keeps the service: collected, it follows nothing.
        weakref.finalize(self, self._followed.close)
        self._stores_followed: set[Path] = set()
        if activity is not None or remote is not None:
            self._follow(activity.journal if activity is not None else None, remote)

    def _follow(self, host: Journal | None, remote: ProjectRemoteRuns | None) -> None:
        """Check again, on one thread, the steps whose requests the host's events in the backend's journal, the
        machines' changed facts and the venues' events name."""
        woken = Event()
        host_cursor = host.cursor if host is not None else None
        machines_cursor = remote.journal.cursor if remote is not None else None
        def follow() -> None:
            nonlocal host_cursor, machines_cursor
            while True:
                woken.wait()
                woken.clear()
                if self._closing.is_set():
                    return
                rechecks = JobEventRechecks()
                if host is not None:
                    answer = host.appends(host_cursor, 0)
                    host_cursor = answer.cursor
                    if isinstance(answer, ReadAgain):
                        self._read_again(None)
                    else:
                        for append in answer.appends:
                            for value in append.values.values():
                                if isinstance(value, HostEvent):
                                    for event in stream_events((value.entry,), projects=(), machine=False):
                                        rechecks.add(event)
                if remote is not None:
                    answer = remote.journal.appends(machines_cursor, 0)
                    machines_cursor = answer.cursor
                    if isinstance(answer, ReadAgain):
                        self._read_again(None)
                    else:
                        for append in answer.appends:
                            for value in append.values.values():
                                if isinstance(value, MachineFactsChanged) and self._shows(value.project, value.store):
                                    rechecks.add_facts(value.project, value.lifecycle, value.progress)
                                elif isinstance(value, VenuesMoved):
                                    self._venue_events(remote, value, rechecks)
                rechecks.run(self)

        def stop() -> None:
            self._closing.set()
            woken.set()
            thread.join()

        thread = Thread(target=follow, name="plan-events", daemon=True)
        for journal in (host, remote.journal if remote is not None else None):
            if journal is not None:
                self._followed.enter_context(journal.subscribed(woken.set))
        thread.start()
        self._followed.callback(stop)

    def _shows(self, project: str, store: Path) -> bool:
        with self._structures_lock:
            kept = self._shown.get(project)
        return kept is not None and kept.settled is not None and kept.settled.store_path == store

    def _venue_events(self, remote: ProjectRemoteRuns, moved: VenuesMoved, rechecks: JobEventRechecks) -> None:
        """Add to ``rechecks`` the events of the shown projects that each venue appended in ``moved``."""
        with self._structures_lock:
            shown = tuple(self._shown)
        if not shown:
            return
        for stream, after, through in moved.ranges():
            while after < through:
                try:
                    history = remote.venue_history(stream, after=after, through=through, projects=shown)
                except Exception:
                    _log.exception("Could not read a machine's events")
                    break
                after = history.cursor
                for event in history.events:
                    rechecks.add(event)

    def _kept_statuses(self, settled: SettledProjectPlan) -> KeptStatuses | None:
        """The statuses a check of ``settled`` keeps, once every host event is heard of; None before then."""
        if self._activity is None or not self._activity.following():
            return None
        with self._structures_lock:
            return self._statuses.setdefault((settled.project_id, settled.store_path), KeptStatuses())

    def _read_again(self, store: Path | None) -> None:
        """Drop the kept statuses of ``store``, or of every Store, and check again every shown step of its projects."""
        with self._structures_lock:
            for (_, root), statuses in self._statuses.items():
                if store is None or root == store:
                    statuses.drop_all()
            shown = [
                kept for kept in self._shown.values()
                if kept.settled is not None and (store is None or kept.settled.store_path == store)
            ]
        for kept in shown:
            with kept.lock:
                if (check := kept.check) is None or not kept.steps:
                    continue
                start = self._queue(check, kept.steps)
            if start:
                self._start_drain(kept, check)

    def _follow_store(self, store: Path) -> None:
        """Follow the Store of a shown revision, from the first such revision on."""
        with self._structures_lock:
            if store not in self._stores_followed and not self._closing.is_set():
                self._stores_followed.add(store)
                self._followed.enter_context(store_followed(store, partial(weakly(self._store_changed), store)))

    def _store_changed(self, store: Path, requests: frozenset[RequestId] | None) -> None:
        """Check again the shown steps whose statuses read what changed in ``store``, and the steps that read those;
        every shown step of its projects when the Store cannot say what changed."""
        with self._structures_lock:
            shown = [
                (project, kept) for project, kept in self._shown.items()
                if kept.settled is not None and kept.settled.store_path == store
            ]
        if requests is None:
            self._read_again(store)
            return
        for project, kept in shown:
            self.recheck(project, requests, readers=True)

    def _files_changed(self, dropped: Mapping[Path, frozenset[RequestId]]) -> None:
        """Check again the shown steps whose results' kept statuses a changed file dropped, and the steps that read
        those."""
        with self._structures_lock:
            shown = [
                (project, kept.settled.project_root) for project, kept in self._shown.items() if kept.settled is not None
            ]
        for project, root in shown:
            if requests := dropped.get(root):
                self.recheck(project, requests, readers=True)

    def stop(self) -> None:
        """Start no check or batch from now on. A batch that fails from now on, as one whose Host client has closed
        does, ends its check without a word."""
        self._closing.set()
        noted()

    def close(self) -> None:
        """Stop every check between batches, and wait for its thread to end. Close the Host client between `stop` and
        this, so that a batch waiting on the Host ends. The plans it kept are let go, with the files they watched."""
        with self._structures_lock:
            self._closing.set()
        self._followed.close()
        with self._checks_lock:
            threads = tuple(self._checks)
        for thread in threads:
            thread.join()
        with self._structures_lock:
            self._structures.clear()
            self._shown.clear()

    def _start_drain(self, kept: _SessionStructure, check: _Check) -> None:
        def drain() -> None:
            try:
                self._drain(kept, check)
            finally:
                with self._checks_lock:
                    self._checks.discard(current_thread())

        with self._checks_lock:
            if self._closing.is_set():
                check.draining = False
                return
            thread = Thread(target=drain, name="plan-check", daemon=True)
            self._checks.add(thread)
            thread.start()

    def _session_structure(self, session: int) -> _SessionStructure:
        with self._structures_lock:
            kept = self._structures.get(session)
            if kept is None:
                kept = self._structures[session] = _SessionStructure()
                if len(self._structures) > KEPT_COMPILE_SESSIONS:
                    self._structures.popitem(last=False)
            return kept

    def _kept_parts[ShareT: (StudioPlanStructure, StudioSavedTrainRuns)](
        self, parts_of: Callable[[_SessionStructure], Iterable[Mapping[StepAt, PlanPart[ShareT]]]],
    ) -> list[Mapping[StepAt, PlanPart[ShareT]]]:
        """What ``parts_of`` takes of each compile state kept, as it stands."""
        with self._structures_lock:
            states = tuple(self._structures.values())
        found = []
        for state in states:
            with state.lock:
                found.extend(dict(parts) for parts in parts_of(state))
        return found

    def _states_advanced(self, settled: SettledProjectPlan, advanced: Advanced) -> None:
        """Give the advanced compile state the shares and statuses of the steps it carried: its base's, and a share
        made now for a carried step whose base has none kept."""
        with self._structures_lock:
            base = self._structures.get(advanced.base)
        steps: dict[StepAt, PlanPart[StudioPlanStructure]] = {}
        steps_before: dict[StepAt, PlanPart[StudioPlanStructure]] = {}
        checked: dict[StepAt, tuple[int, PlanPart[StudioSavedTrainRuns]]] = {}
        checked_before: dict[StepAt, PlanPart[StudioSavedTrainRuns]] = {}
        failed: dict[StepAt, tuple[int, StudioCheckFailure]] = {}
        if base is not None:
            def planned(at: StepAt) -> bool:
                return (project := settled.plan.variant_projects.get(at[0])) is not None and at[1] in project.steps

            with base.lock:
                steps = {at: part for at, part in base.steps.items() if at in advanced.carried}
                steps_before = {
                    at: part for at, part in (base.steps_before | base.steps).items()
                    if at not in advanced.carried and planned(at)
                }
                checked = {at: part for at, part in base.checked.items() if at in advanced.carried}
                checked_before = {
                    at: part for at, part in (base.checked_before | {at: part for at, (_, part) in base.checked.items()}).items()
                    if at not in checked and planned(at)
                }
                failed = {at: failure for at, failure in base.failed.items() if at in advanced.carried}
        for at in advanced.carried - steps.keys():
            steps[at] = next_part(at, plan_step_structure(
                settled, at, settled.plan.parts[at].diagnostics, evaluation_tasks=self.jobs.registries.python_tasks,
            ), None)
        kept = self._session_structure(advanced.session)
        with kept.lock:
            kept.settled = settled
            kept.steps.update(steps)
            kept.steps_before.update(steps_before)
            kept.checked.update(checked)
            kept.checked_before.update(checked_before)
            kept.failed.update(failed)
            kept.published.extend(at for at in settled.plan.parts if at in advanced.carried)

    def _steps_compiled(self, settled: SettledProjectPlan, compiled: CompiledSteps) -> None:
        """Keep each compiled step's share of the plan structure, send it to the event connections, and give the
        step to the revision's check."""
        kept = self._session_structure(compiled.session)
        for at in compiled.steps:
            share = plan_step_structure(
                settled, at, compiled.diagnostics[at], evaluation_tasks=self.jobs.registries.python_tasks,
            )
            before = kept.steps_before.get(at)
            part = next_part(at, share, before)
            with kept.lock:
                kept.steps[at] = part
            self.folders.step_events.publish(StudioPlanStepCompiled(
                project_id=settled.project_id, step=StudioPlanStepAddress(variant=at[0], step_id=at[1]),
                structure=_step_packages(settled, part, part.sent(before, settled.revision)),
            ))
        self._follow_store(settled.store_path)
        with kept.lock:
            kept.settled = settled
            kept.published.extend(compiled.steps)
            check = kept.check
            if check is None:
                return
            check.queue.extend(compiled.steps)
            start = not check.draining
            check.draining = True
        if start:
            self._start_drain(kept, check)

    def check(
        self, project_id: str, *, revision: str, held: frozenset[int] = frozenset(), start: bool = True,
        automatic: bool = True,
    ) -> StudioSavedTrainRuns:
        """At once, one saved revision's statuses: each step's latest checked part, and the others pending. A reader
        that holds the parts ``held`` is sent what differs from them.

        Starts the revision's compile if none is running, and a check of its statuses that supersedes the one before;
        without ``start``, only when none has been started.
        The check reads each step's requests once the step has compiled, and sends each step's share to the event
        connections. Validity maintenance runs per step; automatic runs are admitted once every step is checked, if
        this or an earlier reader of the revision asked for them with ``automatic``.
        """
        progress = self.folders.plan_progress(project_id, revision=revision)
        kept = self._session_structure(progress.session)
        before = held_parts(self._kept_parts(lambda other: (
            other.checked_before, {at: part for at, (_, part) in other.checked.items()},
        )), held)
        drains = False
        with kept.lock:
            header = self._header(kept, progress)
            kept.order = progress.order
            check = kept.check
            if check is None or start:
                if check is None:
                    check = kept.check = _Check(0, progress.prepared.project_id, [], maintains=False, admits=False)
                check.maintains |= automatic
                check.anew, check.admits, check.whole = True, check.maintains, check.whole + 1
                check.first, check.automatic = None, AutomaticRuns()
                drains = self._queue(check, kept.published)
            number = check.number
            shares, failed, pending = [], [], []
            for at in progress.order:
                share, failure = kept.checked.get(at), kept.failed.get(at)
                if failure is not None and (share is None or failure[0] > share[0]):
                    failed.append((at, *failure))
                elif share is not None:
                    shares.append((at, *share))
                else:
                    pending.append(at)
        with self._structures_lock:
            self._shown[progress.prepared.project_id] = kept
        if drains:
            self._start_drain(kept, check)
        revision = progress.prepared.revision
        sent = [(at, checked, part.sent(before.get(at), revision)) for at, checked, part in shares]
        return joined_runs(revision, header.window_map, sent, failed, pending, number, progress.order)

    def recheck(
        self, project_id: str, requests: Collection[RequestId], *, readers: bool, admits: bool = False,
        addresses: Mapping[RequestId, Collection[str]] | None = None,
    ) -> None:
        """Drop the kept statuses of ``requests`` and check again, in the revision of ``project_id`` whose statuses
        were asked for last, the compiled steps that hold one of them; with ``readers``, also the steps that read
        those, transitively, whose statuses are dropped too. With ``admits``, the check admits the automatic runs of
        the steps it checks again.

        ``addresses`` gives a request's jobs' addresses: for a request the revision holds no row of, as an earlier
        revision's job at a row's address, what was read at those addresses is dropped and their steps checked again."""
        with self._structures_lock:
            kept = self._shown.get(project_id)
        if kept is None:
            return
        with kept.lock:
            settled, check = kept.settled, kept.check
            if settled is None:
                return
            plan = settled.plan
            steps = plan.holding_steps(requests)
            if readers:
                steps = plan.reading_steps(steps)
            unheld = {
                address: at for request, places in (addresses or {}).items() if not plan.holding_steps((request,))
                for address in places if (at := _address_step(address)) is not None and at in plan.parts
            }
            with self._structures_lock:
                statuses = self._statuses.get((project_id, settled.store_path))
            if statuses is not None:
                found, dropped = _rows_of(plan, steps, requests=None if readers else requests, also=requests)
                statuses.drop(found, dropped | unheld.keys())
            steps |= set(unheld.values())
            steps = [at for at in steps if at in kept.steps]
            if check is None or not steps:
                return
            if admits and check.maintains:
                check.admitting.update(steps)
            if set(steps) <= set(check.queue):
                return
            start = self._queue(check, steps)
        if start:
            self._start_drain(kept, check)

    @staticmethod
    def _queue(check: _Check, steps: Iterable[StepAt]) -> bool:
        """Start a check of ``steps`` with a new number, under its session's lock; whether a thread must drain it."""
        check.number = next(_checks)
        check.queue = list(dict.fromkeys((*check.queue, *steps)))
        start = bool(check.queue) and not check.draining
        check.draining = check.draining or start
        return start

    def _header(self, kept: _SessionStructure, progress: PlanProgress) -> StudioPlanStructure:
        """The revision's header, with the Problems that belong to no step as they stand now: a package Problem
        named by a step is known once that step has compiled."""
        if kept.header is None:
            kept.header = StudioPlanStructure(
                revision=progress.prepared.revision, rows=[],
                window_map=plan_map(
                    progress.prepared, steps=(), diagnostics=(), evaluation_tasks=self.jobs.registries.python_tasks,
                ),
            )
        latest = kept.settled if kept.settled is not None else progress.prepared
        problems = [
            diagnostic_refusal(problem, declaration=project_declaration_name(latest.configuration.project))
            for problem in latest.plan.project_diagnostics
        ]
        return kept.header.model_copy(update={"window_map": kept.header.window_map.model_copy(update={"problems": problems})})

    def _drain(self, kept: _SessionStructure, check: _Check) -> None:
        """Read the steps ``check`` has queued, a batch at a time, until none is left; each batch under the number of
        the check that was latest when it was taken, and taken while no read holds or waits for a permit.

        A batch that fails is recorded as failed and sent to the event connections, and the checks go on.
        """
        while True:
            wait_for_reads(self._closing.is_set)
            with kept.lock:
                batch = tuple(dict.fromkeys(check.queue))
                check.queue.clear()
                if not batch or self._closing.is_set():
                    check.draining = False
                    return
                number, whole, admits = check.number, check.whole, check.admits
                scope = frozenset(check.admitting.intersection(batch))
                check.admitting -= scope
                checked = None if check.anew else check.read
                check.anew = False
                settled = kept.settled
                planned = {at: kept.steps[at].share.window_map for at in batch}
            assert settled is not None
            try:
                with underway():
                    self._check_steps(kept, check, settled, planned, _Batch(number, whole, admits, checked, scope))
            except Exception as error:
                if self._closing.is_set():
                    check.draining = False
                    return
                failure = (
                    StudioCheckFailure(refusals=list(error.refusals)) if isinstance(error, Refused)
                    else StudioCheckFailure(defect=defect_ref(error, f"a check of the statuses of {check.project_id}"))
                )
                with kept.lock:
                    failed = [at for at in batch if _held_check(kept, at) < number]
                    for at in failed:
                        kept.failed[at] = number, failure
                if failed:
                    self.folders.step_events.publish(StudioPlanCheckFailed(
                        project_id=check.project_id, revision=settled.revision, check=number, refusals=failure.refusals, defect=failure.defect,
                        steps=[StudioPlanStepAddress(variant=variant, step_id=step) for variant, step in failed],
                    ))

    def _check_steps(
        self, kept: _SessionStructure, check: _Check, settled: SettledProjectPlan, planned: Mapping[StepAt, StudioPlanMap],
        batch_of: _Batch,
    ) -> None:
        batch = frozenset(planned)
        remote, openings = self._remote.plan_facts(settled) if self._remote is not None else ((), None)

        number = batch_of.number
        reads = self.jobs.open_store(settled.store_path, settled.project_root, settled.plan)
        view = read_settled_project_plan(
            settled, self.jobs, remote_attempts=remote,
            openings=openings, reads=reads, steps=batch, checked=batch_of.checked,
            statuses=self._kept_statuses(settled),
        )
        automatic = AutomaticRuns()
        if reads.validity is not None and (batch_of.admits or batch_of.scope):
            requests = {
                node.request_id
                for node in chain(settled.plan.runs_of(batch), settled.plan.light_requests_of(batch).values())
            }
            own = replace(view.jobs, by_request=MappingProxyType({
                request: attempts for request, attempts in view.jobs.by_request.items() if request in requests
            }))
            automatic = self.jobs.choose_automatic_runs(
                settled, own, reads, steps=batch if batch_of.admits else batch_of.scope,
            )
        evaluation_tasks = self.jobs.registries.python_tasks
        shares = {
            at: view.response(include_window_map=True, evaluation_tasks=evaluation_tasks, steps={at}, planned=map)
            for at, map in planned.items()
        }
        # Only the thread that drains the session's checks gives its steps a checked part.
        parts = {}
        for at, share in shares.items():
            before = kept.checked[at][1] if at in kept.checked else kept.checked_before.get(at)
            parts[at] = next_part(at, share, before), before
        with kept.lock:
            check.read = view
            parts = {at: part for at, part in parts.items() if _held_check(kept, at) < number}
            for at, (part, before) in parts.items():
                kept.checked[at] = number, part
                if before is not None:
                    kept.checked_before[at] = before
            whole = False
            scoped = AutomaticRuns()
            if batch_of.whole == check.whole and check.admits:
                if check.first is None:
                    check.first = reads.view
                check.automatic |= automatic
                whole = not check.anew and (
                    all(at in view.steps for at in kept.order) if view.steps is not None else True
                )
                if whole:
                    check.admits = False
            elif batch_of.scope:
                scoped = replace(automatic, keys=tuple(
                    key for key in automatic.keys if (key.variant, key.step) in batch_of.scope
                ))
        for (variant, step), (part, before) in parts.items():
            self.folders.step_events.publish(StudioPlanStepChecked(
                project_id=check.project_id, revision=settled.revision,
                step=StudioPlanStepAddress(variant=variant, step_id=step), check=number,
                runs=_step_packages(settled, part, part.sent(before, settled.revision)),
            ))
        if scoped.keys:
            self.jobs.admit_automatic(self.folders, settled, scoped)
        if whole:
            self.jobs.admit_automatic(self.folders, settled, check.automatic)
            assert check.first is not None
            check.first.finish_project_read()

    def read(
        self, project_id: str, *, revision: str | None, steps: Collection[StepAt] | None = None,
        source_runs: Iterable[RunKey] = (), maintain_validity: bool = False, exact: bool = False,
        status: Callable[[str], None] = lambda text: None,
    ) -> ProjectPlanRead:
        """Read one saved revision and its request-scoped attempt evidence: of ``steps`` and the steps they read, or
        of every step. Waits for the compile of those steps only. ``status`` hears when the results check starts. An
        ``exact`` read stats the files of the results it shows, for a command; a window's follows the file feed."""
        settled = self.folders.read_plan(project_id, revision=revision, source_runs=source_runs, steps=steps)
        phases.mark(
            "compile",
            steps=len(settled.plan.steps if steps is None else {at for step in steps for at in settled.plan.closure(step)}),
            computed=sum(settled.computed.values()),
        )
        checked = None if steps is None else admission_steps(settled.plan, steps)
        runs = sum(
            isinstance(row, PlannedAnalyzeRun | PlannedRun)
            for row in (settled.plan.rows if checked is None else (
                row for at in checked if at in settled.plan.parts for row in settled.plan.parts[at].rows
            ))
        )
        status(f"Checking {counted(runs, 'run')}")
        remote, openings = self._remote.plan_facts(settled) if self._remote is not None else ((), None)
        reads = self.jobs.open_store(settled.store_path, settled.project_root, settled.plan, exact=exact)
        view = read_settled_project_plan(
            settled, self.jobs, remote_attempts=remote, openings=openings, reads=reads, steps=checked,
        )
        if maintain_validity:
            self.jobs.admit_automatic(self.folders, settled, self.jobs.choose_automatic_runs(settled, view.jobs, reads))
        return view

    def stopped_checkpoint(self, project_id: str, *, revision: str, job_id: str) -> StudioStoppedCheckpoint:
        """The update a stopped Train job of the revision's Store holds a checkpoint of, as the Host authenticates it.

        Reads the revision's files for its Store, and compiles nothing.
        """
        text = self.folders.read_authored_snapshot(project_id, revision=revision)
        try:
            at = self.jobs.host.stopped_checkpoint(
                job_id, project=self.folders.project_id(project_id), manifest_root=str(text.store_path),
            )
        except Refused as error:
            if not host_absent(error):
                raise
            at = None
        return StudioStoppedCheckpoint(at=at)

    def structure(
        self, project_id: str, *, revision: str, held: frozenset[int] = frozenset(),
    ) -> StudioPlanStructure:
        """At once, one saved revision's plan structure: the steps compiled so far, and the others pending. A reader
        that holds the parts ``held`` is sent what differs from them.

        Starts the revision's compile if none is running, and compiles nothing itself.
        """
        progress = self.folders.plan_progress(project_id, revision=revision)
        kept = self._session_structure(progress.session)
        with kept.lock:
            header = self._header(kept, progress)
            parts = dict(kept.steps)
        before = held_parts(self._kept_parts(lambda other: (other.steps_before, other.steps)), held)
        return joined_structure(
            header, (parts[at].sent(before.get(at), progress.prepared.revision) for at in progress.order if at in parts),
            (at for at in progress.order if at not in parts), progress.order,
        )

    def step_structure(self, project_id: str, *, revision: str, variant: str, step: str) -> StudioPlanStepCompiled:
        """Once ``step`` and the steps it reads have compiled, its share of the revision's plan structure, as its
        ``plan_step`` event carries it. The revision's compile session compiles that step before any other."""
        at = (variant, step)
        settled = self.folders.read_plan(project_id, revision=revision, steps={at})
        progress = self.folders.plan_progress(project_id, revision=revision)
        kept = self._session_structure(progress.session)
        with kept.lock:
            part = kept.steps.get(at)
        if part is None:
            raise Refused(PlanHasNoStep(at=Place(variant=variant, step=step)))
        return StudioPlanStepCompiled(
            project_id=self.folders.project_id(project_id), step=StudioPlanStepAddress(variant=variant, step_id=step),
            structure=_step_packages(settled, part, part.sent(None, settled.revision)),
        )

    def run_followed(self, project_id: str, *, revision: str, variant: str, step: str, row: str) -> StudioRunFollowed:
        """What the run follows, and what its roles that a sweep patch binds read. Compiles the step and the steps it
        reads, and reads no result."""
        key = RunKey(variant, step, row)
        plan = self.folders.read_plan(project_id, revision=revision, steps={(variant, step)}).plan
        planned = next((item for item in plan.rows if item.key == key), None)
        if planned is None:
            raise Refused(PlanHasNoRun(at=Place(variant=variant, step=step, row=row)))
        patched = {role for role, _ in patched_bindings(plan.steps[variant, step].sweep)}
        roles: dict[str, list[StudioRunFollowedMember]] = {}
        for role, bound in getattr(planned, "inputs", {}).items():
            members = bound if isinstance(bound, tuple) else (bound,)
            if role not in patched and not any(
                member.followed is not None or isinstance(member.member, DefinitionMember) for member in members
            ):
                continue
            roles[role] = [
                StudioRunFollowedMember(
                    run=StudioSavedTrainKey.model_validate(member.producer, from_attributes=True),
                    element=member.producer_element,
                )
                for member in members if member.producer is not None
            ]
        return StudioRunFollowed(
            project_id=self.folders.project_id(project_id), revision=revision,
            key=StudioSavedTrainKey.model_validate(key, from_attributes=True),
            roles=roles, values=dict(planned.followed_values),
        )

    def step_runs(self, project_id: str, *, revision: str, variant: str, step: str) -> StudioSavedTrainRuns:
        """``step``'s share of the revision's checked runs, read now: what its ``plan_step_checked`` event carries.

        Compiles the step and the steps it reads, and reads the requests of those steps only: a step's statuses follow
        the statuses of what it reads, as in the check. Starts and supersedes no check and publishes nothing; a failure
        is this request's own.
        """
        at = (variant, step)
        view = self.read(project_id, revision=revision, steps={at})
        kept = self._session_structure(self.folders.plan_progress(project_id, revision=revision).session)
        with kept.lock:
            part = kept.steps.get(at)
        if part is None:
            raise Refused(PlanHasNoStep(at=Place(variant=variant, step=step)))
        return view.response(
            include_window_map=True, evaluation_tasks=self.jobs.registries.python_tasks, steps={at},
            planned=part.share.window_map,
        )

    def response(self, view: ProjectPlanRead, *, include_window_map: bool) -> StudioSavedTrainRuns:
        evaluation_tasks = self.jobs.registries.python_tasks
        return view.response(include_window_map=include_window_map, evaluation_tasks=evaluation_tasks)

    def step_trials(
        self, project_id: str, *, revision: str, variant: str, step: str, rows: Collection[str] = (),
    ) -> StudioStepTrials:
        """The trials the step's Tasks state, and those recorded by the result a window draws for each Evaluate run of
        ``rows``. Reads the attempts of those runs and the detail of those results, and no other run's."""
        settled = self.folders.read_plan(project_id, revision=revision, steps={(variant, step)})
        planned = [row for row in settled.plan.rows if (row.key.variant, row.key.step) == (variant, step)]
        shown = [
            row for row in planned
            if row.key.row in rows and isinstance(row, PlannedRun) and row.kind == "evaluate"
        ]
        jobs = self.jobs.read_plan_attempts(
            project=settled.project_id, store=settled.store_path,
            requests={run.request_id for run in shown},
            addresses={plan_attempt_key(run.key) for run in shown},
        ) if shown else None
        return step_trials(settled.plan, planned, self.jobs.registries.python_tasks, shown, jobs)

    def run_details(self, project_id: str, *, revision: str, keys: Sequence[RunKey]) -> StudioRunDetails:
        """The detail of the saved results of the runs ``keys``, which a window reads for the runs it shows: each
        result's notice, and what an Evaluate result recorded.

        Reads the attempts of those runs' requests and addresses and the detail of their results, and no other run's.
        """
        settled = self.folders.read_plan(project_id, revision=revision, steps={(key.variant, key.step) for key in keys})
        rows = [
            row for key in dict.fromkeys(keys)
            if isinstance(row := settled.plan.row(key), (PlannedRun, PlannedAnalyzeRun))
        ]
        if not rows:
            return StudioRunDetails(runs=[])
        reads = self.jobs.open_store(settled.store_path, settled.project_root, settled.plan)
        jobs = self.jobs.read_plan_attempts(
            project=settled.project_id, store=settled.store_path,
            requests={request for row in rows for request in _row_requests(row)},
            addresses={plan_attempt_key(row.key) for row in rows if row.kind == "evaluate"},
            project_root=settled.project_root, reads=reads,
        )
        trains = _train_history(
            settled, jobs, reads.view, [row for row in rows if isinstance(row, PlannedRun) and row.kind == "train"],
        )

        stated: dict[VersionNotice, int] = {}

        def detail(row: PlannedRun | PlannedAnalyzeRun) -> StudioRunDetail:
            if isinstance(row, PlannedRun) and row.kind == "evaluate":
                success, previous = _evaluation_successes(row, jobs)
                attempts = jobs.by_request.get(row.request_id)
                found = _evaluation_run_detail(
                    row.key, success, previous, attempts[-1] if attempts else None, row.inputs.get("subject"),
                )
                shown = [success]
            elif isinstance(row, PlannedRun) and row.kind == "train":
                found = StudioRunDetail(key=StudioSavedTrainKey.model_validate(row.key, from_attributes=True))
                result = trains[row.key].result
                shown = [next(
                    attempt.read() for attempt in jobs.by_request[row.request_id] if attempt.job_id == result.job_id
                ) if result is not None else None]
            else:
                found = StudioRunDetail(key=StudioSavedTrainKey.model_validate(row.key, from_attributes=True))
                shown = [
                    next((attempt for attempt in reversed(jobs.by_request.get(request, ())) if attempt.light_success), None)
                    for request in _row_requests(row)
                ]
            notices = [
                StudioResultNotice(job_id=attempt.job_id, notice=stated.setdefault(notice, len(stated))) for attempt in shown
                if attempt is not None and attempt.notice is not None and (notice := attempt.notice.read()) is not None
            ]
            return found.model_copy(update={"notices": notices}) if notices else found

        runs = [detail(row) for row in rows]
        return StudioRunDetails(runs=runs, notices=list(stated))

    def _saved_light_receipt(self, project: str, revision: str, job_id: str, role: str) -> _SavedLightReceipt:
        """Read a result the saved Plan shows, without reading the Plan's other results."""
        # A result is shown wherever a planned request equals its own or was given it, which can be any step.
        settled = self.folders.read_plan(
            project, revision=revision, steps=self.folders.step_addresses(project, revision=revision),
        )
        view = ResultView(settled.store_path)
        ref = view.attempt_ref(job_id)
        if ref is None:
            raise job_missing(job_id)
        try:
            receipt = view.read_receipt(ref)
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise JobConflict("The saved result receipt could not be authenticated.") from error
        if role not in _light_products(receipt):
            raise job_missing(job_id)
        request = receipt.request.id
        nodes = [node for node in settled.plan.light_requests.values() if node.request_id == request]
        if nodes and view.authored_ref(request) == ref:
            try:
                account = view.standing(request, ref)
            except (ValueError, KeyError) as error:
                raise job_missing(job_id) from error
            if isinstance(account, UNREAD):
                raise job_missing(job_id)
        else:
            nodes = self._nodes_showing(settled, receipt, view)
            if not nodes:
                raise job_missing(job_id)
        return _SavedLightReceipt(settled, view, ref, receipt, tuple(nodes), partial(self._made_at, settled))

    def _made_at(
        self, settled: SettledProjectPlan, requests: Collection[RequestId],
    ) -> Mapping[RequestId, Collection[Maker]]:
        """Where the project made each of ``requests``: the address each of its jobs was admitted at, whether or not the
        plan still has it, and the planned addresses that were given one of those jobs' results."""
        wanted = {request.partition(":")[0] for request in requests}
        planned: dict[str, Maker] = {
            plan_attempt_key(run.key): Maker(run.key.variant, run.key.step)
            for run in settled.plan.runs if run.kind in wanted
        } | {
            plan_attempt_key(key): Maker(key.run.variant, key.run.step, key.name)
            for key in settled.plan.elements if "analyze" in wanted
        }
        read = partial(self.jobs.host.jobs_snapshot, project=settled.project_id, start_host=False)
        try:
            jobs = {
                job["id"]: job for job in read(requests=sorted(requests))["jobs"]
                if job["request"] in requests and job["data"].get("manifest_root") == str(settled.store_path)
            }
            given = read(
                job_ids=sorted(jobs), attempt_addresses=(str(settled.store_path), sorted(planned)),
            ).get("attempt_addresses", {}) if jobs else {}
        except Refused as error:
            if not host_absent(error):
                raise
            return {}
        makers: dict[RequestId, set[Maker]] = {}
        for id, job in jobs.items():
            found = makers.setdefault(job["request"], set())
            found.update(planned[address] for address in given.get(id, ()))
            if (maker := _address_maker(job["data"].get("run_key"))) is not None:
                found.add(maker)
        return makers

    def _nodes_showing(
        self, settled: SettledProjectPlan, receipt: Success, view: ResultView,
    ) -> list[PlannedRun | PlannedElement]:
        """The planned requests whose current or previous result is this earlier attempt."""
        job_id = receipt.attempt
        nodes = {plan_attempt_key(key): node for key, node in settled.plan.light_requests.items()}
        try:
            snapshot = self.jobs.host.jobs_snapshot(
                project=settled.project_id, job_id=job_id, start_host=False,
                attempt_addresses=(str(settled.store_path), list(nodes)),
            )
        except Refused as error:
            if not host_absent(error):
                raise
            return []
        shown = {
            *snapshot.get("attempt_addresses", {}).get(job_id, ()),
            *(job["data"].get("run_key") for job in snapshot["jobs"]),
            *(address for address, node in nodes.items() if node.request_id == receipt.request.id),
        }
        nodes = {address: node for address, node in nodes.items() if address in shown}
        if not nodes:
            return []
        attempts = self.jobs.read_plan_attempts(
            project=settled.project_id, store=settled.store_path, addresses=nodes,
            requests={node.request_id for node in nodes.values()}, reads=StoreReads(view, None),
        )
        return [
            node for node in nodes.values()
            if (history := _light_history(settled, attempts, node, view))
            and any(result is not None and result.job_id == job_id for result in (history.result, history.previous))
        ]

    def light_product(
        self, project: str, revision: str, job_id: str, role: str, member: str,
    ) -> SavedLightProduct:
        """Read a product of a current or previous result visible on the saved Plan."""
        saved = self._saved_light_receipt(project, revision, job_id, role)
        store, receipt = saved.store, saved.receipt
        try:
            product, = receipt.products[role]
            content = success_content_ref(product.content)
            if isinstance(content, ContentTreeRef):
                files = {entry.relative_path: entry.object for entry in store.get_tree(content).files}
                selected = files.get(member)
                if selected is None:
                    raise job_missing(job_id)
                media_type = guess_type(member)[0] or "application/octet-stream"
                policy = None
                if member == REPORT_HTML_NAME:
                    script = files.get(PLOTLY_SCRIPT_NAME)
                    if script is not None:
                        store.verify_object(script)
                    policy = report_content_security_policy(script.sha256 if script is not None else None)
                return SavedLightProduct(store.get_object(selected), media_type, policy)
            if (role, member) not in {(TABLE_ROLE, "table.json"), (PLOTLY_FIGURE_ROLE, "figure.json")}:
                raise job_missing(job_id)
            request = read_effective_request(receipt, store.get_object)
            if not isinstance(request.spec, RenderRequestSpec):
                raise ValueError("Expected a saved view request.")
            document = request.spec.document
            names = saved.view_names()
            if role == TABLE_ROLE and isinstance(document, TableDocument):
                from feedbax.analysis.table_document import project_table

                TableProduct(content=product.content)
                stored = StoredTableContent.model_validate(strict_json_loads(store.get_object(content)))
                table = project_table(stored, document, names[document.dataset], own_names=request.spec.names)
                return SavedLightProduct(table.model_dump_json().encode(), TABLE_MEDIA_TYPE)
            if role != PLOTLY_FIGURE_ROLE or not isinstance(document, FigureDocument):
                raise ValueError("The saved view request does not match the product.")
            from feedbax.plot.figure_labels import project_figure_task_labels

            labelled = project_figure_task_labels(
                store.get_object(content), request.spec.document, names, base_names=request.spec.names,
            )
            return SavedLightProduct(labelled, "application/json")
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise JobConflict("The saved product could not be authenticated.") from error


    def _operation_product(
        self, project: str, revision: str, job_id: str, role: str,
    ) -> tuple[_SavedLightReceipt, ReceiptProduct]:
        saved = self._saved_light_receipt(project, revision, job_id, role)
        if not saved.receipt.request.id.startswith(("analyze:", "synthesize:")):
            raise job_missing(job_id)
        try:
            product, = saved.receipt.products[role]
        except (TypeError, ValueError, KeyError) as error:
            raise JobConflict("The saved operation product could not be authenticated.") from error
        return saved, product

    @contextmanager
    def _operation_dataset(
        self, project: str, revision: str, job_id: str, role: str,
    ) -> Iterator[tuple[_SavedLightReceipt, Dataset]]:
        """The product's values, from the Store, or from the Host's custody when the Store did not keep it; an output
        the Host no longer holds for this Store is refused as `output_not_kept`."""
        saved, product = self._operation_product(project, revision, job_id, role)
        store = saved.store
        if isinstance(product, NotKeptProduct):
            # Equal bytes the Host holds for another Store are not held for this one.
            request = saved.receipt.request.id
            settled = saved.settled
            held = self.jobs.read_plan_attempts(
                project=settled.project_id, store=settled.store_path, requests={request},
            ).held_facts
            item = read_result(SuccessView(store), saved.ref, held).item(role, product.name)
            if item is None or item.state != "held":
                raise Refused(OutputNotKept(
                    producer=request, outputs=(f"{role}/{product.name}",),
                    descriptor=self.operation_dataset(project, revision, job_id, role),
                ))
            store = ImmutableArtifactBlobProvider(self.jobs.host.root / HELD_DIRECTORY)
        try:
            with open_stored_dataset(store, dataset_member(product)) as dataset:
                yield saved, dataset
        except FileNotFoundError as error:
            if not isinstance(product, NotKeptProduct):
                raise JobConflict("The saved operation product could not be authenticated.") from error
            raise Refused(OutputNotKept(
                producer=saved.receipt.request.id, outputs=(f"{role}/{product.name}",),
                descriptor=self.operation_dataset(project, revision, job_id, role),
            )) from error
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise JobConflict("The saved operation product could not be authenticated.") from error

    def operation_dataset(self, project: str, revision: str, job_id: str, role: str) -> DatasetDescriptor:
        """Read the descriptor of a visible Analyze product, its coordinates read by name. The descriptor of an output
        the Store did not keep is read from its descriptor object, held or not."""
        saved, product = self._operation_product(project, revision, job_id, role)
        if isinstance(product, NotKeptProduct):
            try:
                descriptor = read_descriptor_object(saved.store, product.descriptor_object)
            except (OSError, TypeError, ValueError, KeyError) as error:
                raise JobConflict("The saved operation product could not be authenticated.") from error
            return _labelled_operation_descriptor(saved, descriptor)[0]
        with self._operation_dataset(project, revision, job_id, role) as (saved, dataset):
            return _labelled_operation_descriptor(saved, dataset.descriptor)[0]

    def operation_dataset_page(
        self, project: str, revision: str, job_id: str, role: str, *, field: str, offset: int, limit: int,
    ) -> StudioOperationDatasetPage:
        with self._operation_dataset(project, revision, job_id, role) as (saved, dataset):
            descriptor = dataset.descriptor
            if field not in descriptor.variables and field not in descriptor.coords:
                raise Refused(DatasetFieldMissing(field=field))
            read = None
            if field in descriptor.coords or field in descriptor.steps:
                descriptor, read = _labelled_operation_descriptor(saved, descriptor)
            shape = descriptor.shape(field)
            total = prod(shape)
            stop = min(total, offset + limit)
            inline = descriptor.field(field).inline_values
            if offset >= stop:
                values = []
            elif inline is not None:
                values = list(inline[offset:stop])
            else:
                values = _operation_values(dataset, field, shape, offset, stop)
                if read is not None:
                    values = [read(field, value) for value in values]
            return StudioOperationDatasetPage(field=field, offset=offset, total=total, values=values)

    def figure_mean(self, project: str, body: StudioSavedFigureMeanRequest) -> SavedLightProduct:
        """The figure of job ``body.job_id`` drawn as each condition's mean, as `StudioFigureMean`. It renews the hold on
        the outputs of every request it reads, which the window renews while it shows it; an output the Store does not
        keep and the Host no longer holds is refused as `output_not_kept`, a Store file that cannot be read as
        `store_unreadable` or `object_in_trash`, and a Mean the trials cannot take as `cannot_run`."""
        from feedbax.host.light_worker import dataset_producers, render_saved_figure

        saved = self._saved_light_receipt(project, body.revision, body.job_id, PLOTLY_FIGURE_ROLE)
        store, receipt = saved.store, saved.receipt
        try:
            holds = sorted(dataset_producers(SuccessView(store), receipt.inputs))
            self.jobs.hold(store, holds)
            request = read_effective_request(receipt, store.get_object)
            content = render_saved_figure(
                store, request, receipt.inputs, mean=body.mean, task_names=saved.view_names(),
                held=ImmutableArtifactBlobProvider(self.jobs.host.root / HELD_DIRECTORY),
            )
            # The figure is embedded as rendered, not parsed again.
            return SavedLightProduct(
                b'{"figure":' + content + b',"holds":' + json.dumps(holds).encode() + b"}", "application/json",
            )
        except CannotRun as error:
            raise Refused(CannotRunRequest(detail=error.reason)) from error
        except Unreadable as error:
            raise Refused(error.refusal) from error
        except OSError as error:
            raise Refused(unreadable(error)) from error

    def check_run_rule(self, project_id: str, body: StudioRunRuleRequest) -> StudioRunRuleCheck:
        """What ``body.rule`` chooses among the producer's planned rows, as the plan would choose them."""
        settled = self.folders.read_plan(project_id, revision=body.revision, steps={(body.variant, body.step)})
        plan = settled.plan
        step = plan.steps.get((body.variant, body.step))
        if step is None:
            raise ProjectFolderInvalid(f"{body.step} is not a step of {body.variant}.")
        rows = [row for row in plan.rows if (row.key.variant, row.key.step) == (body.variant, body.step)]
        if body.base:
            return _check_base_rule(body.rule, step.base_runs if step.base_runs is not None else tuple(
                (row.key.row, row.selection_coordinates) for row in rows
            ))
        coordinates = {id(row): row.selection_coordinates for row in rows}
        metrics = sorted(common_train_metrics(rows)) if body.ranked else []
        try:
            chosen = choose(
                body.rule, rows, coordinates=lambda row: coordinates[id(row)], producer=step.name,
                ranked=body.ranked, final_metrics=common_train_metrics if step.kind == "train" else None,
            )
        except RuleRefusal as refusal:
            return StudioRunRuleCheck(
                total=len(rows), metric_names=metrics, result=StudioRunRuleRefused(kind="refused", reason=refusal.detail, span=refusal.span),
            )
        best = chosen.best
        groups = {tuple(coordinates[id(row)][axis].value_id for axis in best.per) for row in chosen.rows} if best else ()
        members = chosen.rows
        if chosen.conditions:
            reads = self.jobs.open_store(settled.store_path, settled.project_root, settled.plan)
            attempts = self.jobs.read_plan_attempts(
                project=settled.project_id, store=settled.store_path, project_root=settled.project_root,
                requests={row.request_id for row in members if isinstance(row, PlannedRun)}, reads=reads,
            )
            check_metric = _final_metric_check(settled, _train_history(settled, attempts, reads.view), reads.view)
            members = _settled_metric_members(members, lambda row: (
                check_metric(row.key, row.request_id, bind_metric_conditions(
                    body.rule, chosen.conditions, coordinates[id(row)],
                )) if isinstance(row, PlannedRun) else None
            ))
        return StudioRunRuleCheck(total=len(rows), metric_names=metrics, result=StudioRunRuleChosen(
            kind="chosen",
            runs=[row.key.row for row in members],
            count=best.count * len(groups) if best else len(members),
            conditional=bool(chosen.conditions),
        ))

    def subset_to_rows(self, project_id: str, body: StudioSubsetToRowsRequest) -> StudioSubsetToRowsEdit:
        """Replace one measured selection of an Evaluate subject with the rows its chosen attempts bound.

        The other selections of the input, and every row they give, are left as they are.
        """
        from feedbax.web.services.trial_scope import file_value
        from feedbax.web.services.project_folder import preview_authored_files
        from feedbax.web.services.authored_scope import preview_plan

        view = self.read(project_id, revision=body.revision, steps={(body.variant, body.step)})
        before = view.settled.plan
        subset = before.subsets.get((body.variant, body.step, body.input))
        project = self.folders.read(project_id, revision=body.revision).project
        step = project.steps.get(body.step)
        role, *item = body.input.split(".")
        binding = step.inputs.get(role) if step and role == "subject" else None
        index = int(item[0]) if item else None
        selection = (
            binding[index] if isinstance(binding, list) and index is not None and index < len(binding)
            else binding if index is None else None
        )
        if project.sweep is not None or not isinstance(selection, StepReference) or selection.where is None:
            raise ProjectFolderInvalid("Choose a locally authored Best input in the base project.")
        if subset is None or not subset.ranks or len(body.attempts) != len(subset.ranks):
            raise ProjectFolderInvalid("Choose one bound attempt for every Best rank.")
        runs = {
            run.key: run for run in before.runs if (run.key.variant, run.key.step) == (body.variant, body.step)
        }
        attempts = set(body.attempts)
        bound = {
            attempt.job_id: _planned_bound(bound, runs[key].inputs.get("subject"))
            for key, history in view.attempts_by_run.items()
            if key in runs
            for attempt in history if attempt.job_id in attempts and (bound := attempt.bound()) is not None
        }
        by_rank = {member.key: member for member in bound.values() if member is not None}
        if (
            bound.keys() != attempts or by_rank.keys() != set(subset.ranks)
            or any(
                len({by_rank[key].selection_sha256 for key in group.ranks}) != 1
                for group in subset.rank_groups
            )
        ):
            raise ProjectFolderInvalid("The chosen attempts do not share one complete Best selection.")
        frozen = subset_to_rows(subset.terms, (
            BoundRank(key=key, variant=by_rank[key].variant, row=by_rank[key].row) for key in subset.ranks
        ))
        address = AuthoredFileAddress(kind="step", id=body.step)
        authored = step.model_dump(mode="json", exclude_unset=True)
        at = ("inputs", "subject", *((str(index),) if index is not None else ()))
        file = file_value(address, authored, (*at, "where"), frozen.model_dump(mode="json", exclude_unset=True))
        if selection.checkpoint is None:
            file.patches.extend(file_value(address, authored, (*at, "checkpoint"), "last").patches)
        after = preview_plan(
            self.folders, view.settled, preview_authored_files(project, [file]), steps={(body.variant, body.step)},
        )
        selected = {
            run.key: run for run in after.runs
            if (run.key.variant, run.key.step) == (body.variant, body.step)
        }
        error = "The selected producer rows cannot preserve this Evaluate definition."
        if selected.keys() != runs.keys():
            raise ProjectFolderInvalid(error)
        for key, run in selected.items():
            binding = run.inputs["subject"]
            previous = runs[key]
            if previous.inputs["subject"].member.key not in by_rank:
                if run.request_id != previous.request_id:
                    raise ProjectFolderInvalid(error)
                continue
            member = by_rank.get(binding.member.key)
            if (
                member is None or binding.producer is None
                or (binding.producer.variant, binding.producer.row) != (member.variant, member.row)
                or not isinstance(binding.member.reference, ProductRef)
                or binding.member.reference.request_id != member.producer_request_id
                or any(
                    axis not in run.coordinates or run.coordinates[axis].value_id != coordinate.value_id
                    or not same_typed_value(run.coordinates[axis].value, coordinate.value)
                    for axis, coordinate in previous.coordinates.items()
                )
                or not same_typed_value(
                    json.loads(before.requests[previous.request_id])["spec"],
                    json.loads(after.requests[run.request_id])["spec"],
                )
            ):
                raise ProjectFolderInvalid(error)
        return StudioSubsetToRowsEdit(revision=body.revision, files=[file])

    def _evaluation_result(
        self, project_id: str, body: StudioSavedEvaluationRead,
    ) -> tuple[SettledProjectPlan, EvaluationResult]:
        key = RunKey(body.key.variant, body.key.step, body.key.row)
        settled = self.folders.read_plan(project_id, revision=body.revision, steps={(key.variant, key.step)})
        run = settled.plan.row(key)
        if not isinstance(run, PlannedRun) or run.kind != "evaluate":
            raise job_missing(body.job_id)
        return settled, self.jobs.read_saved_evaluation_result(plan=settled, run=run, job_id=body.job_id)

    def evaluation_replay(
        self, project_id: str, body: StudioSavedEvaluationReplayRequest,
    ) -> StudioTrialReplayResponse:
        settled, result = self._evaluation_result(project_id, body)
        key = RunKey(body.key.variant, body.key.step, body.key.row)
        choices = trial_set_choices(settled.plan.variant_projects[key.variant], settled.plan.run_set_fields(key))
        try:
            return result.replay(
                body.show, checkpoint=body.checkpoint, replicate=body.replicate,
                components=self.folders.registries.components, set_choices=choices or None,
                viewed=settled.plan.row(key).viewed,
            )
        except CannotRun as error:
            raise ProjectFolderInvalid(str(error)) from error
        except (OSError, ValueError, KeyError) as error:
            raise JobConflict("The retained data for the selected Evaluate trial could not be read and authenticated.") from error

    @inspect_without_recording()
    def evaluation_objective(
        self, project_id: str, body: StudioSavedEvaluationRead,
    ) -> StudioEvaluationObjectiveSeries:
        key = RunKey(body.key.variant, body.key.step, body.key.row)
        settled = self.folders.read_plan(project_id, revision=body.revision, steps={(key.variant, key.step)})
        plan = settled.plan
        run = plan.row(key)
        if not isinstance(run, PlannedRun) or run.kind != "evaluate":
            raise job_missing(body.job_id)
        try:
            result = self.jobs.read_evaluation_objective_attempt(
                project=settled.project_id, store=settled.store_path, job_id=body.job_id, request_id=run.request_id,
            )
        except Refused as refused:
            if not isinstance(refused.refusals[0], JobMissing):
                raise
            return self._retained_evaluation_objective(project_id, body)
        try:
            raw = plan.requests[run.request_id]
            _, params, subject = decode_rollout_request(run.request_id, raw)
            if not isinstance(subject, ProductRef) or not isinstance(subject.select, UpdateSeriesMember):
                raise job_missing(body.job_id)
            store = ImmutableArtifactBlobProvider(settled.store_path)
            objective = read_evaluation_objective(decode_evaluation_request(raw), store)
            if objective is None:
                train = decode_request(plan.requests[subject.request_id], plan.documents.__getitem__).spec
                if not isinstance(train, DocumentTrainingRequestSpec):
                    raise ValueError("Evaluate subject has no authored Objective.")
                objective = train.trial_documents.objective
            requested = list(subject.select.updates)
            if isinstance(result, EvaluationResult):
                series = result.objective_series(requested, objective=objective)
            else:
                series = live_objective_series(
                    store,
                    job_id=body.job_id, request_id=run.request_id,
                    producer_request=subject.request_id, params=params, requested=requested,
                    objective=objective, observation=result,
                )
            return self._name_objective_families(settled, key, subject.request_id, objective, series)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise JobConflict("The selected Evaluate objective could not be read and authenticated.") from error

    def _retained_evaluation_objective(
        self, project_id: str, body: StudioSavedEvaluationRead,
    ) -> StudioEvaluationObjectiveSeries:
        settled, result = self._evaluation_result(project_id, body)
        try:
            store = ImmutableArtifactBlobProvider(settled.store_path)
            receipts = SuccessView(store)
            ref = receipts.attempt_ref(body.job_id)
            if ref is None:
                raise job_missing(body.job_id)
            saved = receipts.read_receipt(ref)
            raw = store.get_object(saved.request.object)
            _, _, subject = decode_rollout_request(saved.request.id, raw)
            if not isinstance(subject, ProductRef) or not isinstance(subject.select, UpdateSeriesMember):
                raise job_missing(body.job_id)
            (bound,) = saved.inputs["subject"]
            producer = bound.evaluation_subject
            if producer is None or producer.producer.id != subject.request_id:
                raise ValueError("Saved Evaluate names a different Train request.")
            objective = read_evaluation_objective(decode_evaluation_request(raw), store)
            if objective is None:
                train = receipts.read_request(producer.producer).spec
                if not isinstance(train, DocumentTrainingRequestSpec):
                    raise ValueError("Evaluate subject has no authored Objective.")
                objective = train.trial_documents.objective
            series = result.objective_series(list(subject.select.updates), objective=objective)
            key = RunKey(body.key.variant, body.key.step, body.key.row)
            return self._name_objective_families(settled, key, subject.request_id, objective, series)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise JobConflict("The retained Evaluate objective could not be read and authenticated.") from error

    def _name_objective_families(
        self, settled: SettledProjectPlan, evaluate: RunKey, producer_request: RequestId,
        objective: ObjectiveDocument, series: StudioEvaluationObjectiveSeries,
    ) -> StudioEvaluationObjectiveSeries:
        """Read family labels from the selected definition without including them in the request."""
        families = {term.family for term in objective.terms if term.enabled and term.family is not None}
        if not families or not series.points:
            return series
        run = settled.plan.row(evaluate)
        if not isinstance(run, PlannedRun):
            return series
        own = "objective" in run.inputs
        owner = run
        if not own:
            binding = run.inputs.get("subject")
            if binding is None or binding.producer is None:
                return series
            owner = settled.plan.row(binding.producer)
        if not isinstance(owner, PlannedRun) or (not own and owner.request_id != producer_request):
            return series
        definition = settled.plan.selected_definitions.get(owner.key)
        if definition is None:
            selected = self.folders.read_plan(
                settled.project_id, revision=settled.revision, source_runs=(owner.key,),
                steps={(owner.key.variant, owner.key.step)},
            )
            definition = selected.plan.selected_definitions.get(owner.key)
        if definition is None:
            return series
        if own:
            authored = definition.input_documents["objective"].payload
        else:
            slots, _ = trial_document_slots(definition.payload)
            authored = slots.get("objective")
        terms = authored.get("terms") if isinstance(authored, dict) else None
        if not isinstance(terms, dict):
            return series
        names = {
            pointer((key,)): label for key in families
            if isinstance(member := terms.get(key), dict) and isinstance(label := member.get("label"), str)
        }
        return series.model_copy(update={"points": [
            point.model_copy(update={"terms": [
                term.model_copy(update={"name": names[term.path]}) if term.path in names else term
                for term in point.terms
            ]})
            for point in series.points
        ]})


def _final_metric_check(
    settled: SettledProjectPlan, history: Mapping[RunKey, TrainRowHistory], view: ResultView | None = None,
) -> Callable[[RunKey, RequestId, tuple[Expression, ...]], bool | None]:
    @cache
    def open_view() -> ResultView:
        return view or ResultView(settled.store_path)

    @cache
    def read_metrics(job_id: str, request: RequestId) -> Callable[[str], float]:
        evidence = open_view().attempt_ref(job_id)
        if evidence is None:
            raise ValueError("The Train result has no accepted Store receipt.")
        return open_view().final_train_metrics(evidence, request)

    def check(key: RunKey, request: RequestId, conditions: tuple[Expression, ...]) -> bool | None:
        producer = history.get(key)
        if producer is None or producer.status is not JobStatus.SUCCEEDED or producer.result is None:
            return None
        return metric_condition_holds(conditions, read_metrics(producer.result.job_id, request))

    return check


def _settled_metric_members[T](members: tuple[T, ...], check: Callable[[T], bool | None]) -> tuple[T, ...]:
    """Keep the candidate set until every Train has a result. Invalid metrics cannot choose a row."""
    passing = []
    for member in members:
        try:
            decision = check(member)
        except (OSError, ValueError, KeyError):
            continue
        if decision is None:
            return members
        if decision:
            passing.append(member)
    return tuple(passing)


_HELD_STATUSES = frozenset({JobStatus.FAILED, JobStatus.STOPPED, JobStatus.INTERRUPTED, JobStatus.CORRUPT})
"""How a machine's attempt that ended without success is shown while its record is held."""


@directory_operation()
def read_settled_project_plan(
    settled: SettledProjectPlan, reader: PlanJobReader, *,
    remote_attempts: Sequence[StudioActivityJob] = (),
    openings: Mapping[RunKey, ApprovedRowStatus] | None = None, reads: StoreReads | None = None,
    steps: Collection[StepAt] | None = None, checked: ProjectPlanRead | None = None,
    statuses: KeptStatuses | None = None,
) -> ProjectPlanRead:
    """Join one saved Plan to the verified Host evidence used by Studio.

    With ``steps``, reads only the requests of those steps, and adds them to ``checked``, a read of the steps they
    read, which ``settled`` also holds; without, reads every step. With ``statuses``, a request kept there is not read,
    and what is read is kept there.
    """
    assert checked is None or steps is not None
    reads = reads or reader.open_store(settled.store_path, settled.project_root, settled.plan)
    view = reads.view
    light = settled.plan.light_requests_of(steps)
    runs = settled.plan.runs_of(steps)
    requests = {run.request_id for run in runs} | {node.request_id for node in light.values()}
    addresses: dict[RequestId, set[str]] = {}
    for key, request in chain(((run.key, run.request_id) for run in runs), ((key, node.request_id) for key, node in light.items())):
        addresses.setdefault(request, set()).add(plan_attempt_key(key))
    began = statuses.begin() if statuses is not None else 0
    kept = statuses.kept(requests, addresses, view.reuse_statuses) if statuses is not None else None
    asked = kept.missing if kept is not None else frozenset(requests)
    asked_addresses = {address for request in asked for address in addresses[request]}
    jobs = reader.read_plan_attempts(
        project=settled.project_id, store=settled.store_path, requests=asked, addresses=asked_addresses,
        project_root=settled.project_root, reads=reads,
    ) if asked or kept is None else None
    if statuses is not None and jobs is not None:
        statuses.keep(began, jobs, asked, asked_addresses)
    if kept is not None:
        jobs = kept.attempts if jobs is None else kept.attempts.joined(jobs)
    assert jobs is not None
    if remote_attempts:
        by_request = dict(jobs.by_request)
        for observed in remote_attempts:
            if observed.request_id not in requests:
                continue
            if observed.status in _HELD_STATUSES and (
                current := view.authored_ref(observed.request_id)
            ) is not None and current != observed.admitted_over:
                # Held for a Resume, which an attempt that a later result here followed does not take.
                continue
            # The Store's held attempt of a Train is known here only by its publications; a machine's observation
            # also says how it ended.
            local = tuple(
                attempt for attempt in by_request.get(observed.request_id, ())
                if attempt.job_id != observed.job_id or attempt.host_job or attempt.successful_receipt is not None
            )
            if any(attempt.job_id == observed.job_id for attempt in local):
                continue
            at = next((index for index, attempt in enumerate(local) if attempt.continues == observed.job_id), len(local))
            by_request[observed.request_id] = (*local[:at], PlanJobAttempt(
                observed.job_id, observed.status, observed.phase, observed.progress, observed.reason, None,
                running_since_ms=observed.running_since_ms, continues=observed.continues, collection_progress=observed.collection_progress,
                target=observed.target, allowed_actions=tuple(observed.allowed_actions),
                guard=observed.outcome.error.guard if observed.outcome is not None and observed.outcome.error is not None else None,
                trash=observed.trash,
            ), *local[at:])
        jobs = replace(jobs, by_request=MappingProxyType(by_request))
    # As `remote_continued`: a Resume on a machine, approved or admitted there, takes the attempt it continues.
    continued = {
        *(job.continues for job in remote_attempts if not job.unpublished),
        *(row.continues for row in (openings or {}).values() if row.status != JobStatus.FAILED),
    } - {None}
    if continued:
        jobs = replace(jobs, by_request=MappingProxyType({
            request: tuple(
                replace(attempt, allowed_actions=tuple(action for action in attempt.allowed_actions if action != "resume"))
                if attempt.job_id in continued else attempt for attempt in attempts
            ) for request, attempts in jobs.by_request.items()
        }))
    if checked is not None:
        jobs = checked.jobs.joined(jobs)
    history = {**(checked.history if checked is not None else {}), **_train_history(settled, jobs, view, runs)}
    conditional = {
        run.key: binding for run in runs for binding in run.inputs.values()
        if isinstance(binding.member.reference, ConditionalProduct)
    }
    decisions: dict[RunKey, tuple[JobStatus, str]] = {}
    if conditional:
        check_metric = _final_metric_check(settled, history, view)
        for key, binding in conditional.items():
            try:
                reference = binding.member.reference
                assert isinstance(reference, ConditionalProduct) and binding.producer is not None
                if check_metric(binding.producer, reference.request_id, reference.conditions) is False:
                    decisions[key] = JobStatus.NOT_CHOSEN, METRIC_CONDITION_FALSE
            except (OSError, ValueError, KeyError) as error:
                decisions[key] = JobStatus.CANNOT_RUN, diagnostic_detail(error)
        for key in history.keys() & decisions.keys():
            status, reason = decisions[key]
            history[key] = replace(history[key], status=status, reason=reason)
    for key, opening in (openings or {}).items():
        if key in history and _within(key, steps):
            history[key] = replace(history[key], status=opening.status, reason=opening.reason)
    evaluations = dict(checked.evaluations.standings) if checked is not None else {}
    evaluation_problems = [
        problem for problem in checked.evaluation_problems if (problem.at.variant, problem.at.step) not in steps
    ] if checked is not None and steps is not None else []
    for run in runs:
        if run.kind == "evaluate":
            row, problem = _evaluation_standing(settled, run, jobs, history, view)
            if (decision := decisions.get(run.key)) is not None:
                status, reason = decision
                row = replace(row, status=status, reason=reason, can_run=False)
                if status is JobStatus.NOT_CHOSEN:
                    problem = None
            if (opening := (openings or {}).get(run.key)) is not None:
                row = replace(row, status=opening.status, reason=opening.reason)
            evaluations[run.key] = row
            if problem is not None:
                evaluation_problems.append(problem)
    light_histories = _light_histories(
        settled, jobs, history, evaluations, view, light, checked.light if checked is not None else {},
    )
    if steps is None:
        view.finish_project_read()
    current = {ref.root for request in requests if (ref := view.authored_ref(request)) is not None}
    phases.count("other receipts", len(view.decoded_receipts - current))
    phases.mark("results store", rows=len(runs) + len(light), requests=len(requests))
    return ProjectPlanRead(
        settled,
        jobs,
        MappingProxyType({
            **(checked.attempts_by_run if checked is not None else {}),
            **{run.key: attempts for run in runs if (attempts := jobs.by_request.get(run.request_id)) is not None},
        }),
        MappingProxyType(history),
        EvaluationRows(evaluations),
        tuple(evaluation_problems),
        light_histories,
        {**(checked.openings if checked is not None else {}), **{
            key: opening for key, opening in (openings or {}).items() if _within(key, steps)
        }},
        None if steps is None else frozenset(steps) | (checked.steps or frozenset() if checked is not None else frozenset()),
    )


def _dependency_state(
    plan: ProjectPlan, inputs: Mapping[RunKey | ElementKey, JobStatus],
) -> tuple[JobStatus, str] | None:
    waiting = {
        JobStatus.NOT_RUN, JobStatus.WAITING, JobStatus.QUEUED, JobStatus.STARTING,
        JobStatus.RUNNING, JobStatus.STOPPING, JobStatus.AWAITING_AUTHORIZATION, JobStatus.COLLECTING,
    }
    for states, status, message in (
        ({JobStatus.STALE}, JobStatus.STALE, "{} is out of date."),
        (waiting, JobStatus.WAITING, "Waiting for {}."),
    ):
        if (source := next((key for key, state in inputs.items() if state in states), None)) is not None:
            key = source.run if isinstance(source, ElementKey) else source
            label = plan.steps[key.variant, key.step].name
            return status, message.format(label)
    return None


def _dependency_status(
    dependency: tuple[JobStatus, str] | None, status: JobStatus, reason: str | None,
) -> tuple[JobStatus, str | None]:
    """Explain open or stale rows while preserving a current receipt's validity."""
    if dependency is not None:
        if status is JobStatus.QUEUED:
            return status, dependency[1]
        if status is JobStatus.NOT_RUN or dependency[0] is status is JobStatus.STALE:
            return dependency
    return status, reason


def _light_histories(
    settled: SettledProjectPlan, jobs: PlanJobAttempts,
    trains: Mapping[RunKey, TrainRowHistory], evaluations: Mapping[RunKey, StudioSavedEvaluationRow],
    view: ResultView, nodes: Mapping[RunKey | ElementKey, PlannedRun | PlannedElement],
    known: Mapping[RunKey | ElementKey, LightHistory],
) -> Mapping[RunKey | ElementKey, LightHistory]:
    """The histories of ``nodes`` added to ``known``, the histories of the requests they read from other steps. A
    history ``known`` holds of one of ``nodes`` is an earlier read's, which these replace."""
    histories: dict[RunKey | ElementKey, LightHistory] = {key: history for key, history in known.items() if key not in nodes}

    def visit(key: RunKey | ElementKey) -> LightHistory:
        if key in histories:
            return histories[key]
        node = nodes[key]
        row = _light_history(settled, jobs, node, view)
        if row.status in {JobStatus.NOT_RUN, JobStatus.STALE, JobStatus.QUEUED}:
            inputs: dict[RunKey | ElementKey, JobStatus] = {}
            for bindings in planned_input_groups(node).values():
                for binding in bindings:
                    if binding.terminal is not None:
                        continue
                    for source in (binding.element,) if binding.element is not None else binding.sources:
                        if source in nodes or source in known:
                            inputs[source] = visit(source).status
                        elif isinstance(source, RunKey) and (upstream := trains.get(source) or evaluations.get(source)):
                            inputs[source] = upstream.status
            status, reason = _dependency_status(_dependency_state(settled.plan, inputs), row.status, row.reason)
            row = replace(row, status=status, reason=reason)
        histories[key] = row
        return row

    for key in nodes:
        visit(key)
    return MappingProxyType(histories)


def _light_history(
    settled: SettledProjectPlan, jobs: PlanJobAttempts, node: PlannedRun | PlannedElement, view: ResultView,
) -> LightHistory:
    key = node.key
    plan = settled.plan
    attempts = jobs.by_request.get(node.request_id, ())
    current = next((attempt for attempt in reversed(attempts) if attempt.light_success is not None), None)
    addressed = jobs.by_address.get(plan_attempt_key(key), ())
    prior = next((attempt for attempt in reversed(addressed) if (
        attempt.light_success is not None and (current is None or attempt.job_id != current.job_id)
    )), None) or _superseded(view, current)
    changed = None
    if prior is not None and not attempts:
        assert prior.light_success is not None
        old = view.read_request(prior.light_success.request)
        new = decode_request(plan.requests[node.request_id], plan.documents.__getitem__)
        path, parts = authored_request_change(key, old, new)
        changed = StudioDefinitionChange(path=path, place=definition_place(
            parts, node.document_ids.get if isinstance(node, PlannedRun) else lambda _slot: None,
            element=key.name if isinstance(key, ElementKey) else None,
            element_name=node.label if isinstance(node, PlannedElement) else None,
            variation=variation_targets(new.spec.params if isinstance(new.spec, EvaluationRequestSpec) else None),
        ))
    status, reason = saved_request_status(
        attempts, success=current, changed=changed is not None,
        refused=isinstance(node, PlannedRun) and node.admission_problem is not None,
    )
    released = current is not None and _released(current, jobs, view)
    result = _light_result(settled, current, view, released=released)
    if released and isinstance(node, PlannedElement) and node.keep and status in {JobStatus.SUCCEEDED, JobStatus.STALE}:
        status, reason, result = JobStatus.NOT_RUN, None, None
    return LightHistory(
        status, reason, result, _light_result(settled, prior.read() if prior is not None else None, view), changed,
    )


def _released(attempt: PlanJobAttempt, jobs: PlanJobAttempts, view: ResultView) -> bool:
    """Whether a result's output was not kept and the Host no longer holds it."""
    assert attempt.light_success is not None
    if not any(isinstance(product, NotKeptProduct) for members in attempt.light_success.products.values() for product in members):
        return False
    ref = view.attempt_ref(attempt.job_id)
    return ref is not None and any(item.state == "not_kept" for item in read_result(view, ref, jobs.held_facts).items())


def _superseded(view: ResultView, current: PlanJobAttempt | None) -> PlanJobAttempt | None:
    """The earlier result of the same request that ``current`` supersedes, read from the receipt ``current`` names."""
    if current is None or current.light_success is None or (ref := current.light_success.supersedes) is None:
        return None
    if not view.store.holds(ref):
        return None  # A past result the Store no longer holds.
    request = current.light_success.request.id
    try:
        standing = view.standing(request, ref)
    except (KeyError, OSError, ValueError):
        return None
    if isinstance(standing, UNREAD):
        return None
    success = standing.success
    return PlanJobAttempt(
        success.attempt, JobStatus.SUCCEEDED, None, None, None, standing.receipt,
        light_success=success, provenance=standing.provenance, request_id=request, target=success.target,
    )


def _operation_values(
    dataset: Dataset, field: str, shape: tuple[int, ...], offset: int, stop: int,
) -> list[JsonValue]:
    """Read trailing-axis slices instead of expanding an entire tensor for a page."""
    if not shape:
        return [_operation_value(np.asarray(dataset.data(field)).item())]
    values = []
    while offset < stop:
        *prefix, start = map(int, np.unravel_index(offset, shape))
        count = min(shape[-1] - start, stop - offset)
        selection = (*prefix, slice(start, start + count))
        values.extend(_operation_value(value) for value in np.asarray(dataset.data(field, selection)).tolist())
        offset += count
    return values


def _operation_value(value: bool | int | float | complex) -> JsonValue:
    if isinstance(value, complex):
        return {"real": _operation_value(value.real), "imag": _operation_value(value.imag)}
    if (type(value) is int and abs(value) >= 2**53) or (type(value) is float and not isfinite(value)):
        return str(value)
    return value


def _light_products(success: Success) -> dict[str, str | None]:
    """The roles of a result that Studio reads, each with its entry file unless it is a dataset; none whose output is
    stored in a form the present code no longer reads."""
    if success.request.id.startswith(("analyze:", "synthesize:")):
        return {
            role: None for role, members in success.products.items()
            if len(members) == 1 and members[0].recorded.media_type == DATASET_MEDIA_TYPE
        }
    entries = {PLOTLY_FIGURE_ROLE: "figure.json", TABLE_ROLE: "table.json", "report": REPORT_HTML_NAME}
    return {
        role: entry for role, entry in entries.items()
        if role in success.products
        and all(retired_form(item.name, item.recorded.media_type) is None for item in success.products[role])
    }


def _drawn_from(view: SuccessView, success: Success) -> list[str]:
    """The attempts that made the data a figure was drawn from: following each bound dataset or metric history back
    through the receipts of the outputs it was derived from, the attempt of the first that was derived from none. A
    bound receipt need not be its attempt's committed one, as after a release; one the Store no longer holds names
    no attempt."""
    producers: dict[str, tuple[str, ...]] = {}

    def lineage(member: BoundMember) -> tuple[str, ...]:
        if member.selection is None or member.content.media_type not in {
            DATASET_MEDIA_TYPE, TRAIN_METRIC_HISTORY_MEDIA_TYPE,
        }:
            return ()
        ref = member.selection.receipt
        if ref.sha256 not in producers:
            if (receipt := view.held_receipt(ref)) is None:
                return ()
            sources = tuple(job for group in receipt.inputs.values() for parent in group for job in lineage(parent))
            producers[ref.sha256] = sources or (receipt.attempt,)
        return producers[ref.sha256]

    return list(dict.fromkeys(job for members in success.inputs.values() for member in members for job in lineage(member)))


def _light_result(
    settled: SettledProjectPlan, attempt: PlanJobAttempt | None, view: SuccessView, *, released: bool = False,
) -> StudioSavedLightResult | None:
    if attempt is None or attempt.light_success is None or attempt.successful_receipt is None:
        return None
    success = attempt.light_success
    project = f"/api/projects/{quote(settled.project_id, safe='')}"
    attempt_path = f"{settled.revision}/{attempt.job_id}"
    products = {
        role: f"{project}/operation-products/{attempt_path}/{quote(role, safe='')}" if entry is None
        else f"{project}/light-results/{attempt_path}/{role}/{entry}"
        for role, entry in _light_products(success).items()
    }
    return StudioSavedLightResult(
        job_id=attempt.job_id, request_id=success.request.id, revision=attempt.revision, receipt=attempt.successful_receipt,
        products=products, drawn_from=_drawn_from(view, success) if PLOTLY_FIGURE_ROLE in products else [],
        validity=attempt.validity, provenance=attempt.provenance,
        size_bytes=sum(product.recorded.size for members in success.products.values() for product in members),
        not_kept=released,
    )


def _evaluation_params(settled: SettledProjectPlan, run: PlannedRun) -> Mapping[str, object] | None:
    spec = decode_request(settled.plan.requests[run.request_id], settled.plan.documents.__getitem__).spec
    return spec.params if isinstance(spec, EvaluationRequestSpec) else None


def _named_trials(ids: Sequence[str], names: TrialNameParts) -> list[StudioTrialName]:
    labels = trial_labels(ids, names)
    return [StudioTrialName(id=id, name=labels.get(id)) for id in ids]


def step_trials(
    plan: ProjectPlan, rows: Sequence[PlannedRow], tasks: PythonTaskRegistry,
    shown: Sequence[PlannedRun] = (), jobs: PlanJobAttempts | None = None,
) -> StudioStepTrials:
    """The trials that the Tasks of a step's ``rows`` state, and those recorded by the result a window draws for each
    Evaluate run of ``shown``: its current one, else its previous one."""
    conditions = _task_conditions(plan, tasks)
    # Runs of one Task state the same object, so each distinct list is read once, however many runs state it.
    lists = {id(ids): ids for ids in (conditions(row) or () for row in rows)}
    first, *others = lists.values() or [()]
    first = tuple(first)
    common = set(first).intersection(*others)
    parts = rows[0].trial_names if rows else None
    stated = [trial for trial in _named_trials(first, parts or numbered_trial_parts(first)) if trial.id in common]
    recorded: list[list[StudioTrialName]] = []
    indices: dict[tuple[tuple[str, str | None], ...], int] = {}
    named: dict[tuple[tuple[str, ...], int | tuple[str, ...]], int] = {}
    """The index of each list of trials already named, by its ids and what named them."""
    results = {}
    for run in shown:
        assert jobs is not None
        success, previous = _evaluation_successes(run, jobs)
        if (saved := success or previous) is None:
            continue
        drawn = saved.read()
        if not isinstance(detail := drawn.evaluation_detail(), EvaluationDetail):
            continue
        source = detail.trials, id(run.trial_names) if run.trial_names else run.evaluation_trials
        if (index := named.get(source)) is None:
            trials = _named_trials(detail.trials, run.trial_names or numbered_trial_parts(run.evaluation_trials))
            index = named[source] = indices.setdefault(
                tuple((trial.id, trial.name) for trial in trials), len(recorded),
            )
            if index == len(recorded):
                recorded.append(trials)
        results[drawn.job_id] = index
    return StudioStepTrials(conditions=stated, recorded=recorded, results=results)


class _Refused(Exception):
    """The row's request cannot run, for the reason its row's Problem states."""


def _evaluation_standing(
    settled: SettledProjectPlan, run: PlannedRun, jobs: PlanJobAttempts,
    history: Mapping[RunKey, TrainRowHistory], view: ResultView,
) -> tuple[EvaluationStanding, Refusal | None]:
    """The run's row, and the Problem its saved inputs give it. The Model it reads is the plan's: the compile states
    why its request cannot run as the row's Problem, and admission decodes the request it admits."""
    row = _planned_evaluation(run)
    key = row.key
    planned = run.inputs.get("subject")
    reference = planned.member.reference if planned is not None else None
    sources = planned.sources if planned is not None and planned.terminal is None else ()
    inputs: dict[RunKey | ElementKey, JobStatus] = {source: upstream.status for source in sources if (upstream := history.get(source)) is not None}
    if is_synthesized_model_product(reference):
        for source in sources:
            if (producer := settled.plan.light_requests.get(source)) is not None:
                inputs[source] = _light_history(settled, jobs, producer, view).status
    dependency = _dependency_state(settled.plan, inputs)
    problem = None
    can_run = False
    try:
        if run.admission_problem is not None or not isinstance(reference, (ProductRef, BestRank, ContentRef)):
            raise _Refused
        subject = reference
        match subject:
            case ProductRef(request_id=request) if planned is None or planned.terminal is None:
                has_terminal = isinstance(subject.select, LastMember) and (
                    planned is not None and (train := history.get(planned.producer)) is not None
                    and train.result is not None
                )
                producers = () if has_terminal else (request,)
            case BestRank(candidates=candidates):
                producers = tuple(candidate.request_id for candidate in candidates)
            case _:
                producers = ()
        if is_synthesized_model_product(subject):
            can_run = any(
                attempt.light_success is not None or attempt.status in {
                    JobStatus.QUEUED, JobStatus.STARTING, JobStatus.RUNNING,
                }
                for attempt in jobs.by_request.get(subject.request_id, ())
            )
            if not can_run and not sources:
                raise CannotRun("/inputs/subject", "Synthesize must publish its model before Evaluate can run.")
        else:
            can_run = set(producers) <= jobs.checkpoint_producers
        if not can_run and not sources:
            raise CannotRun("/inputs/subject", EVALUATION_SUBJECT_REQUIRED)
        if can_run and isinstance(subject, ProductRef) and isinstance(subject.select, BatchSetMember):
            from feedbax.persistence.outputs import Bound, Read, Updates, resolve

            outside = tuple(sorted(set(subject.select.batches) - set(jobs.checkpoint_catalogs.get(subject.request_id, ()))))
            if outside and not all(
                isinstance(result, Bound)
                for result in resolve(Read(subject.request_id, "checkpoint", Updates(outside)), view)
            ):
                raise CannotRun("/inputs/subject/checkpoint", "admitted Train catalogue omits requested batches")
        if (
            isinstance(subject, ProductRef) and isinstance(subject.select, BatchMember) and planned is not None
            and planned.producer is not None
            and (held := jobs.finished_checkpoints.get(subject.request_id)) is not None
            and subject.select.batch not in held
        ):
            raise CannotRun(
                _subject_checkpoint_path(settled, run, planned),
                f"Update {subject.select.batch} was not saved by {planned.producer.step!r}, "
                f"which saved updates {', '.join(map(str, held)) or 'none'}.",
            )
    except _Refused:
        can_run = False
    except CannotRun as error:
        can_run = False
        problem = CannotRunRequest(detail=error.reason, at=Place(
            variant=key.variant, step=key.step, row=key.row, path=error.path,
            part=definition_place(
                path_parts(error.path), run.document_ids.get,
                variation=settled.plan.once(
                    ("evaluation_variation", run.key), lambda: variation_targets(_evaluation_params(settled, run)),
                ),
            ),
        ))
    attempts = jobs.by_request.get(run.request_id, ())
    success, previous = _evaluation_successes(run, jobs)
    retained = bool(attempts and not attempts[-1].host_job) or (success is not None and not success.host_job)
    status, reason = saved_request_status(
        attempts, success=success, refused=(problem is not None or run.admission_problem is not None) and not retained, changed=previous is not None,
    )
    if problem is None and run.admission_problem is None:
        status, reason = _dependency_status(dependency, status, reason)
    displayed_attempt = active_plan_attempt(attempts)
    if displayed_attempt is None and attempts:
        displayed_attempt = success if status is JobStatus.SUCCEEDED else attempts[-1]
    return EvaluationStanding(
        row, status, reason, can_run, success, previous, planned,
        displayed_attempt.checkpoint_attempt if row.checkpoint_series is not None and displayed_attempt else None,
        attempts[-1] if attempts else None,
    ), problem


@dataclass(frozen=True)
class EvaluationStanding:
    """What an Evaluate row's status says: its status and reason, and the attempts whose detail its row shows."""

    planned: StudioPlanEvaluationRow
    status: JobStatus
    reason: str | None
    can_run: bool
    success: PlanJobAttempt | None
    previous: PlanJobAttempt | None
    subject: PlannedInput | None
    checkpoint_attempt: StudioEvaluationCheckpointAttempt | None
    latest: PlanJobAttempt | None


def _evaluation_row(standing: EvaluationStanding) -> StudioSavedEvaluationRow:
    """The row a window map shows: its status and its results' standing. What the results recorded is their detail,
    read for the runs a window shows."""
    result = _saved_evaluation_result(success) if (success := standing.success) is not None else None
    prior = None
    if (previous := standing.previous) is not None and (read := previous.read()).successful_receipt is not None and (
        read.output_size_bytes is not None
    ):
        prior = _saved_evaluation_result(read)
    return _with_results(
        StudioSavedEvaluationRow, standing.planned, status=standing.status, reason=standing.reason,
        can_run=standing.can_run, result=result, previous=prior, checkpoint_attempt=standing.checkpoint_attempt,
        attempt=StudioRunAttempt.model_validate(standing.latest, from_attributes=True) if standing.latest is not None else None,
    )


def _row_requests(row: PlannedRun | PlannedAnalyzeRun) -> tuple[RequestId, ...]:
    """The requests whose results a run shows: its own, or its Analyze elements'."""
    if isinstance(row, PlannedRun):
        return (row.request_id,)
    return tuple(element.request_id for element in row.elements.values())


def _evaluation_run_detail(
    key: RunKey, success: PlanJobAttempt | None, previous: PlanJobAttempt | None, latest: PlanJobAttempt | None,
    subject: PlannedInput | None,
) -> StudioRunDetail:
    """The detail of a run's result and its address's previous one, each absent when it cannot be read, which the
    Store then records for the next status read; and the Best subject the run's latest attempt is bound to."""
    prior = previous.read() if previous is not None else None
    return StudioRunDetail(
        key=StudioSavedTrainKey.model_validate(key, from_attributes=True),
        result=_result_detail(success, subject) if success is not None else None,
        previous=_result_detail(prior, subject) if prior is not None and prior.successful_receipt is not None else None,
        bound_subject=_planned_bound(latest.bound(), subject) if latest is not None else None,
    )


class EvaluationRows(Mapping[RunKey, StudioSavedEvaluationRow]):
    """A read's Evaluate rows: each row's standing, and its row with its results' detail, built when a response first
    reads it."""

    def __init__(self, standings: Mapping[RunKey, EvaluationStanding]) -> None:
        self.standings = MappingProxyType(dict(standings))
        self._rows: dict[RunKey, StudioSavedEvaluationRow] = {}

    def __getitem__(self, key: RunKey) -> StudioSavedEvaluationRow:
        if (row := self._rows.get(key)) is None:
            row = self._rows.setdefault(key, _evaluation_row(self.standings[key]))
        return row

    def __iter__(self) -> Iterator[RunKey]:
        return iter(self.standings)

    def __len__(self) -> int:
        return len(self.standings)

    def detail(self, key: RunKey) -> StudioRunDetail:
        """The detail of run ``key``'s results, read now."""
        standing = self.standings[key]
        return _evaluation_run_detail(key, standing.success, standing.previous, standing.latest, standing.subject)


def _evaluation_successes(
    run: PlannedRun, jobs: PlanJobAttempts,
) -> tuple[PlanJobAttempt | None, PlanJobAttempt | None]:
    """The run's saved result, and the latest one its address holds for another request, whose result is read when a
    response shows it."""
    def latest(attempts: Sequence[PlanJobAttempt]) -> PlanJobAttempt | None:
        return next((attempt for attempt in reversed(attempts) if (
            attempt.successful_receipt is not None and attempt.output_size_bytes is not None
        )), None)

    return latest(jobs.by_request.get(run.request_id, ())), next((
        attempt for attempt in reversed(jobs.by_address.get(plan_attempt_key(run.key), ()))
        if attempt.request_id != run.request_id and attempt.shown is not None
    ), None)


def _saved_evaluation_result(attempt: PlanJobAttempt) -> StudioSavedEvaluationResult:
    assert attempt.successful_receipt is not None and attempt.output_size_bytes is not None
    return StudioSavedEvaluationResult(
        job_id=attempt.job_id, request_id=attempt.request_id, revision=attempt.revision,
        receipt=attempt.successful_receipt, size_bytes=attempt.output_size_bytes, validity=attempt.validity,
        provenance=attempt.provenance,
    )


def _result_detail(attempt: PlanJobAttempt, planned: PlannedInput | None) -> StudioEvaluationResultDetail | None:
    if not isinstance(detail := attempt.evaluation_detail(), EvaluationDetail):
        return None
    return StudioEvaluationResultDetail(
        trials=len(detail.trials), replicates=detail.replicates,
        checkpoint_source=detail.checkpoint_source or attempt.checkpoint_source,
        checkpoint_sources=list(detail.checkpoint_sources) or None,
        checkpoint_gaps=list(detail.checkpoint_gaps) if detail.checkpoint_gaps is not None else None,
        placement=detail.placement if detail.checkpoint_gaps is not None else None,
        bound_subject=_planned_bound(detail.bound_subject, planned),
        loaded_model=detail.loaded_model, origin=detail.model_origin,
    )


def _subject_checkpoint_path(settled: SettledProjectPlan, run: PlannedRun, planned: PlannedInput) -> str:
    """Where the checkpoint of the selection that chose ``planned`` is authored: its list item's, or the role's."""
    step = settled.plan.steps[run.key.variant, run.key.step]
    authored = (step.inputs if step.inputs is not None else step.authored_inputs).get("subject")
    if isinstance(authored, list) and planned.selection in authored:
        return f"/inputs/subject/{authored.index(planned.selection)}/checkpoint"
    return "/inputs/subject/checkpoint"


def _planned_bound(bound: BoundBest | None, planned: PlannedInput | None) -> StudioBoundBestSubject | None:
    """An attempt's bound rank, named by the plan: the member it fills, and the run of the candidate whose Train
    request won. None when the plan's rank lists no such candidate."""
    if bound is None or planned is None or not isinstance(rank := planned.member.reference, BestRank):
        return None
    position = next((
        i for i, candidate in enumerate(rank.candidates) if candidate.request_id == bound.producer_request_id
    ), None)
    if position is None:
        return None
    winner = planned.candidates[position]
    return StudioBoundBestSubject(
        key=planned.member.key, variant=winner.variant, row=winner.row, consumer_job_id=bound.consumer_job_id,
        producer_job_id=bound.producer_job_id, producer_request_id=bound.producer_request_id,
        completed_updates=bound.completed_updates, selection_sha256=bound.selection_sha256,
    )


def _train_history(
    settled: SettledProjectPlan, jobs: PlanJobAttempts, view: ResultView, runs: Iterable[PlannedRun] | None = None,
) -> Mapping[RunKey, TrainRowHistory]:
    """The history of each Train of ``runs``, or of the plan. A request's earlier results are read when a response
    shows the previous one."""
    def usable(attempt: PlanJobAttempt) -> bool:
        return attempt.successful_receipt is not None and (
            attempt.train_request is not None or attempt.binding_sha256 is not None
        )

    by_attempt = {
        (request, attempt.job_id): attempt
        for request, attempts in jobs.by_request.items()
        for attempt in attempts if usable(attempt)
    }
    changes: dict[tuple[str, str], StudioSavedTrainChange] = {}
    history = {}
    for run in settled.plan.runs if runs is None else runs:
        if run.kind != "train":
            continue
        attempts = jobs.by_request.get(run.request_id, ())
        results = tuple(attempt for attempt in attempts if usable(attempt) or attempt.shown is not None)
        last = next((index for index in reversed(range(len(results))) if usable(results[index].read())), None)
        success = results[last].read() if last is not None else None
        previous_of: Callable[[], StudioSavedTrainResult | None] = lambda: None
        change = None
        if last:
            def previous_of(request: RequestId = run.request_id, earlier: tuple[PlanJobAttempt, ...] = results[:last]):
                return _result(next(
                    ((request, read) for attempt in reversed(earlier) if usable(read := attempt.read())), None,
                ))
        elif (older := next((
            attempt for attempt in reversed(jobs.by_address.get(plan_attempt_key(run.key), ()))
            if attempt.request_id is not None and attempt.request_id != run.request_id
            and (attempt.request_id, attempt.job_id) in by_attempt
        ), None)) is not None:
            assert older.request_id is not None
            key = (older.job_id, run.request_id)
            if key not in changes:
                changes[key] = _definition_change(settled, run, older.request_id, older, view)
            change = changes[key]
            previous_of = lambda older=older: _result((older.request_id, older.read()))
        status, reason = saved_request_status(
            attempts, success=success, refused=run.admission_problem is not None, changed=change is not None,
        )
        history[run.key] = TrainRowHistory(
            status, reason, _result((run.request_id, success) if success is not None else None), previous_of, change,
        )
    return MappingProxyType(history)


def _result(found: tuple[str, PlanJobAttempt] | None) -> StudioSavedTrainResult | None:
    """The saved result of an attempt of a request."""
    if found is None:
        return None
    request_id, attempt = found
    assert attempt.successful_receipt is not None
    return StudioSavedTrainResult(
        request_id=request_id, job_id=attempt.job_id,
        receipt=attempt.successful_receipt, progress=attempt.progress, revision=attempt.revision,
        validity=attempt.validity, provenance=attempt.provenance,
    )


def _definition_change(
    settled: SettledProjectPlan,
    run: PlannedRun,
    previous: RequestId,
    attempt: PlanJobAttempt,
    view: ResultView,
) -> StudioSavedTrainChange:
    try:
        request = attempt.train_request
        if request is None:
            if attempt.binding_sha256 is None:
                raise ValueError("Previous Train lacks a binding digest")
            binding = read_stored_training_binding(settled.store_path, attempt.job_id, attempt.binding_sha256)
            if binding.request_id != previous:
                raise ValueError("Previous Train binding differs from its saved request")
            request = binding.request
        old = view.read_request(request)
        if old.id != previous:
            raise ValueError("Previous Train object has a different request ID")
    except (OSError, ValueError, KeyError):
        return StudioSavedTrainChange(
            path="request_id", place=StudioStepPlace(part="step"), before=previous, after=run.request_id,
        )
    new = decode_request(settled.plan.requests[run.request_id], settled.plan.documents.__getitem__)
    change = first_request_change(old, new)
    return StudioSavedTrainChange(
        path=change.path, place=definition_place(change.parts or path_parts(change.path), run.document_ids.get),
        before=change.left, after=change.right,
    )
