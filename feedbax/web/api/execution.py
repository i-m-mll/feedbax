"""Preview authored trials from the same source used by the rollout."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from operator import itemgetter

import jax
import jax.numpy as jnp
from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field, model_validator

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.contracts.base import StrictModel
from feedbax.compiler.model_anchors import anchored_outputs
from feedbax.contracts.expression_values import Level, Problem, ProblemCode, ValueBase
from feedbax.compiler.evaluated_model import EvaluatedGraph
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.objective_document import ObjectiveDocument
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.rollout import trial_indices
from feedbax.contracts.studio_refinements import validate_cross_field_refinements
from feedbax.contracts.task_document import PythonTaskSelection, TaskDocument
from feedbax.contracts.trial_record import TrialDisplay, TrialTerm, TrialUnavailable
from feedbax.execution.trial_execution import sample_evaluation_trials, sample_trial
from feedbax.execution.trial_places import TrialPlacePlan, bind_trial_places, project_term_places
from feedbax.execution.trial_record import SetChoices, aggregate_trials, shared_trial_records, trial_record, trial_weight_values
from feedbax.execution.trial_resolution import preview_trial_source, resolve_trial_execution
from feedbax.objectives.document import ObjectiveExecutor, ObjectiveUse, compile_objective
from feedbax.runtime._graph_key_schedule import map_trial_samples, model_initialization_key, sample_training_trials
from feedbax.tasks.document import PendingTrial, TaskParameters
from feedbax.web.reads import StudioRoute, read

router = APIRouter(route_class=StudioRoute)


class _TrialSampleOptions(StrictModel):
    evaluation_trials: list[str] | None = Field(default=None, min_length=1)
    """Evaluate trial IDs to preview with the same seed schedule as the run."""
    nominal: bool = False
    """Preview one representative Task trial independently of the sampler seed."""
    seed: int = 0
    count: int = Field(default=8, ge=1)
    """How many trials to draw; Studio offers up to the step's batch size."""
    aggregate: bool = False
    """Whether to return the trials' aggregate instead of the trials."""

class StudioRunTaskTrialSampleRequest(_TrialSampleOptions):
    """Draw trials from the selected Train or Evaluate pairing at a saved revision."""

    project_id: ProjectName
    revision: Sha256
    run: StudioSavedTrainKey


class TaskTrialSampleRequest(_TrialSampleOptions):
    """Draw trials from standalone documents."""

    model: ModelDocument | None = None
    task: TaskDocument | None = None
    python_task: PythonTaskSelection | None = None
    input_bindings: dict[str, str | None] = Field(default_factory=dict)
    objective: ObjectiveDocument | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_model_without_period(cls, value):
        if isinstance(value, dict) and isinstance(model := value.get("model"), dict):
            if model.get("step_seconds") is None:
                return value | {"model": None}
        return value

    @model_validator(mode="after")
    def _one_task(self):
        validate_cross_field_refinements("TaskTrialSampleRequest", self)
        return self


class TaskTrialSampleResponse(BaseModel):
    schema_version: str = "feedbax.execution.sampled_task_trials.v4"
    task: str
    seed: int
    count: int
    n_steps: int | None
    drawn: TrialDisplay


_DTYPES = {ValueBase.BOOLEAN: jnp.bool_, ValueBase.INTEGER: jnp.int32, ValueBase.REAL: jnp.float32}


@router.post("/task-trials/sample", response_model=TaskTrialSampleResponse)
@read
def sample_task_trials(
    payload: TaskTrialSampleRequest | StudioRunTaskTrialSampleRequest,
    request: Request,
    response: Response,
) -> TaskTrialSampleResponse:
    bundle = request.app.state.bootstrap_state.bundle
    if isinstance(payload, TaskTrialSampleRequest):
        return _sample_trials(payload, bundle)

    from feedbax.planner.project_plan import RunKey
    from feedbax.web.api.projects import _project_response
    from feedbax.web.services.trial_authoring import read_run_set_choices, read_run_trial_sample

    def sample_selected() -> TaskTrialSampleResponse:
        key = RunKey(payload.run.variant, payload.run.step, payload.run.row)
        documents, graph = read_run_trial_sample(
            request.app.state.project_folders, payload.project_id, payload.revision, key, bundle,
        )
        selected = documents.task_source
        standalone = TaskTrialSampleRequest(
            model=documents.model,
            task=selected if isinstance(selected, TaskDocument) else None,
            python_task=selected if isinstance(selected, PythonTaskSelection) else None,
            input_bindings=documents.input_bindings, objective=documents.objective,
            evaluation_trials=payload.evaluation_trials, nominal=payload.nominal,
            seed=payload.seed, count=payload.count, aggregate=payload.aggregate,
        )
        choices = read_run_set_choices(request.app.state.project_folders, payload.project_id, payload.revision, key)
        return _sample_trials(standalone, bundle, graph_override=graph, set_choices=choices or None)

    return _project_response(response, sample_selected)


def _sample_trials(
    payload: TaskTrialSampleRequest, bundle: ApplicationRegistryBundle, *, graph_override: EvaluatedGraph | None = None,
    set_choices: Sequence[SetChoices] | None = None,
) -> TaskTrialSampleResponse:
    selected = payload.task if payload.task is not None else payload.python_task
    assert selected is not None
    task_id = selected.id if isinstance(selected, TaskDocument) else selected.type
    count = 1 if payload.nominal else (
        len(payload.evaluation_trials) if payload.evaluation_trials is not None else payload.count
    )
    seed = 0 if payload.nominal else payload.seed
    aggregate = payload.aggregate and not payload.nominal

    def unavailable(*problems: Problem):
        return TaskTrialSampleResponse(
            task=task_id, seed=seed, count=count, n_steps=None,
            drawn=TrialUnavailable(kind="problems", problems=list(problems)),
        )

    if payload.model is None:
        return unavailable(Problem(
            code=ProblemCode.STRUCTURE, path=("model", "step_seconds"),
            reason="A Model step length is needed to draw a trial.",
        ))
    preview = preview_trial_source(
        payload.model, selected, bundle.components, bundle.expression_functions,
        python_tasks=bundle.python_tasks, input_bindings=payload.input_bindings,
        graph_override=graph_override, nominal=payload.nominal,
    )
    if isinstance(preview, tuple):
        return unavailable(*preview)
    task = preview.task
    executable = None
    if task.reads_model:
        resolved = resolve_trial_execution(
            payload.model, selected, bundle.components, bundle.expression_functions,
            python_tasks=bundle.python_tasks, input_bindings=payload.input_bindings,
            objective=payload.objective, objective_use=ObjectiveUse.PREVIEW,
            graph_override=graph_override, nominal=payload.nominal,
        )
        if isinstance(resolved, tuple):
            return unavailable(*resolved)
        executable = resolved.realize(initialization_key=model_initialization_key(seed))
        if isinstance(executable, tuple):
            return unavailable(*executable)
        task = executable.execution.task

    key = jax.random.PRNGKey(seed)
    parameters = TaskParameters()
    if payload.nominal or payload.evaluation_trials is None:
        ids = ("nominal",) if payload.nominal else tuple(f"trial:{index}" for index in range(count))
        samples, keys = sample_training_trials(
            lambda sample: (sample_trial(task, parameters, key, sample), sample), key, count,
        )
    else:
        ids = tuple(payload.evaluation_trials)
        try:
            trial_indices(ids, task.condition_ids)
        except ValueError as error:
            return unavailable(Problem(
                code=ProblemCode.STRUCTURE, path=("evaluation_trials",), reason=str(error),
            ))
        samples, keys = sample_evaluation_trials(task, parameters, key=key, trial_ids=ids)

    retained = None
    if isinstance(samples, PendingTrial):
        assert executable is not None
        retained, _, samples = executable.execution.execute_batch(executable.executable.graph, samples, keys)

    term_traces = {}
    places = TrialPlacePlan()
    term_problems: dict[str, list[Problem]] = defaultdict(list)
    if payload.objective is not None:
        preview_problems: list[Problem] = []
        scorer = compile_objective(
            payload.objective, (*preview.outputs, *task.interface.variables, *task.interface.signals),
            bundle.expression_functions, task=task, use=ObjectiveUse.PREVIEW, nominal=payload.nominal,
            preview_problems=preview_problems,
        )
        assert isinstance(scorer, ObjectiveExecutor)
        report_keys = scorer.report_keys
        for problem in preview_problems:
            term_id = str(problem.path[1])
            term_problems[report_keys.get(term_id, term_id)].append(
                problem.model_copy(update={"path": ("objective", *problem.path)}),
            )
        outputs = {
            output.id: jnp.zeros((task.n_steps, *output.type.shape), _DTYPES[output.type.base])
            for output in scorer.names
            if output.level == Level.STEP and output in preview.outputs
        }
        anchors = (
            anchored_outputs(payload.model, bundle.components, preview.signal_scope.leaves)
            if preview.signal_scope is not None else {}
        )
        unobserved = frozenset(outputs) if retained is None else frozenset()
        if retained is None:
            retained = jax.tree.map(lambda value: jnp.broadcast_to(value, (count, *value.shape)), outputs)
        places = bind_trial_places(scorer, task, anchors, unobserved=unobserved)
        term_traces = map_trial_samples(
            lambda item: scorer.trial_terms(
                item[2], item[0], key, item[1], unobserved=unobserved, observed_points=places.observations,
            ),
            (samples, keys, retained), keys,
        )

    samples, term_traces = jax.device_get((samples, term_traces))

    def term_record(name, trace, index):
        relations, lone = project_term_places(
            places.terms.get(name),
            lambda slot: jax.tree.map(itemgetter(index), trace.points[slot]) if trace.points else None,
        )
        return TrialTerm(
            steps=trace.steps[index].tolist(), covered=bool(trace.covered[index]),
            problems=term_problems.get(name, []),
            weights=trial_weight_values(trace.weight.value[index], trace.weight.defined[index])
            if trace.weight is not None and not aggregate else None,
            relations=relations, places=lone,
        )

    trials = [
        trial_record(
            jax.tree.map(itemgetter(index), samples),
            id=id, epoch_ids=task.epochs,
            terms={name: term_record(name, trace, index) for name, trace in term_traces.items()},
            document=preview.document, set_choices=set_choices,
        )
        for index, id in enumerate(ids)
    ]
    drawn = aggregate_trials(trials, task.n_steps) if aggregate else shared_trial_records(trials)
    return TaskTrialSampleResponse(task=task_id, seed=seed, count=count, n_steps=task.n_steps, drawn=drawn)
