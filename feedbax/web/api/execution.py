"""Preview authored trials from the same source used by the rollout."""

from __future__ import annotations

from collections.abc import Sequence
from operator import itemgetter

import jax
from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field, model_validator

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_values import Problem, ProblemCode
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
from feedbax.execution.trial_draw import prepare_trial_draw
from feedbax.execution.trial_places import project_term_places
from feedbax.execution.trial_record import SetChoices, aggregate_trials, shared_trial_records, trial_record, trial_weight_values
from feedbax.tasks.document import Trial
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
    prepared = prepare_trial_draw(
        payload.model, selected, payload.objective, bundle.components, bundle.expression_functions,
        python_tasks=bundle.python_tasks, input_bindings=payload.input_bindings,
        graph_override=graph_override, nominal=payload.nominal,
    )
    if isinstance(prepared, tuple):
        return unavailable(*prepared)
    draw, document = prepared.draw, prepared.source.document
    task, places = draw.task, draw.places
    if payload.nominal or payload.evaluation_trials is None:
        trial_ids = None
        ids = ("nominal",) if payload.nominal else tuple(f"trial:{index}" for index in range(count))
    else:
        ids = trial_ids = tuple(payload.evaluation_trials)
        try:
            trial_indices(ids, task.condition_ids)
        except ValueError as error:
            return unavailable(Problem(
                code=ProblemCode.STRUCTURE, path=("evaluation_trials",), reason=str(error),
            ))
    drawing = draw(seed, count, trial_ids)
    if not isinstance(drawing[0], Trial):
        return unavailable(*drawing)
    samples, term_traces = drawing

    def term_record(name, trace, index):
        relations, lone = project_term_places(
            places.terms.get(name),
            lambda slot: jax.tree.map(itemgetter(index), trace.points[slot]) if trace.points else None,
        )
        return TrialTerm(
            steps=trace.steps[index].tolist(), covered=bool(trace.covered[index]),
            problems=list(draw.term_problems.get(name, ())),
            weights=trial_weight_values(trace.weight.value[index], trace.weight.defined[index])
            if trace.weight is not None and not aggregate else None,
            relations=relations, places=lone,
        )

    trials = [
        trial_record(
            jax.tree.map(itemgetter(index), samples),
            id=id, epoch_ids=task.epochs,
            terms={name: term_record(name, trace, index) for name, trace in term_traces.items()},
            document=document, set_choices=set_choices,
        )
        for index, id in enumerate(ids)
    ]
    drawn = aggregate_trials(trials, task.n_steps) if aggregate else shared_trial_records(trials)
    return TaskTrialSampleResponse(task=task_id, seed=seed, count=count, n_steps=task.n_steps, drawn=drawn)
