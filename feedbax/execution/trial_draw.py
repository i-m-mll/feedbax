"""Draw the trials of a paired Task, with the traces of an Objective's terms over them, through one traced function."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol

import jax
import jax.numpy as jnp
from pydantic_core import to_json

from feedbax._recent import Recent
from feedbax.compiler.evaluated_model import EvaluatedGraph
from feedbax.compiler.model_anchors import anchored_outputs
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.expression_values import Level, Problem, ValueBase
from feedbax.contracts.identity import content_key
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.objective_document import ObjectiveDocument
from feedbax.contracts.task_document import TaskDocument, TaskSource
from feedbax.execution.trial_execution import (
    EvaluationTrials, evaluation_trials, sample_evaluation_trial, sample_trial,
)
from feedbax.execution.trial_places import TrialPlacePlan, bind_trial_places
from feedbax.execution.trial_resolution import (
    PreviewTrialSource, ResolvedTrialExecution, TrialPair, TrialPairs, preview_trial_source, resolve_paired_execution,
)
from feedbax.objectives.document import ObjectiveExecutor, ObjectiveUse, TermTrace, compile_objective
from feedbax.runtime._graph_key_schedule import map_trial_samples, model_initialization_key, sample_training_trials
from feedbax.tasks.document import DocumentTask, TaskParameters, Trial, TrialSource
from feedbax.tasks.registry import PythonTaskRegistry

_DTYPES = {ValueBase.BOOLEAN: jnp.bool_, ValueBase.INTEGER: jnp.int32, ValueBase.REAL: jnp.float32}


class _TracedDraw(Protocol):
    def __call__(
        self, fields: Mapping[tuple[str, ...], tuple[jax.Array, ...]], key: jax.Array, model_key: jax.Array | None,
        rows: EvaluationTrials | None, *, count: int,
    ) -> tuple[Trial, Mapping[str, TermTrace]]: ...


class _ModelRefused(Exception):
    """The Model a Task reads cannot be built, for these Problems."""

    def __init__(self, problems: tuple[Problem, ...]) -> None:
        super().__init__(problems)
        self.problems = problems


@dataclass(frozen=True, eq=False)
class TrialDraw:
    """The draw of one Task's trials, traced once for every seed."""

    task: TrialSource
    places: TrialPlacePlan
    """Where the Objective's points are read in what is drawn."""
    term_problems: Mapping[str, tuple[Problem, ...]]
    """The Problems of each reported term of the Objective."""
    _traced: _TracedDraw
    fields: Mapping[tuple[str, ...], tuple[jax.Array, ...]] = field(default_factory=dict)
    """The literals of the Task's fields by address, given to each call as arguments so that an edit to a number
    changes no program. A Python Task has none."""

    def __call__(
        self, seed: int, count: int, trial_ids: tuple[str, ...] | None,
    ) -> tuple[Trial, Mapping[str, TermTrace]] | tuple[Problem, ...]:
        """``count`` trials in the order Train draws them, or the Evaluate trials ``trial_ids``, and the traces of the
        Objective's terms; or the Problems of a Model the Task reads."""
        key = jax.random.PRNGKey(seed)
        rows = None if trial_ids is None else evaluation_trials(self.task, key=key, trial_ids=trial_ids)
        model_key = model_initialization_key(seed) if self.task.reads_model else None
        try:
            return jax.device_get(self._traced(self.fields, key, model_key, rows, count=count))
        except _ModelRefused as refused:
            return refused.problems


DRAWS: Recent[tuple, TrialDraw] = Recent(64)
"""The draws made in this process, by the content each was traced from."""


@dataclass(frozen=True)
class PreparedDraw:
    """A pairing to draw trials of, and its draw."""

    source: PreviewTrialSource
    draw: TrialDraw


def prepare_trial_draw(
    model: ModelDocument, task: TaskSource, objective: ObjectiveDocument | None, components: ComponentRegistry,
    functions: FunctionRegistry, *, python_tasks: PythonTaskRegistry, input_bindings: Mapping[str, str | None],
    graph_override: EvaluatedGraph | None = None, nominal: bool = False,
) -> PreparedDraw | tuple[Problem, ...]:
    """Pair ``model`` and ``task`` once and find their draw, or make it. Pairings whose Task compiles the same for both
    Models share a draw, unless the Task reads its Model. A Python Task's own code runs each time, as in `TrialPairs`,
    so its draw is made each time."""
    source = preview_trial_source(
        model, task, components, functions, python_tasks=python_tasks, input_bindings=input_bindings,
        graph_override=graph_override, nominal=nominal, pairs=TrialPairs(),
    )
    if isinstance(source, tuple):
        return source
    anchors = (
        anchored_outputs(model, components, source.signal_scope.leaves) if source.signal_scope is not None else {}
    )

    def make() -> TrialDraw | tuple[Problem, ...]:
        execution = None
        if source.task.reads_model:
            execution = resolve_paired_execution(
                source.pairing, components, functions, objective=objective, objective_use=ObjectiveUse.PREVIEW,
                nominal=nominal,
            )
            if isinstance(execution, tuple):
                return execution
        return _trial_draw(source, execution, objective, functions, anchors, nominal=nominal)

    if not isinstance(task, TaskDocument):
        made = make()
        return made if isinstance(made, tuple) else PreparedDraw(source, made)
    compiled_task: Hashable = (
        source.pairing.paired_task if isinstance(source.pairing, TrialPair)
        else (content_key(task), model.step_seconds)
    )
    read_model = (
        components, content_key(model), None if graph_override is None else content_key(graph_override),
        to_json(dict(input_bindings)),
    ) if source.task.reads_model else None
    key = (
        compiled_task, functions, content_key(source.outputs), None if objective is None else content_key(objective),
        content_key(anchors), nominal, read_model, jax.config.jax_enable_x64,
    )
    if (draw := DRAWS.get(key)) is None:
        draw = make()
        if isinstance(draw, tuple):
            return draw
        DRAWS.put(key, draw)
    return PreparedDraw(source, draw)


def _trial_draw(
    source: PreviewTrialSource, execution: ResolvedTrialExecution | None, objective: ObjectiveDocument | None,
    functions: FunctionRegistry, anchors: Mapping, *, nominal: bool,
) -> TrialDraw:
    task = source.task
    fields = task.field_literals if isinstance(task, DocumentTask) else {}
    if objective is None:
        return TrialDraw(task, TrialPlacePlan(), {}, _traced_draw(task, execution, None, TrialPlacePlan(), {}), fields)
    problems: list[Problem] = []
    scorer = compile_objective(
        objective, (*source.outputs, *task.interface.variables, *task.interface.signals), functions, task=task,
        use=ObjectiveUse.PREVIEW, nominal=nominal, preview_problems=problems,
    )
    assert isinstance(scorer, ObjectiveExecutor)
    report_keys = scorer.report_keys
    term_problems: dict[str, tuple[Problem, ...]] = defaultdict(tuple)
    for problem in problems:
        term = str(problem.path[1])
        term_problems[report_keys.get(term, term)] += (
            problem.model_copy(update={"path": ("objective", *problem.path)}),
        )
    unobserved = {} if execution is not None else {
        output.id: jax.ShapeDtypeStruct((task.n_steps, *output.type.shape), _DTYPES[output.type.base])
        for output in scorer.names if output.level == Level.STEP and output in source.outputs
    }
    places = bind_trial_places(scorer, task, anchors, unobserved=frozenset(unobserved))
    return TrialDraw(
        task, places, dict(term_problems), _traced_draw(task, execution, scorer, places, unobserved), fields,
    )


def _traced_draw(
    task: TrialSource, execution: ResolvedTrialExecution | None, scorer: ObjectiveExecutor | None,
    places: TrialPlacePlan, unobserved: Mapping[str, jax.ShapeDtypeStruct],
) -> _TracedDraw:
    """``unobserved`` are the Model outputs the Objective reads that no rollout gives; its measures of them are not
    drawn."""

    @partial(jax.jit, static_argnames="count")
    def draw_trials(fields, key, model_key, rows, *, count):
        parameters = TaskParameters(fields=fields)
        if rows is None:
            samples, keys = sample_training_trials(
                lambda sample: (sample_trial(task, parameters, key, sample), sample), key, count,
            )
        else:
            keys = rows.key
            samples = map_trial_samples(lambda row: sample_evaluation_trial(task, parameters, key, row), rows, keys)
        if execution is not None:
            prepared = execution.realize(initialization_key=model_key)
            if isinstance(prepared, tuple):
                raise _ModelRefused(prepared)
            retained, _, samples = prepared.execution.execute_batch(prepared.executable.graph, samples, keys)
        else:
            retained = {id: jnp.zeros((count, *value.shape), value.dtype) for id, value in unobserved.items()}
        if scorer is None:
            return samples, {}
        return samples, map_trial_samples(
            lambda item: scorer.trial_terms(
                item[2], item[0], key, item[1], unobserved=frozenset(unobserved), observed_points=places.observations,
            ),
            (samples, keys, retained), keys,
        )

    return draw_trials
