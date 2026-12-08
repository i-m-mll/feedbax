"""Score resolved Evaluate trials with the ordinary paired key policy, as one mapped call per Model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax

from feedbax.contracts.live_evaluate import REPLICATE, TRIAL
from feedbax.contracts.rollout import trial_indices
from feedbax.execution.trial_execution import EvaluationTrials, evaluation_trials
from feedbax.execution.trial_places import TrialPlacePlan
from feedbax.mapped_call import Along, MappedCall, Ran, Reduction, stack
from feedbax.objectives.document import TrialValues, reduce_trials
from feedbax.tasks.document import TaskParameters
from feedbax.validity.computation import UnrecordableArguments, pytree_operands

if TYPE_CHECKING:
    from feedbax.objectives.document import ObjectiveExecutor
    from feedbax.runtime.graph import Graph
    from feedbax.execution.trial_execution import TrialEvaluation, TrialExecution

OBJECTIVE = "objective"


@dataclass(frozen=True)
class RolloutScorer:
    """One resolved cohort and Objective, independent of its attempt placement."""

    execution: TrialExecution
    objective: ObjectiveExecutor | None
    seed: int
    trials: tuple[str, ...]
    places: TrialPlacePlan = field(default_factory=TrialPlacePlan)

    def __post_init__(self) -> None:
        trial_indices(self.trials, self.execution.task.condition_ids)

    def evaluate(self, graph: Graph, *, capture_state: Callable | None = None) -> TrialEvaluation:
        from feedbax.mapped_call import prepare

        kernel = self.kernel(capture_state=capture_state)
        prepared = prepare(kernel.call((graph,)))
        ran = prepared.run(prepared.need)
        assert isinstance(ran, Ran)
        (evaluation,) = kernel.evaluations(ran, 1)
        return evaluation

    def kernel(self, *, capture_state: Callable | None) -> RolloutKernel:
        return RolloutKernel(self, capture_state)


class RolloutKernel:
    """The mapped call of one resolved scorer and raw-state layout: each trial of each of a Model's replicates, its
    trials blocked first and its replicates second, and the Objective reduced over the trials in its own call.

    A Model of one replicate maps over its trials only. The trials are carried by their keys and condition positions,
    so every block of trials runs one program.
    """

    def __init__(self, scorer: RolloutScorer, capture_state: Callable | None):
        self.scorer = scorer
        self.capture_state = capture_state
        self.key = jax.random.PRNGKey(scorer.seed)
        self._rows = evaluation_trials(scorer.execution.task, key=self.key, trial_ids=scorer.trials)

    def call(self, graphs: tuple[Graph, ...]) -> MappedCall:
        """The call over the replicates `graphs`."""
        parts = [eqx.partition((graph, self.scorer.objective, TaskParameters(), self.key), eqx.is_array) for graph in graphs]
        static = parts[0][1]
        if any(not eqx.tree_equal(other, static) for _, other in parts[1:]):
            raise ValueError("A Model's replicates differ in more than their arrays")
        replicated = len(graphs) > 1
        values = stack([dynamic for dynamic, _ in parts], REPLICATE) if replicated else parts[0][0]
        rows = EvaluationTrials(*(None if row is None else Along(row, (TRIAL,)) for row in self._rows))
        execution, objective = self.scorer.execution, self.scorer.objective
        capture_state, observed = self.capture_state, self.scorer.places.observations

        def trial(element):
            model, objective, parameters, key = eqx.combine(element["values"], static)
            evaluated = execution.evaluate_trial(
                model, objective, parameters, key=key, trial=element["trials"], capture_state=capture_state,
                observed_points=observed, progress=True,
            )
            traces = None if evaluated.values is None else evaluated.values.traces
            outputs = {"trial": evaluated.trial, "rollout": (evaluated.retained, evaluated.history, traces)}
            if evaluated.values is not None:
                outputs[OBJECTIVE] = (evaluated.values.terms, evaluated.values.reported)
            return outputs

        count = len(self.scorer.trials)
        return MappedCall(
            fn=trial, inputs={"values": values, "trials": rows},
            dimensions=(REPLICATE, TRIAL) if replicated else (TRIAL,),
            blocking=(TRIAL, REPLICATE) if replicated else (TRIAL,),
            carries={} if execution.task.reads_model else {"trial": frozenset({TRIAL})},
            reductions={} if objective is None else {OBJECTIVE: Reduction(
                OBJECTIVE, TRIAL, lambda values: reduce_trials(TrialValues(*values, None), count),
            )},
            steps=execution.task.n_steps,
        )

    def static(self, call: MappedCall) -> Any:
        """What identifies a call's arguments besides their arrays: the structure of its inputs and the dimensions
        each carries; or why they cannot be recorded."""
        leaves = jax.tree.leaves(call.inputs, is_leaf=lambda leaf: isinstance(leaf, Along))
        unwrapped = jax.tree.map(lambda leaf: leaf.array if isinstance(leaf, Along) else leaf, call.inputs,
                                 is_leaf=lambda leaf: isinstance(leaf, Along))
        try:
            metadata = pytree_operands(unwrapped)[1]
        except UnrecordableArguments as error:
            return error
        return metadata, call.dimensions, [list(leaf.dims) if isinstance(leaf, Along) else [] for leaf in leaves]

    def evaluations(self, ran: Ran, replicates: int) -> tuple[TrialEvaluation, ...]:
        """Each replicate's evaluation from a call's product."""
        outputs = ran.outputs
        retained, history, traces = outputs["rollout"]
        objective = ran.reductions.get(OBJECTIVE)
        if replicates == 1:
            return (_evaluation(objective, outputs["trial"], retained, history, traces),)
        shared = not self.scorer.execution.task.reads_model

        def replica(index):
            return jax.tree.map(lambda value: value[index], (objective, retained, history, traces))

        evaluations = []
        for index in range(replicates):
            objective_r, retained_r, history_r, traces_r = replica(index)
            trial = outputs["trial"] if shared else jax.tree.map(lambda value: value[index], outputs["trial"])
            evaluations.append(_evaluation(objective_r, trial, retained_r, history_r, traces_r))
        return tuple(evaluations)


def _evaluation(objective, trial, retained, history, traces) -> TrialEvaluation:
    from feedbax.execution.trial_execution import TrialEvaluation

    return TrialEvaluation(objective, trial, retained, history, traces)
