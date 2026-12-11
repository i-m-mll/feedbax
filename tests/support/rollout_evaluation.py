"""Evaluate a resolved cohort in-process, through the same mapped call a Host runs."""

from __future__ import annotations

from collections.abc import Callable

from feedbax.host.rollout_scoring import RolloutScorer
from feedbax.mapped_call import Ran, prepare


def evaluate(scorer: RolloutScorer, graph, *, capture_state: Callable | None = None):
    kernel = scorer.kernel(capture_state=capture_state)
    prepared = prepare(kernel.call((graph,)))
    ran = prepared.run(prepared.need)
    assert isinstance(ran, Ran)
    (evaluation,) = kernel.evaluations(ran, 1)
    return evaluation


def evaluate_trials(
    execution, objective, graph, *, seed: int, trial_ids: tuple[str, ...], capture_state: Callable | None = None,
):
    """The trials `trial_ids` of `execution` under the key of `seed`, with the Objective reduced over them."""
    return evaluate(RolloutScorer(execution, objective, seed, trial_ids), graph, capture_state=capture_state)
