"""Rank a Best selection's candidate Train requests by a final metric of their receipts in the Store."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from feedbax.contracts.effective_success import TerminalTrainSubject
from feedbax.contracts.refusal import ProducerHasNoResult, Refusal, UpdateNotSaved
from feedbax.contracts.request_refs import BestRank, RequestId
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import HostFacts, Last, Pending, Read, can_still_publish, checkpoint_pin, resolve
from feedbax.persistence.train_metrics import final_metric_score


@dataclass(frozen=True)
class Ranked:
    """Every candidate's terminal Model and score, in the rule's order, and the winner's position."""

    rule: BestRank
    candidates: tuple[tuple[TerminalTrainSubject, float], ...]
    winner: int

    def binding(self) -> dict:
        """The binding of the ranked Evaluate's edge: the winner as a ``Last`` read binds it, with the evidence."""
        return {
            "terminal": self.candidates[self.winner][0].model_dump(mode="json"),
            "best_rank": {
                "key": self.rule.key, "rank": self.rule.rank, "candidates": [
                    {"terminal": pin.model_dump(mode="json"), "score": score} for pin, score in self.candidates
                ],
            },
        }


@dataclass(frozen=True)
class Waiting:
    jobs: tuple[str, ...]
    """The jobs that will still publish a candidate's terminal Model."""


def rank_best(
    rule: BestRank, view: SuccessView, facts: Callable[[RequestId], HostFacts],
) -> Ranked | Waiting | Refusal:
    """Resolve each candidate with ``Last`` and rank them; or the jobs still to come; or the first refusal. Raises
    ``MetricUnavailable`` when a candidate has no finite value of the metric, and ``ValueError`` for a receipt
    that does not verify."""
    pins: list[TerminalTrainSubject] = []
    waiting: list[str] = []
    for candidate in rule.candidates:
        read = Read(candidate.reference.request_id, "checkpoint", Last())
        host = facts(read.producer)
        results = resolve(read, view, host)
        pin = checkpoint_pin(read, results, view)
        match pin:
            case TerminalTrainSubject():
                pins.append(pin)
            case Pending():
                waiting.append(pin.job)
            case UpdateNotSaved() | ProducerHasNoResult() if can_still_publish(read, results, view, host):
                waiting.append(host.jobs[read.producer].id if read.producer in host.jobs else host.attempts[read.producer])
            case Refusal():
                return pin
    if waiting:
        return Waiting(tuple(waiting))
    scores = [
        final_metric_score(view.store, view.read_receipt(pin.receipt), candidate.reference.request_id, rule.metric)
        for pin, candidate in zip(pins, rule.candidates, strict=True)
    ]
    return Ranked(rule, tuple(zip(pins, scores, strict=True)), rule.winner(scores))
