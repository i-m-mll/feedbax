"""Keep a scored checkpoint and its exact worker evidence together."""

from __future__ import annotations

from typing import TYPE_CHECKING

from feedbax.contracts.effective_success import read_success_object
from feedbax.contracts.live_evaluate import (
    LiveEvaluationPoint, ScoredEvaluationPoint, require_evaluation_coverage,
)
from feedbax.persistence.evidence import (
    StagedEvidenceMissing, read_execution_evidence, read_result_evidence, read_staged_evidence, staged_outputs,
)

if TYPE_CHECKING:
    from feedbax.contracts.code_validity import ReceiptEvidence
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


def read_live_evaluation_evidence(store: ImmutableArtifactBlobProvider, point: LiveEvaluationPoint) -> ReceiptEvidence:
    """The evidence of a scored point, while its staged ref names its states and evidence, or once the Evaluate's
    receipt has adopted it."""
    result = point.result
    if not isinstance(result, ScoredEvaluationPoint):
        raise ValueError("Failed Evaluate point has no result evidence")
    try:
        with store._exclusive_lock():
            if result.states.object_ref not in staged_outputs(store, point.scope):
                raise ValueError("Live Evaluate point lacks its exact staged states")
            evidence = read_staged_evidence(store, point.evaluation_job_id, result.evidence, scope=point.scope)
    except StagedEvidenceMissing:
        from feedbax.persistence.effective_success import SuccessView

        ref = SuccessView(store).attempt_ref(point.evaluation_job_id)
        if ref is None:
            raise
        success = read_success_object(ref, store.get_object)
        retained = read_result_evidence(store, success)
        if success.attempt != point.evaluation_job_id or retained is None or (
            result.evidence not in retained.trace.prefixes
        ):
            raise
        evidence = read_execution_evidence(store, result.evidence)
    covered = ((result.member.coordinate, len(result.member.replica_ids) or 1, len(result.member.trials)),)
    if evidence.attempt != point.evaluation_job_id or result.member.coordinate != point.checkpoint.completed_updates:
        raise ValueError("Live Evaluate evidence differs from its scored checkpoint and replica slots")
    require_evaluation_coverage(evidence.trace.computation or evidence.trace.computation_unavailable, covered)
    return evidence
