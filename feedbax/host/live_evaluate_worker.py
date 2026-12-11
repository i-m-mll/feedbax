"""Run the shared Evaluate scorer after a managed checkpoint is durable."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from feedbax.host.delivery import current_delivery
from feedbax.contracts.artifact_custody import ContentRetentionTarget, ContentRootRecord
from feedbax.contracts.live_evaluate import (
    LIVE_EVALUATE_POINT, FailedEvaluationPoint, LiveEvaluationPoint, ScoredEvaluationPoint, live_point_root_id,
)
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.canonical_evaluate import (
    BoundEvaluationJobInput, decode_evaluation_request, decode_rollout_request, read_evaluation_objective,
)
from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput
from feedbax.host.method_checkpoint import read_method_checkpoint
from feedbax.host.model_checkpoint import ModelRestoreTarget
from feedbax.host.evaluate_computation import EvaluationComputation, RolloutExecutables
from feedbax.host.evaluate_worker import _prepare_model_rollout, _rollouts
from feedbax.host.training_worker import _Events, _error
from feedbax.persistence.evidence import release_staged_evidence, stage_evidence
from feedbax.validity.recording import (
    execution_dependencies, inherit_execution_dependencies, nested_execution, numerical_work, record_computation,
    snapshot_execution,
)

if TYPE_CHECKING:
    from feedbax.runtime.graph import Graph
    from feedbax.contracts.trial_bindings import InputDriver
    from feedbax.application.bundle import ApplicationRegistryBundle


def live_evaluation_callback(
    launch: BoundStudioTrainingJobInput, events: _Events, *, registry: ApplicationRegistryBundle,
    source_driver: InputDriver | None = None,
) -> Callable[[PublishedTrainingCheckpoint, tuple[Graph, ...]], None] | None:
    delivery = current_delivery()
    if delivery.live_evaluate is None:
        return None
    raw = delivery.live_evaluate.path.read_bytes()
    if sha256(raw).hexdigest() != delivery.live_evaluate.sha256:
        raise ValueError("Live Evaluate assignment changed after delivery.")
    assignment = strict_json_loads(raw)
    request = BoundEvaluationJobInput.model_validate(assignment["launch"])
    store = ImmutableArtifactBlobProvider(launch.manifest_root)
    raw_request = store.get_object(request.canonical_request.request)
    _, params, subject = decode_rollout_request(request.request_id, raw_request)
    if (
        request.project_id != launch.project_id or request.manifest_root != launch.manifest_root
        or not isinstance(subject, ProductRef) or subject.request_id != launch.request_id
        or params.variation or assignment["producer_job_id"] != delivery.job_id
    ):
        raise ValueError("Live Evaluate assignment differs from its admitted Train.")
    coordinates = frozenset(assignment["updates"])
    evaluation_job_id = assignment["evaluation_job_id"]
    train_stop = delivery.stop_file
    objective_override = read_evaluation_objective(decode_evaluation_request(raw_request), store)
    evaluation_stop = Path(assignment["stop_file"])

    executables = RolloutExecutables()
    prepared = None
    dependencies = None
    kernel = None
    placement = launch.spec.trial_documents.unplaced
    source_template = None
    seed = launch.spec.seed or 0

    def score(checkpoint: PublishedTrainingCheckpoint, models: tuple[Graph, ...]) -> None:
        if checkpoint.completed_updates not in coordinates or stopped():
            return
        try:
            with nested_execution(evaluation_job_id):
                point = evaluate_point(checkpoint, models)
        except Exception as error:
            point = LiveEvaluationPoint(
                evaluation_job_id=evaluation_job_id, checkpoint=checkpoint.pointer,
                result=FailedEvaluationPoint(error=_error(error, "live_evaluate")),
            )
        if point is not None:
            events.append(LIVE_EVALUATE_POINT, point.model_dump(mode="json"), sync=True)

    def stopped() -> bool:
        return train_stop.exists() or evaluation_stop.exists()

    def evaluate_point(checkpoint, models):
        nonlocal prepared, dependencies, kernel, source_template
        with numerical_work():
            slot = read_method_checkpoint(
                checkpoint.checkpoint_root, checkpoint.pointer, components=registry.components, model_store=store,
            ).model
        if prepared is None:
            with numerical_work():
                initial = _prepare_model_rollout(
                    launch.spec.trial_documents, params, slot, checkpoint.completed_updates,
                    seed=seed, registry=registry, source_driver=source_driver,
                    objective_override=objective_override,
                )
                scoring_kernel = initial.scorer.kernel(capture_state=initial.layout.capture)
        else:
            if slot.graph != prepared.slot.graph or slot.replica_ids != prepared.slot.replica_ids:
                raise ValueError("Live Evaluate model layout changed after preparation.")
            inherit_execution_dependencies(dependencies)
            initial, scoring_kernel = prepared, kernel
        if placement is not None or source_driver is not None:
            models = tuple(graph for _, graph in initial.replicas) if initial.replicas else (initial.graph,)
            if prepared is not None:
                with numerical_work():
                    if source_driver is None:
                        models = slot.restore_all(models)
                    else:
                        if source_template is None:
                            source_template = slot.template()
                        targets = tuple(ModelRestoreTarget(initial.paired.resolution.graph, model, {}) for model in models)
                        models = slot.restore_all((source_template,) * len(models), targets=targets)
        member = initial.member.model_copy(update={
            "coordinate": checkpoint.completed_updates, "model_tree": slot.tree.descriptor.sha256,
        })
        replicas = tuple(zip(slot.replica_ids, models, strict=True))
        bound = replace(
            initial, graph=models[0], slot=slot, member=member, replicas=replicas if len(replicas) > 1 else (),
        )
        computation = EvaluationComputation()
        record_computation(computation.snapshot)
        result = _rollouts(
            bound, params, stopped, update_axis="update", computation=computation, executables=executables,
            kernel=scoring_kernel,
        )
        if result is None:
            return None
        dataset, total, member, objective = result
        if total is None or objective is None:
            raise ValueError("Live Evaluate requires objective-bearing results.")
        with store._exclusive_lock():
            states = publish_dataset(store, dataset)
            evidence = snapshot_execution(store)
            if evidence is None:
                raise ValueError("Live Evaluate completed outside managed execution.")
            scope = live_point_root_id(evaluation_job_id, checkpoint.pointer.transaction_id)
            evidence_ref = stage_evidence(store, evidence, scope=scope)
            point = LiveEvaluationPoint(
                evaluation_job_id=evaluation_job_id, checkpoint=checkpoint.pointer,
                result=ScoredEvaluationPoint(
                    states=states, member=member, objective=objective, total=total, evidence=evidence_ref,
                ),
            )
            try:
                store.register_root(ContentRootRecord(
                    root_id=point.root_id, root_kind="run",
                    targets=(ContentRetentionTarget(ref_kind="object", object=states.object_ref),),
                ))
            except Exception:
                release_staged_evidence(store, evaluation_job_id, scope=scope)
                raise
        prepared, dependencies, kernel = initial, execution_dependencies(), scoring_kernel
        return point

    return score
