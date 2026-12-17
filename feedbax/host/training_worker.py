"""Host entry point for one Studio training attempt."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
import json
import os
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from feedbax._secure_fs import directory_operation
from feedbax.host import frames, memory, progress
from feedbax.host.delivery import current_delivery

if TYPE_CHECKING:
    from feedbax.contracts.job_inputs import JobInputs
    from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.contracts.method_checkpoint import MethodCheckpointClock
    from feedbax.contracts.train_guard import GuardViolation
    from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
    from feedbax.runtime.graph import Graph
    from feedbax.execution.trial_execution import TrialExecution
    from feedbax.contracts.operation import DatasetPort
    from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput, ResolvedTrainBinding, VerifiedTrainBinding
    from feedbax.training.method_runtime import TrainingLoop
    from feedbax.training.methods import TrainingState
    from feedbax.host.model_checkpoint import SemanticModelWriter
    from feedbax.training.train_driver import TrainSchedule
    from feedbax.persistence.train_metrics import MetricArrays
    from feedbax.dataset import Dataset


_warm_registries: ApplicationRegistryBundle | None = None


def prewarm() -> None:
    """Discover installed declarations before accepting a delivery."""
    global _warm_registries

    from feedbax.application.composition import load_application

    _warm_registries = load_application().bundle


@dataclass(frozen=True)
class _Result:
    outcome: Literal["succeeded", "stopped", "failed"]
    error: Mapping[str, str] | None = None
    completion: Mapping[str, Any] | None = None
    store_publication_error: Mapping[str, str] | None = None
    published: Mapping[str, Any] | None = None
    """What the result states of the receipt the worker wrote (`feedbax.host.publication.published`)."""


@dataclass
class _MetricReduction:
    count: int
    mean: float
    min: float
    max: float
    last: float

    def add(self, value: float) -> None:
        self.count += 1
        self.mean += (value - self.mean) / self.count
        self.min = min(self.min, value)
        self.max = max(self.max, value)
        self.last = value


def _accumulate_metric(reduction: Any, value: Any) -> Any:
    if isinstance(value, list):
        if reduction is None:
            reduction = [None] * len(value)
        for index, item in enumerate(value):
            reduction[index] = _accumulate_metric(reduction[index], item)
    elif type(value) in (int, float) and isfinite(value):
        if reduction is None:
            return _MetricReduction(1, value, value, value, value)
        reduction.add(value)
    return reduction


def _serialize_reduction(reduction: Any) -> Any:
    """A scalar's reduction, or a vector's per element in row-major order; none where no value was finite."""
    if isinstance(reduction, list):
        return [_scalar_reduction(item) for item in _elements(reduction)]
    return _scalar_reduction(reduction)


def _elements(reduction: list[Any]) -> Iterator[Any]:
    for item in reduction:
        if isinstance(item, list):
            yield from _elements(item)
        else:
            yield item


def _scalar_reduction(reduction: Any) -> dict[str, Any] | None:
    return asdict(reduction) if isinstance(reduction, _MetricReduction) else None


class _Events:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.perf_counter()
        self.current_phase = "importing"
        self.completed_updates = 0
        self.checkpoint: PublishedTrainingCheckpoint | None = None
        self.store: ImmutableArtifactBlobProvider | None = None
        """The Store of the delivery's Train, once it is known."""

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def append(self, kind: str, data: Mapping[str, Any], *, sync: bool = False) -> None:
        line = (json.dumps({"kind": kind, "data": data}, allow_nan=False) + "\n").encode()
        with self.path.open("ab", buffering=0) as stream:
            if stream.write(line) != len(line):
                raise OSError(f"incomplete host event write: {kind}")
            if sync:
                os.fsync(stream.fileno())

    def phase(self, phase: str) -> None:
        self.current_phase = phase
        progress.phase(phase)

    def result(self, result: _Result) -> int:
        data: dict[str, Any] = {
            "outcome": result.outcome,
            "completed_updates": self.completed_updates,
            "elapsed_seconds": self.elapsed(),
        }
        if self.checkpoint is not None and result.completion is None:
            data["checkpoint"] = self.checkpoint.model_dump(mode="json")
        if result.error is not None:
            data["error"] = result.error
        if result.completion is not None:
            data["completion"] = result.completion
        if result.store_publication_error is not None:
            data["store_publication_error"] = result.store_publication_error
        if result.published is not None:
            data |= result.published
        self.append("result", data, sync=True)
        return int(result.outcome == "failed")


class _FrameRollout:
    """The compiled rollout of one sampled trial that a running Train publishes as its frame."""

    def __init__(self, execution, observation_key) -> None:
        import equinox as eqx

        from feedbax.execution.trial_execution import sample_trial
        from feedbax.runtime._graph_key_schedule import derive_key
        from feedbax.tasks.document import TaskParameters

        def rollout(model, completed):
            key = derive_key(observation_key, "trajectory", index=completed)
            return execution.rollout(model, sample_trial(execution.task, TaskParameters(), key, key), key)[0]

        self._rollout = eqx.filter_jit(rollout)
        self._compiled = None

    def _compile(self, model):
        import jax.numpy as jnp

        if self._compiled is None:
            self._compiled = self._rollout.lower(model, jnp.uint32(0)).compile()
        return self._compiled

    def bytes(self, model) -> int:
        """The bytes the rollout adds when it runs, beside the Model the process holds."""
        return memory.compiled_bytes(self._compile(model).compiled, arguments=False)

    def __call__(self, model, completed: int):
        import jax.numpy as jnp

        return self._compile(model)(model, jnp.uint32(completed))


class GuardViolated(Exception):
    """A Train's metrics did not meet one of its step's guards."""

    def __init__(self, violation: GuardViolation) -> None:
        from feedbax.contracts.train_guard import violation_sentence

        super().__init__(violation_sentence(violation))
        self.violation = violation


class MemoryRefused(Exception):
    """The Train's update program needs more memory than runs may use."""

    def __init__(self, refused: memory.Refused) -> None:
        from feedbax.contracts.jobs import MemoryExceedsBudget

        self.refusal = MemoryExceedsBudget(needed=refused.needed, budget=refused.budget)
        super().__init__(self.refusal.text())


def _claim_memory(
    loop: TrainingLoop, state: TrainingState, schedule: TrainSchedule, frame: Callable[[], int],
) -> int | None:
    """Claim the bytes of the largest program the Train runs, and return them: its first update block, its minibatch
    whole (the blocks after it differ only in how many updates' metrics they return), or its frame rollout, whose
    bytes `frame` gives. None when there is no block to run."""
    from feedbax.validity.recording import numerical_work

    first = next(schedule.blocks(), None)
    if first is None:
        return None
    with numerical_work():
        need = max(loop.block_bytes(state, completed=first.completed, count=first.count), frame())
    granted = memory.claim(need, need, stopped=lambda: False)
    if isinstance(granted, memory.Refused):
        raise MemoryRefused(granted)
    return need


def _states_its_sentence(exc: Exception) -> bool:
    """Whether ``exc`` is a ``ValueError`` raised with a sentence of Feedbax's own, not a validator's or a library's:
    its type is Feedbax's, or a ``raise`` statement of Feedbax's code raised it. A library raises plain ``ValueError``
    too, from its own frame or, in compiled code, from the frame of the Feedbax line that called it."""
    import linecache

    from pydantic import ValidationError

    if not isinstance(exc, ValueError) or isinstance(exc, ValidationError):
        return False
    if type(exc).__module__.startswith("feedbax."):
        return True
    frame = exc.__traceback__
    if frame is None:
        return False
    while frame.tb_next is not None:
        frame = frame.tb_next
    return str(frame.tb_frame.f_globals.get("__name__", "")).startswith("feedbax.") and linecache.getline(
        frame.tb_frame.f_code.co_filename, frame.tb_lineno,
    ).lstrip().startswith("raise ")


def _error(exc: Exception, phase: str) -> dict:
    """The job's failure for ``exc``: its declared refusal, or a defect logged with its traceback in the job's log."""
    from feedbax.contracts.jobs import (
        PHASE_REFUSALS, GuardViolated as GuardNotMet, InputDamaged, NumericalFailure, PublicationFailed, job_defect,
    )
    from feedbax.contracts.refusal import Refused
    from feedbax.persistence.completion import CompletionFileError, refused_error
    from feedbax.persistence.store_damage import Unreadable

    if isinstance(exc, MemoryRefused):
        return exc.refusal.model_dump(mode="json")
    if isinstance(exc, Refused | Unreadable):
        return refused_error(exc)
    if isinstance(exc, GuardViolated):
        return GuardNotMet(guard=exc.violation).model_dump(mode="json", by_alias=True)
    if isinstance(exc, CompletionFileError):
        refusal = InputDamaged()
    elif isinstance(exc, FloatingPointError):
        refusal = NumericalFailure()
    elif isinstance(exc, OSError) and phase in {"binding", "running", "finalizing"}:
        refusal = PublicationFailed()
    elif _states_its_sentence(exc) and phase in PHASE_REFUSALS:
        refusal = PHASE_REFUSALS[phase](detail=str(exc))
    else:
        return job_defect(exc, f"phase {phase}")
    traceback.print_exception(exc)
    return refusal.model_dump(mode="json")


@directory_operation()
def main(argv: Sequence[str]) -> int:
    """Run one accepted delivery. The launcher owns the terminal event."""
    delivery = current_delivery()
    events = _Events(delivery.event_log)
    try:
        if argv:
            events.current_phase = "binding"
            raise ValueError("Studio training accepts its request from the host input document")
        if _warm_registries is None:
            events.phase("importing")
        with ExitStack() as recovery_views:
            result = _run(
                events,
                job_id=delivery.job_id,
                input_path=delivery.input,
                stop_file=delivery.stop_file,
                recovery_views=recovery_views,
            )
    except Exception as exc:
        result = _Result("failed", error=_error(exc, events.current_phase))
    if events.store is not None:
        try:
            _settle(events.store, delivery.job_id, succeeded=result.outcome == "succeeded")
        except Exception as exc:
            result = _Result("failed", error=_error(exc, "finalizing"))
    return events.result(result)


def _settle(store: ImmutableArtifactBlobProvider, job_id: str, *, succeeded: bool) -> None:
    """Leave the Store as the attempt's end does: what it staged released, and unless it succeeded its newest
    publication held as its request's progress, which a Resume on another Host reads."""
    from feedbax.persistence.evidence import release_job_staging
    from feedbax.persistence.train_job import hold_train_job, read_named_train_job

    release_job_staging(store, job_id)
    if not succeeded and (job := read_named_train_job(store, job_id)) is not None:
        hold_train_job(store, job)


@dataclass(frozen=True)
class _PreparedTrain:
    state: TrainingState
    schedule: TrainSchedule
    clock: MethodCheckpointClock
    loop: TrainingLoop
    execution: TrialExecution
    model_writer: SemanticModelWriter
    templates: tuple[Graph, ...]
    starting_validity: ContentTreeRef | None
    starting_metrics: ContentObjectRef | None
    initialized_fresh: tuple[str, ...] = ()


def bind_train_datasets(
    launch: ResolvedTrainBinding, views: ExitStack, *, ports: Mapping[str, DatasetPort],
) -> dict[str, Dataset]:
    """Open the Dataset each declared role reads, from the producer receipts the Host delivered."""
    from feedbax.analysis.operation_inputs import verify_dataset
    from feedbax.dataset import Dataset
    from feedbax.dataset_sweep import renumbered
    from feedbax.persistence.store_damage import opening
    from feedbax.persistence.dataset import dataset_member, open_stored_dataset
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.effective_success import SuccessView

    references = launch.canonical_request.datasets
    if launch.dataset_inputs.keys() != {reference.request_id for reference in references.values()}:
        raise ValueError("Train delivery does not bind exactly the producers of its dataset inputs.")
    store = ImmutableArtifactBlobProvider(launch.manifest_root)
    view = SuccessView(store)
    decoded = view.read_request(launch.request)
    datasets = {}
    for role, reference in references.items():
        (member,) = decoded.inputs[role]
        with opening(reference.request_id, reference.role):
            items = view.resolve(
                decoded, member, launch.dataset_inputs[reference.request_id],
                launch.canonical_request.dataset_items.get(role),
            )
            dataset = renumbered(Dataset.join([
                views.enter_context(open_stored_dataset(store, dataset_member(item))) for item in items
            ]), member.numbers)
        try:
            verify_dataset(dataset, ports[role], check_dtypes=True)
        except ValueError as error:
            raise ValueError(f"/inputs/{role}: {error}") from error
        datasets[role] = dataset
    return datasets


def _bound(launch: BoundStudioTrainingJobInput, inputs: JobInputs) -> BoundStudioTrainingJobInput:
    """``launch`` reading the inputs the Host bound for its delivery: the Model it starts from (a predecessor's last
    checkpoint, a Synthesize's Model or a Loaded Model) and the result each dataset input reads."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.job_inputs import Content, Pinned, Start, Synthesized
    from feedbax.persistence.completion import CompletionFileError

    start = model_receipt = imported = None
    match inputs.model:
        case Pinned(_, Start(pinned)):
            start = pinned
        case Pinned(_, Synthesized(receipt, None)):
            model_receipt = receipt
        case Content(ref):
            imported = ref
        case None:
            pass
        case _:
            raise CompletionFileError("A Train starts from a predecessor's checkpoint, a Synthesize's or a Loaded Model.")
    origins = inputs.origins
    if not all(isinstance(origin, ContentObjectRef) for origin in origins.values()):
        raise CompletionFileError("A Train's dataset input is a result, not an absence.")
    return launch.model_copy(update={
        "dataset_inputs": origins,
        "canonical_request": launch.canonical_request.model_copy(update={
            "start": start, "model_receipt": model_receipt, "imported_model": imported,
        }),
    })


def _prepare_train(
    launch: BoundStudioTrainingJobInput, *, binding: VerifiedTrainBinding,
    registries: ApplicationRegistryBundle, producer: PublishedTrainingCheckpoint | None,
    resumed: bool, source_spec: DocumentTrainingRequestSpec | None, phase: Callable[[str], None],
    producer_model_store: ImmutableArtifactBlobProvider | None = None, datasets: Mapping[str, Dataset] | None = None,
) -> _PreparedTrain:
    from feedbax.contracts.method_checkpoint import MethodCheckpointIdentity
    from feedbax.contracts.loaded_model import ImportedModelSource, decode_imported_model_document
    from feedbax.contracts.model_input import CheckpointModelSource, InitialModelSource, read_document_input
    from feedbax.persistence.model_assets import model_artifact_provider
    from feedbax.runtime._graph_key_schedule import model_initialization_key
    from feedbax.host.model_input import ImportedModelWeights, reconstruct_model
    from feedbax.host.method_checkpoint import read_method_checkpoint, validate_method_extra
    from feedbax.training.method_runtime import TrainingLoop, initialize_method, stack_replicas
    from feedbax.compiler.checkpoint_fit import CheckpointTransfer, Misfit, checkpoint_transfer
    from feedbax.host.model_checkpoint import SemanticModelSlot, SemanticModelWriter, initialized_fresh
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.canonical_train import _resolve_trial, train_input_driver
    from feedbax.training.train_driver import TrainSchedule, carries_method_state, train_start_clock
    from feedbax.validity.recording import numerical_work

    trial, method, settings = binding.trial, binding.method, binding.settings
    identity = MethodCheckpointIdentity(request_id=launch.request_id, method_key=method.key)
    spec = launch.spec
    policy = spec.continuation
    config = spec.training_config
    replica_ids = tuple(map(str, range(config.replicates)))
    restored = None
    imported = None
    imported_model = None
    synthesized = None
    fresh: tuple[str, ...] = ()
    if producer is None and (reference := launch.canonical_request.model) is not None:
        from feedbax.persistence.store_damage import opening
        from feedbax.persistence.model_input import read_synthesized_model

        phase("restoring")
        assert launch.canonical_request.model_receipt is not None
        store = ImmutableArtifactBlobProvider(launch.manifest_root)
        with opening(reference.request_id, reference.role):
            synthesized, synthesis, _ = read_synthesized_model(store, launch.canonical_request.model_receipt, reference)
            with numerical_work():
                synthesized_slot = SemanticModelSlot.open_store(
                    store, synthesized.tree, synthesized.encoding, components=registries.components,
                )
            synthesis_graph = _resolve_trial(synthesis.trial_documents.product_documents(), registries).graph
        if len(synthesized_slot.replica_ids) != config.replicates:
            raise ValueError("/training_config/replicates: A Synthesize model contains one replica.")
        replica_ids = synthesized_slot.replica_ids
    if producer is None and (content := launch.canonical_request.imported_model) is not None:
        phase("restoring")
        if spec.checkpoint_initialization != "initialize_from":
            raise ValueError("/inputs/checkpoint: a Loaded Model supports only initialize_from.")
        store = ImmutableArtifactBlobProvider(launch.manifest_root)
        imported = read_document_input(content, store)
        assert isinstance(imported, ImportedModelSource)
        imported_model = decode_imported_model_document(store.get_object(imported.model))
        with numerical_work():
            imported_slot = SemanticModelSlot.open_store(store, imported.weights, imported.encoding, components=registries.components)
        if len(imported_slot.replica_ids) != config.replicates:
            raise ValueError("/training_config/replicates: Loaded Model replica count differs from the target.")
        replica_ids = imported_slot.replica_ids
    if producer is not None:
        phase("restoring")
        with numerical_work():
            restored = read_method_checkpoint(
                producer.checkpoint_root, producer.pointer, components=registries.components,
                model_store=producer_model_store,
            )
        if restored.clock.completed_updates != producer.completed_updates:
            raise ValueError("Checkpoint coordinate differs from its pinned binding.")
        if len(restored.model.replica_ids) != config.replicates:
            raise ValueError("/training_config/replicates: checkpoint replica count differs from the target.")
        replica_ids = restored.model.replica_ids
        if resumed and restored.identity != identity:
            raise ValueError("Resume requires the exact admitted Train request and method.")
        if not resumed and policy is not None and policy.state == "preserve" and restored.identity.method_key != identity.method_key:
            raise ValueError("/checkpoint_initialization/state: carrying state requires the same method.")
    clock = train_start_clock(
        spec.seed, source=restored.clock if restored is not None else None, resume=resumed, continuation=policy,
    )

    phase("building")
    graph = trial.graph.graph
    product_documents = spec.trial_documents.product_documents()
    product_trial = trial
    if product_documents is not spec.trial_documents:
        with numerical_work():
            product_trial = _resolve_trial(product_documents, registries, input_driver=binding.input_driver)
    model_assets = restored.model.provider if restored is not None else (
        synthesized_slot.provider if synthesized is not None else (
            imported_slot.provider if imported is not None else model_artifact_provider(graph)
        )
    )
    paired = []
    for replica_id in replica_ids:
        with numerical_work():
            result = trial.realize(
                initialization_key=model_initialization_key(spec.seed, replica_id),
                artifact_provider=model_assets,
            )
        if isinstance(result, tuple):
            problem = result[0]
            raise ValueError("/trial_documents/" + "/".join(map(str, problem.path)) + ": " + problem.reason)
        paired.append(result)
    templates = tuple(result.executable.graph for result in paired)
    models = templates
    if restored is not None:
        source_spec = source_spec or spec
        source_driver = binding.input_driver if source_spec is spec else train_input_driver(source_spec, registries)
        documents = source_spec.trial_documents.product_documents()
        source_graph = product_trial.graph
        if documents != product_documents or source_driver != binding.input_driver:
            with numerical_work():
                source_graph = _resolve_trial(documents, registries, input_driver=source_driver).graph
        variant = trial.graph if source_graph.graph != trial.graph.graph else None
        transfer = CheckpointTransfer()
        if variant is not None:
            transfer = checkpoint_transfer(source_graph.graph, trial.graph.graph, registries.components)
            if isinstance(transfer, Misfit):
                raise ValueError("/inputs/checkpoint: " + transfer.reason)
        model_source = CheckpointModelSource(
            tree=restored.model.tree,
            encoding=restored.model.encoding,
            initial=InitialModelSource(document=documents.model, seed=source_spec.seed),
        )
        with numerical_work():
            reconstructed = reconstruct_model(
                model_source, registry=registries, artifacts=model_assets,
                template=source_graph, variant=variant, variant_seed=spec.seed if variant is not None else None,
                slot=restored.model, fresh=transfer.fresh,
            )
        if isinstance(reconstructed, tuple):
            problem = reconstructed[0]
            raise ValueError("/inputs/checkpoint/" + "/".join(map(str, problem.path)) + ": " + problem.reason)
        models = reconstructed.graphs
        fresh = initialized_fresh(trial.graph.graph, models[0], transfer.fresh, transfer.added)
    elif synthesized is not None:
        variant = trial.graph if synthesis_graph.graph != trial.graph.graph else None
        with numerical_work():
            reconstructed = reconstruct_model(
                synthesized, registry=registries, artifacts=model_assets, template=synthesis_graph,
                variant=variant, variant_seed=spec.seed if variant is not None else None, slot=synthesized_slot,
            )
        if isinstance(reconstructed, tuple):
            problem = reconstructed[0]
            raise ValueError("/inputs/checkpoint/" + "/".join(map(str, problem.path)) + ": " + problem.reason)
        models = reconstructed.graphs
    elif imported is not None:
        assert imported_model is not None
        with numerical_work():
            reconstructed = reconstruct_model(
                ImportedModelWeights(
                    tree=imported.weights, encoding=imported.encoding,
                    initial=InitialModelSource(document=imported_model),
                ),
                registry=registries, artifacts=model_assets,
                variant=trial.graph, variant_seed=spec.seed, slot=imported_slot,
            )
        if isinstance(reconstructed, tuple):
            problem = reconstructed[0]
            raise ValueError("/inputs/checkpoint/" + "/".join(map(str, problem.path)) + ": " + problem.reason)
        models = reconstructed.graphs
    writer = SemanticModelWriter.for_graph(graph, model_assets, registries.components)
    if writer is None:
        raise ValueError("Managed Train requires a graph with semantic checkpoint model owners.")
    if product_trial is not trial:
        with numerical_work():
            template = product_trial.realize(
                initialization_key=model_initialization_key(spec.seed, replica_ids[0]),
                artifact_provider=model_assets,
            )
        if isinstance(template, tuple):
            problem = template[0]
            raise ValueError("/set_fields/" + "/".join(map(str, problem.path)) + ": " + problem.reason)
        writer = writer.with_product_template(
            product_trial.graph.graph, template.executable.graph, components=registries.components,
        )
    execution, objective = paired[0].execution, paired[0].objective
    assert objective is not None
    with numerical_work():
        state = initialize_method(method, settings, models=models, seed=spec.seed, replica_ids=replica_ids)
        if restored is not None and carries_method_state(policy, resume=resumed):
            state = state._replace(model=stack_replicas(models),
                                   extra=restored.restore_extra(state.extra))
        validate_method_extra(state.extra, replicas=len(replica_ids))
    phase("compiling")
    schedule = TrainSchedule(
        start=clock.completed_updates, target=spec.target_total, segment_start=clock.segment_start,
        checkpoints=tuple(
            update for update in launch.saved_updates
            if update > clock.completed_updates or not resumed
        ),
    )
    with numerical_work():
        loop = TrainingLoop(
            method, settings, execution=execution, objective=objective, batch_size=config.batch_size,
            seed=clock.seed, replica_ids=replica_ids, start_step=clock.schedule_origin, sample_at=schedule.prefix_end,
            datasets=datasets,
        )

    return _PreparedTrain(
        state=state,
        schedule=schedule,
        clock=clock,
        loop=loop, execution=execution, model_writer=writer, templates=templates,
        starting_validity=restored.manifest.validity if restored is not None else None,
        starting_metrics=restored.manifest.metrics_prefix if restored is not None else None,
        initialized_fresh=fresh,
    )


def _run(
    events: _Events, *, job_id: str, input_path: Path, stop_file: Path, recovery_views: ExitStack,
) -> _Result:

    import jax.random as jr

    from feedbax._atomic import write_bytes_atomic
    from feedbax.contracts.base import Provenance, sha256_file, utc_now
    from feedbax.contracts.canonical_json import canonical_json_v2_bytes
    from feedbax.contracts.effective_success import RequestObject, attempt_predecessor
    from feedbax.contracts.execution_target import attempt_target
    from feedbax.contracts.request_refs import ProductRef
    from feedbax.contracts.manifest import (
        InheritedTerminalCheckpoint,
        TrainingRunCertification,
        TrainingRunManifest,
        canonical_manifest_path,
        load_manifest_bytes,
        training_run_manifest_id,
    )
    from feedbax.persistence.manifest_index import write_manifest
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.train_job import (
        TrainAttempt, TrainJobCheckpoint, advance_train_job, published_at, read_named_train_job,
    )
    from feedbax.host.publication import publish_result, published
    from feedbax.host.train_success import bind_train_inputs, publish_train_success, train_origins, train_start
    from feedbax.contracts.method_checkpoint import MethodCheckpointIdentity
    from feedbax.contracts.strict_json import strict_json_loads
    from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
    from feedbax.persistence.completion import CompletionFileError, read_bound_inputs
    from feedbax.persistence.store_damage import opening
    from feedbax.host.job_completion import (
        attest_checkpoint_publication, checkpoint_reference, training_binding_path,
        verify_training_completion, verify_training_model_product,
    )
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.method_checkpoint import (
        bind_method_checkpoint_content, materialize_checkpoint_content,
    )
    from feedbax.persistence.train_metrics import (
        NO_METRIC_VALUES, MetricDelta, metric_segments, read_metric_prefix, summary_metrics, train_metric_artifact,
    )
    from feedbax.runtime._graph_key_schedule import derive_key
    from feedbax.training.methods import labelled_metrics, undeclared_metrics
    from feedbax.persistence.canonical_train import (
        BoundStudioTrainingJobInput, StoredTrainBinding, read_collected_train_job,
        resolve_training_request_binding, train_attempt_path,
    )
    from feedbax.host.method_checkpoint import write_method_checkpoint
    from feedbax.compiler.trainability import model_trainability
    from feedbax.training.method_runtime import replica_value
    from feedbax.training.train_driver import drive_train
    from feedbax.contracts.train_guard import GuardCheck
    from feedbax.persistence.evidence import stage_checkpoint_evidence
    from feedbax.validity.recording import numerical_work, record_computation, set_execution_prefix
    from feedbax.host.train_validity import (
        CheckpointStart, TrainCapture, TrainReplay, archive_checkpoint_validity, checkpoint_evidence,
    )

    events.current_phase = "binding"
    payload = strict_json_loads(input_path.read_bytes())
    bound = read_bound_inputs()
    launch = _bound(BoundStudioTrainingJobInput.model_validate(payload), bound)
    manifest_root = launch.manifest_root
    if not manifest_root.is_absolute() or manifest_root != manifest_root.resolve():
        raise ValueError("Canonical Train store must be absolute and canonical")
    store = events.store = ImmutableArtifactBlobProvider(manifest_root)
    if _warm_registries is None:
        prewarm()
    assert _warm_registries is not None
    registries = _warm_registries
    with numerical_work():
        trial_binding = resolve_training_request_binding(launch, registries=registries)
    method = trial_binding.method
    identity = MethodCheckpointIdentity(request_id=launch.request_id, method_key=method.key)
    spec = launch.spec
    config = spec.training_config
    target = spec.target_total
    replica_ids = tuple(map(str, range(config.replicates)))
    checkpoint_root = train_attempt_path(manifest_root, job_id)
    binding_path = training_binding_path(manifest_root, job_id)
    resume = launch.resume
    source_spec = source_request = started = None
    collected = None
    checkpoint_ref = launch.canonical_request.checkpoint
    start = launch.canonical_request.start
    if launch.collected_resume is not None:
        if launch.collected_resume == job_id:
            raise CompletionFileError("Collected Resume has conflicting recovery authority.")
        events.current_phase = "restoring"
        collected = read_collected_train_job(launch)
        pointer = collected.recovery.pointer
        updates = pointer.completed_updates
        if updates is None or updates >= target or pointer.run_id == job_id:
            raise CompletionFileError("Collected Resume requires a checkpoint before the authored target.")
        source = recovery_views.enter_context(materialize_checkpoint_content(
            collected.recovery.content, store,
        ))
        resume = PublishedTrainingCheckpoint(checkpoint_root=source, completed_updates=updates, pointer=pointer)
    else:
        if resume is not None:
            events.current_phase = "restoring"
            parent_root = train_attempt_path(manifest_root, resume.pointer.run_id)
            if resume.checkpoint_root != parent_root or parent_root == checkpoint_root:
                raise ValueError("Resume source lies outside the original attempt's custody.")
            if (held := read_named_train_job(store, resume.pointer.run_id)) is None:
                raise ValueError("Resume source has no collected checkpoint.")
            parent = StoredTrainBinding.model_validate_json(store.get_object(held.binding)).launch(store)
            parent_request = parent.canonical_request
            if launch.canonical_request.model_copy(update={"start": parent_request.start}) != parent_request:
                raise ValueError("Resume inputs differ from the original attempt's binding.")
            launch = launch.model_copy(update={"canonical_request": parent_request})
            if (
                StoredTrainBinding.from_launch(launch).model_dump(exclude={"resume"})
                != StoredTrainBinding.from_launch(parent).model_dump(exclude={"resume"})
            ):
                raise ValueError("Resume inputs differ from the original attempt's binding.")
            start = parent_request.start
        if checkpoint_ref is not None and start is None:
            raise CompletionFileError("Train requires its predecessor's last checkpoint.")
        if start is not None and resume is None:
            from feedbax.persistence.train_start import verify_train_start

            assert isinstance(checkpoint_ref, ProductRef)
            with opening(checkpoint_ref.request_id, checkpoint_ref.role):
                parent, source_spec = verify_train_start(store, start, checkpoint_ref.request_id)
                root = recovery_views.enter_context(materialize_checkpoint_content(start.content, store))
            source_request = parent.request
            started = PublishedTrainingCheckpoint(
                checkpoint_root=root,
                completed_updates=start.pointer.completed_updates, pointer=start.pointer,
            )

    stored = StoredTrainBinding.from_launch(launch)

    events.current_phase = "binding"
    write_bytes_atomic(binding_path, canonical_json_v2_bytes(stored.model_dump(mode="json", exclude_none=True)), replace=False)
    binding_sha256 = sha256_file(binding_path)
    events.append("binding", {
        "binding_path": str(binding_path), "binding_sha256": binding_sha256,
        "resume": resume.model_dump(mode="json") if resume is not None else None,
    }, sync=True)

    def first_entry() -> TrainAttempt:
        """The attempt as its first publication names it, with the publication it resumed from: the newest of a
        collected attempt it continues, or the one of the checkpoint it resumed from here."""
        binding = payload["canonical_request"]
        request = RequestObject.model_validate({
            "id": launch.request_id, "object": binding["request"], "documents": binding["documents"],
        })
        resumed = None
        if collected is not None:
            inputs, resumed = collected.inputs, collected.ref
        else:
            inputs = bind_train_inputs(SuccessView(store), request, train_start(bound), binding, origins=train_origins(bound))
            if (resume_from := payload.get("resume")) is not None:
                pointer = resume_from["pointer"]
                resumed = published_at(
                    store, pointer["run_id"], pointer["transaction_id"], pointer["manifest_sha256"],
                ).ref
        stored_binding = store._store_file(binding_path, sha256=binding_sha256, size_bytes=binding_path.stat().st_size)
        return TrainAttempt(attempt=job_id, request=request, inputs=inputs, binding=stored_binding, resumed=resumed)

    def advance_entry(checkpoint: TrainJobCheckpoint) -> ContentObjectRef:
        """Add ``checkpoint`` to the attempt's entry in the Store, which a Resume reads; the entry."""
        with store._exclusive_lock():
            held = read_named_train_job(store, job_id)
            if held is None:
                return advance_train_job(store, first_entry(), (checkpoint,))
            if held.recovery.pointer.completed_updates >= checkpoint.pointer.completed_updates:
                return held.ref
            return advance_train_job(store, held, (checkpoint,))

    manifest_id = training_run_manifest_id(job_id)
    manifest_path = canonical_manifest_path("TrainingRunManifest", manifest_id, root=manifest_root)
    checkpoints = []
    latest_metric_arrays: MetricArrays = {}
    dimensioned: set[tuple[str, ...]] = set()

    def shown_summary(arrays: MetricArrays) -> dict[str, Any]:
        return summary_metrics({path: array for path, array in arrays.items() if path not in dimensioned})

    metric_prefix = None
    method_provenance = asdict(method.source) | {"key": method.key}
    provenance = {"method": method_provenance, "request_id": launch.request_id, "binding_sha256": binding_sha256}
    initial = started
    if initial is not None:
        provenance["checkpoint_initialization"] = checkpoint_reference(initial).model_dump(mode="json")
    if resume is not None:
        provenance["recovery"] = checkpoint_reference(resume).model_dump(mode="json")

    def finish_manifest(status: Literal["completed", "cancelled", "failed"], *, error: dict | None = None) -> dict:
        code = error.get("code") if error else None
        kind = "diverged" if code == "numerical_failure" else "crashed" if error else status
        guarded = code == "guard_violated"
        inherited = None
        terminal = None
        if status == "completed" and not checkpoints and resume is not None:
            terminal = checkpoint_reference(resume)
            inherited = InheritedTerminalCheckpoint(checkpoint=terminal)
        committed = [checkpoint_reference(checkpoint) for checkpoint in checkpoints]
        write_manifest(TrainingRunManifest(
            id=manifest_id, job_id=job_id, status=status, completed_batches=events.completed_updates,
            completed_at=utc_now(), stopped=status != "completed",
            failure_kind="nan_guard" if kind == "diverged" else "guard" if guarded else None,
            checkpoint_custody=committed,
            artifacts=[train_metric_artifact(metric_prefix, replica_ids)] if metric_prefix is not None else [],
            summary_metrics=shown_summary(latest_metric_arrays), metadata={"error": error} if error else {},
            provenance=Provenance(metadata=provenance),
            inherited_terminal_checkpoint=inherited,
            terminal_certification=TrainingRunCertification(
                schema_id="feedbax.manifest.training_run_certification",
                schema_version="feedbax.manifest.training_run_certification.v1",
                termination_reason=kind, certified_artifacts=committed if terminal is None else [terminal],
            ),
        ), root=manifest_root)
        raw = manifest_path.read_bytes()
        manifest = load_manifest_bytes(raw)
        if not isinstance(manifest, TrainingRunManifest) or manifest.id != manifest_id or manifest.status != status:
            raise ValueError("Published Train receipt has the wrong identity or status.")
        return {"manifest_id": manifest_id, "manifest_sha256": sha256(raw).hexdigest()}

    try:
        producer = resume or initial
        prepared = _prepare_train(
            launch, binding=trial_binding, registries=registries, producer=producer, resumed=resume is not None,
            source_spec=source_spec, phase=events.phase,
            producer_model_store=store if collected is None else None,
            datasets=bind_train_datasets(launch, recovery_views, ports=method.inputs),
        )
        if prepared.initialized_fresh:
            provenance["initialized_fresh"] = list(prepared.initialized_fresh)
        state, loop = prepared.state, prepared.loop
        execution, writer, templates = prepared.execution, prepared.model_writer, prepared.templates
        provenance["trained"] = list(model_trainability(templates[0])[0])
        completed = prepared.clock.completed_updates
        seed = prepared.clock.seed
        metric_prefix = prepared.starting_metrics if resume is not None else None
        descriptions = method.metric_descriptions(spec.trial_documents.objective, trial_binding.settings)
        dimensioned.update(description.path for description in descriptions if description.dims)
        inherited_metrics = read_metric_prefix(
            store, metric_prefix, completed=completed, origin=prepared.clock.segment_start,
        )
        inherited_refs = inherited_metrics.references
        for latest_metric_arrays in metric_segments(store, inherited_metrics):
            pass
        replay_checkpoint = None
        if producer is not None:
            if resume is not None and prepared.clock.completed_updates > prepared.clock.segment_start:
                if prepared.starting_validity is None:
                    raise ValueError("Resume checkpoint does not retain its executed prefix evidence.")
                set_execution_prefix(checkpoint_evidence(store, prepared.starting_validity))
            replay_checkpoint = CheckpointStart(
                kind="resume" if resume is not None else "predecessor",
                pointer=producer.pointer,
                content=(collected.recovery.content if collected is not None else start.content if start is not None and resume is None else
                         bind_method_checkpoint_content(producer.checkpoint_root, producer.pointer, store, model_store=store)),
                source_request=source_request,
            )
        capture = TrainCapture(loop, state, prepared.schedule, TrainReplay(
            request=RequestObject(
                id=launch.request_id, object=launch.canonical_request.request,
                documents=launch.canonical_request.documents,
            ),
            checkpoint_catalog=launch.demanded, checkpoint=replay_checkpoint,
        ), store)
        record_computation(lambda: capture.snapshot(completed))
        loop.observe_lowering = capture.observe
        observation_key = derive_key(jr.PRNGKey(seed), "training-observation")
        start_boundary = completed
        events.completed_updates = completed
        if resume is not None and launch.collected_resume is None:
            events.checkpoint = resume
        frame_rollout = _FrameRollout(execution, observation_key)
        frame_path = current_delivery().frame
        events.phase("running")
        evaluate_checkpoint = None
        if current_delivery().live_evaluate is not None:
            from feedbax.host.live_evaluate_worker import live_evaluation_callback

            try:
                evaluate_checkpoint = live_evaluation_callback(
                    launch, events, registry=registries, source_driver=trial_binding.input_driver,
                )
            except (OSError, ValueError) as error:
                events.append("live_evaluate_error", _error(error, "live_evaluate"), sync=True)

        reduction_start = start_boundary
        pending: list[MetricArrays] = []
        last_frame = -1
        labels = method.metric_labels(spec.trial_documents.objective)
        shown = {path for path, _ in labels}
        metric_problem: str | None = None
        guards = GuardCheck.of(launch.attempt.guards, labels, target=target)
        violation: GuardViolation | None = None

        def progress_detail() -> dict[str, Any]:
            nonlocal reduction_start, metric_problem
            detail: dict[str, Any] = {"metrics": shown_summary(latest_metric_arrays)}
            if pending:
                reductions = {}
                for arrays in pending:
                    for path, array in arrays.items():
                        if path not in shown:
                            continue
                        reduction = reductions.get(path)
                        for value in array.tolist():
                            reduction = _accumulate_metric(reduction, value)
                        reductions[path] = reduction
                if reduction_start == start_boundary and (
                    undeclared := undeclared_metrics(delta.descriptions, pending[0])
                ):
                    metric_problem = (
                        f"{method.label or method.key} reports {', '.join('.'.join(path) for path in undeclared)}, "
                        "which it does not declare."
                    )
                detail["metric_interval"] = {
                    "start_exclusive": reduction_start, "end_inclusive": completed,
                    "series": [
                        {"path": list(path), "label": label, "reduction": _serialize_reduction(value)}
                        for path, label, value in labelled_metrics(labels, reductions)
                    ],
                }
                pending.clear()
                reduction_start = completed
            if metric_problem is not None:
                detail["metric_problem"] = metric_problem
            return detail

        def publish_checkpoint(delta: MetricDelta, *, final: bool) -> None:
            nonlocal inherited_refs, metric_prefix
            with store._exclusive_lock():
                metric_prefix, delta_refs = delta.checkpoint(store, completed)
                validity = archive_checkpoint_validity(store)
                evidence = (*inherited_refs, *delta_refs, *((validity,) if validity is not None else ()))
                if evidence:
                    stage_checkpoint_evidence(store, job_id, *evidence)
            write = write_method_checkpoint(
                checkpoint_root, run_id=job_id, identity=identity,
                clock=prepared.clock.model_copy(update={"completed_updates": completed}),
                state=state, model_writer=writer, model_templates=templates, replica_ids=replica_ids, final=final,
                validity=validity, metrics_prefix=metric_prefix,
                model_store=store, evidence=evidence,
            )
            inherited_refs = ()
            custody = TrainJobCheckpoint(
                pointer=write.latest_pointer, validity=validity, metrics_prefix=metric_prefix,
                content=bind_method_checkpoint_content(write.root, write.latest_pointer, store, model_store=store),
            )
            checkpoint = PublishedTrainingCheckpoint(
                checkpoint_root=write.root, completed_updates=completed, pointer=write.latest_pointer,
            )
            publication = {
                "key": f"checkpoint:{completed}",
                "elapsed_seconds": events.elapsed(),
                "checkpoint_product": attest_checkpoint_publication(
                    launch=launch, binding_sha256=binding_sha256, checkpoint=checkpoint,
                ),
                "checkpoint_custody": custody.model_dump(mode="json"),
                "train_entry": advance_entry(custody).model_dump(mode="json"),
            }
            events.append("publication", publication, sync=True)
            events.checkpoint = checkpoint
            checkpoints.append(checkpoint)
            if evaluate_checkpoint is not None:
                evaluate_checkpoint(checkpoint, tuple(replica_value(state.model, i) for i in range(len(replica_ids))))

        def publish_frame() -> None:
            nonlocal last_frame
            if completed == last_frame or completed == start_boundary:
                return
            retained = frame_rollout(replica_value(state.model, 0), completed)
            frames.write(frame_path, completed, {
                "n_steps": execution.task.n_steps, "outputs": {name: value.tolist() for name, value in retained.items()},
            })
            events.append("frame", {"completed_updates": completed})
            last_frame = completed

        delta = MetricDelta(
            start=completed, previous=metric_prefix, inherited=latest_metric_arrays, descriptions=descriptions,
            head=inherited_metrics.chunks[-1][1].values_sha256 if inherited_metrics.chunks else NO_METRIC_VALUES,
        )

        def record_block(block, batch) -> None:
            nonlocal state, completed, latest_metric_arrays, violation
            previous = completed
            state, completed = batch.state, batch.completed
            events.completed_updates = completed
            capture.prefix.record(block, batch)
            if completed > block.completed:
                latest_metric_arrays = delta.write(block.completed, completed, batch.metrics, replicas=config.replicates)
                pending.append(latest_metric_arrays)
                updates.advance(completed - previous)
                if violation is None and guards.guards:
                    violation = guards.first_violation(
                        block.completed, completed, latest_metric_arrays, replicates=config.replicates,
                    )

        def commit_checkpoint(final: bool) -> None:
            publish_checkpoint(delta, final=final)
            publish_frame()

        def run_numerical_block(current, block):
            with numerical_work():
                return loop.run_block(current, completed=block.completed, count=block.count, limit=block.limit)

        if prepared.schedule.checkpoints[:1] == (prepared.schedule.start,):
            commit_checkpoint(False)
        # Claimed after the first checkpoint, whose writing the process keeps, so that what it holds includes that.
        predicted = _claim_memory(
            loop, state, prepared.schedule, lambda: frame_rollout.bytes(replica_value(state.model, 0)),
        )
        held = memory.resident_bytes()
        with progress.counting(target, completed=completed, detail=progress_detail) as updates:
            driven = drive_train(
                prepared.schedule, state,
                step=run_numerical_block,
                record=record_block, checkpoint=commit_checkpoint,
                should_stop=lambda: violation is not None or stop_file.exists(),
                end=min(until, target) if (until := launch.attempt.until) is not None else None,
            )

        if predicted is not None:
            # The running phase's rise in peak memory, against the bytes its claim predicted.
            events.append("memory_use", {"predicted": predicted, "measured": memory.peak_bytes() - held})
        events.phase("finalizing")
        if driven.rejected:
            raise FloatingPointError("A training update produced non-finite state and was not committed.")
        if violation is not None:
            raise GuardViolated(violation)
        if driven.stopped:
            finish_manifest("cancelled")
            return _Result("stopped")

        receipt = finish_manifest("completed")
        completion = verify_training_completion(
            producer_job_id=job_id, launch=launch, binding_sha256=binding_sha256,
            receipt=receipt, checkpoint=events.checkpoint,
        )
        product, _ = verify_training_model_product(manifest_root, completion)
        delivered = current_delivery()
        success = publish_result(store, lambda evidence: publish_train_success(
            manifest_root, job_id, launch.request_id, payload,
            {"completion": completion, "model_product": product.model_dump(mode="json")},
            train_start(bound) if collected is None else None, collected=collected,
            target=attempt_target(delivered.attempt.get("target")), predecessor=attempt_predecessor(delivered.attempt), execution_evidence=evidence(job_id),
            origins=train_origins(bound) if collected is None else None,
        ))
        return _Result("succeeded", completion=completion, published=published(success, {}))
    except Exception as exc:
        error = _error(exc, events.current_phase)
        try:
            if not manifest_path.exists():
                finish_manifest("failed", error=error)
        except Exception:
            traceback.print_exc()
        return _Result("failed", error=error)

