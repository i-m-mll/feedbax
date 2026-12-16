"""Capture and replay the exact start and compiled blocks of a Train segment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import equinox as eqx
import jax
import numpy as np

from feedbax.compiler.trainability import model_trainability
from feedbax.contracts.artifact_custody import (
    ContentBinding, ContentObjectRef, ContentTree, ContentTreeFile, ContentTreeRef,
)
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.computation_validity import (
    REFERENCE_PLATFORM, ArgumentIdentity, ArgumentSignature, ComputationStart,
    ComputationTrace, DriverIdentity, ProgramIdentity,
    TrainPrefix,
)
from feedbax.contracts.effective_success import RequestObject
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.request_refs import ReferenceValue
from feedbax.training.train_driver import TRAIN_DRIVER_REVISION, TrainBlock, TrainSchedule
from feedbax.validity.computation import (
    UnrecordableArguments, argument_signature, capture_arguments, capture_program, capture_train_prefix,
    pytree_operands,
)

if TYPE_CHECKING:
    from feedbax.contracts.code_validity import ComputationUnavailable
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.runtime.graph import Graph
    from feedbax.training.method_runtime import BlockResult, LoweredBlock, TrainingLoop
    from feedbax.training.methods import TrainingState


_SLOT = "updates"
_CHECKPOINT_EVIDENCE = "receipt.json"
TRAIN_DRIVER = DriverIdentity(name="train", revision=TRAIN_DRIVER_REVISION)


class CheckpointStart(ReferenceValue):
    kind: Literal["predecessor", "resume"]
    pointer: CheckpointLatestPointer
    content: ContentBinding
    source_request: RequestObject | None = None


class TrainReplay(ReferenceValue):
    request: RequestObject
    checkpoint_catalog: tuple[int, ...]
    checkpoint: CheckpointStart | None = None

    @property
    def contents(self) -> tuple[ContentObjectRef | ContentTreeRef, ...]:
        refs = (self.request.object, *self.request.documents)
        if self.checkpoint is None:
            return refs
        source = self.checkpoint.source_request
        return (*refs, self.checkpoint.content.tree, *((source.object, *source.documents) if source else ()))


def _operands(state: TrainingState, operands: tuple[jax.Array, ...]):
    return pytree_operands((state, *operands))


def capture_train_start(loop: TrainingLoop, state: TrainingState, block: TrainBlock) -> ArgumentIdentity:
    arrays, static = _operands(state, loop.block_arguments(block.completed, block.count))
    return capture_arguments(arrays, static=static)


def capture_train_program(
    state: TrainingState, operands: tuple[jax.Array, ...], count: int, lowered: LoweredBlock, *,
    execution_platform: str | None = None,
) -> ProgramIdentity:
    arrays, static = _operands(state, operands)
    signature = argument_signature(arrays, static=[count, static])
    platform = execution_platform or lowered.platform
    execution = lowered.execution if platform == lowered.platform else lowered.traced.lower(lowering_platforms=(platform,))
    reference = None
    if platform != REFERENCE_PLATFORM:
        try:
            reference = (lowered.execution if lowered.platform == REFERENCE_PLATFORM
                         else lowered.traced.lower(lowering_platforms=(REFERENCE_PLATFORM,)))
        except NotImplementedError:
            # Some accelerator-only primitives have no reference lowering.
            pass
    return capture_program(
        execution, slot=_SLOT, specialization=signature, execution_platform=platform, reference_lowered=reference,
    )


@dataclass
class TrainOutputPrefix:
    end: int
    losses: list[np.ndarray] = field(default_factory=list)
    model: Graph | None = None
    saved: TrainPrefix | None = None

    def record(self, block: TrainBlock, result: BlockResult) -> None:
        if block.completed >= self.end:
            return
        losses = result.metrics.get("train_loss")
        if not isinstance(losses, np.ndarray) or losses.ndim != 2 or losses.shape[1] != 1:
            return
        taken = min(losses.shape[0], self.end - block.completed)
        if taken:
            self.losses.append(losses[:taken, 0])
            self.model = result.state.model if result.completed <= self.end else result.sampled_model
            self.saved = None

    def retain(self, store_blob: Callable[[bytes], ContentObjectRef]) -> TrainPrefix | None:
        from feedbax.training.method_runtime import replica_value

        if not self.losses or self.model is None:
            return None
        if self.saved is None:
            model = replica_value(self.model, 0)
            _, trainable = model_trainability(model)
            leaves, _ = jax.tree.flatten_with_path(eqx.filter(model, trainable))
            parameters = {jax.tree_util.keystr(path): array for path, array in leaves}
            self.saved = capture_train_prefix(np.concatenate(self.losses), parameters, store_blob=store_blob)
        return self.saved


class TrainCapture:
    """Gather actual launched block specializations and retain their continuation recipe."""

    def __init__(
        self, loop: TrainingLoop, state: TrainingState, schedule: TrainSchedule, replay: TrainReplay,
        store: ImmutableArtifactBlobProvider,
    ) -> None:
        self.schedule = schedule
        self.replay = replay
        self.store = store
        self.prefix = TrainOutputPrefix(schedule.prefix_end)
        self.programs: dict[ArgumentSignature, ProgramIdentity] = {}
        self.unavailable: str | None = None
        self.start: ArgumentIdentity | None
        first = next(schedule.blocks(), None)
        try:
            self.start = capture_train_start(loop, state, first) if first is not None else None
        except UnrecordableArguments as error:
            self.start = None
            self.unavailable = str(error)

    def observe(self, state: TrainingState, operands: tuple[jax.Array, ...], count: int, lowered: LoweredBlock) -> None:
        if self.start is not None:
            try:
                program = capture_train_program(state, operands, count, lowered)
            except UnrecordableArguments as error:
                self.start = None
                self.unavailable = str(error)
                return
            self.programs[program.specialization] = program

    def snapshot(self, completed: int) -> ComputationTrace | ComputationUnavailable | None:
        steps = completed - self.schedule.start
        if steps == 0:
            return None
        if self.unavailable is not None:
            from feedbax.contracts.code_validity import ComputationUnavailable

            return ComputationUnavailable(
                reason="arguments", driver=TRAIN_DRIVER, completed_steps=steps, detail=self.unavailable,
            )
        if self.start is None or not self.programs:
            raise ValueError("Train committed updates before recording their lowered computation")
        binding = self.store.store_object(canonical_json_v2_bytes(self.replay.model_dump(mode="json")))
        return ComputationTrace(
            driver=TRAIN_DRIVER,
            starts=(ComputationStart(
                slot=_SLOT, arguments=self.start, binding=binding, binding_inputs=self.replay.contents,
            ),),
            programs=tuple(self.programs.values()),
            completed_steps=steps,
            prefix=self.prefix.retain(self.store.store_object),
        )


def archive_checkpoint_validity(store: ImmutableArtifactBlobProvider) -> ContentTreeRef | None:
    """Encode current immutable evidence for the checkpoint's Store closure."""
    from feedbax.persistence.evidence import execution_evidence_objects, store_execution_evidence
    from feedbax.validity.recording import snapshot_execution

    evidence = snapshot_execution(store)
    if evidence is None:
        return None
    record = store_execution_evidence(store, evidence)
    objects = {ref.sha256: ref for ref in execution_evidence_objects(store, record) if ref != record}
    return store.store_tree(ContentTree(
        directories=("objects",) if objects else (),
        files=(
            *(ContentTreeFile(relative_path=f"objects/{key}", object=ref) for key, ref in sorted(objects.items())),
            ContentTreeFile(relative_path=_CHECKPOINT_EVIDENCE, object=record),
        ),
    ))


def checkpoint_evidence(store: ImmutableArtifactBlobProvider, tree: ContentTreeRef) -> ContentObjectRef:
    (record,) = (file.object for file in store.get_tree(tree).files if file.relative_path == _CHECKPOINT_EVIDENCE)
    return record

