"""Retain and transfer exact Train bindings and progress for a stopped attempt."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from feedbax.contracts.artifact_custody import (
    ContentBinding, ContentObjectRef, ContentTreeRef, StoreTransferProgress,
)
from feedbax.contracts.base import StrictModel, sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.effective_success import Bindings, RequestObject
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef, read_store_closure_ref
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_metrics import read_metric_prefix

if TYPE_CHECKING:
    from feedbax.persistence.store_sync import StoreEndpoint


class TrainJobCheckpoint(StrictModel):
    pointer: CheckpointLatestPointer
    content: ContentBinding
    validity: ContentTreeRef | None = Field(default=None, exclude_if=lambda value: value is None)
    metrics_prefix: ContentObjectRef | None = Field(default=None, exclude_if=lambda value: value is None)


class TrainJobEntry(StrictModel):
    attempt: str
    request: RequestObject
    inputs: Bindings
    checkpoints: tuple[TrainJobCheckpoint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def exact_attempt(self) -> TrainJobEntry:
        coordinates = [checkpoint.pointer.completed_updates for checkpoint in self.checkpoints]
        if (
            not self.request.id.startswith("train:")
            or any(checkpoint.pointer.run_id != self.attempt for checkpoint in self.checkpoints)
            or any(value is None for value in coordinates)
            or len(set(coordinates)) != len(coordinates)
            or coordinates != sorted(value for value in coordinates if value is not None)
        ):
            raise ValueError("Train progress does not name ordered publications of the exact attempt")
        return self

    @property
    def recovery(self) -> TrainJobCheckpoint:
        return self.checkpoints[-1]

    @property
    def object_ref(self) -> ContentObjectRef:
        """The exact binding object named by the committed job ref."""
        raw = self._canonical_bytes()
        digest = sha256_bytes(raw)
        return ContentObjectRef((digest, len(raw)))

    def _canonical_bytes(self) -> bytes:
        return canonical_json_v2_bytes(self.model_dump(mode="json"))


def _job_ref(attempt: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", attempt) is None:
        raise ValueError("Train attempt must be a single identifier")
    return f"jobs/{attempt}"


def _origins(entry: TrainJobEntry) -> tuple[ContentObjectRef, ...]:
    return tuple({
        member.selection.receipt.sha256: member.selection.receipt
        for members in entry.inputs.values() for member in members if member.selection is not None
    }.values())


def _closure(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, entry: TrainJobEntry) -> StoreClosureRef:
    recovery = entry.recovery
    history = read_metric_prefix(store, recovery.metrics_prefix, completed=recovery.pointer.completed_updates)
    return StoreClosureRef(
        roots=(ref, entry.request.object, *entry.request.documents,
               *(ReceiptRoot(receipt=origin) for origin in _origins(entry)),
               *(checkpoint.content.tree for checkpoint in entry.checkpoints),
               *(checkpoint.validity for checkpoint in entry.checkpoints if checkpoint.validity is not None),
               *history.references),
        include_ancestry=True,
    )


def _verify_entry(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry) -> None:
    SuccessView(store).verify_bindings(entry.request, entry.inputs)
    _verify_checkpoints(store, entry)


def _verify_checkpoints(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry, *, held: int = 0) -> None:
    """Verify the checkpoints after the first ``held``, which a held entry of the same attempt already verified."""
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content
    from feedbax.persistence.receipt_content import tree_objects

    history = read_metric_prefix(
        store, entry.recovery.metrics_prefix, completed=entry.recovery.pointer.completed_updates,
    )
    prefixes = {node.end_inclusive: ref for ref, node in history.chunks}
    verified = entry.checkpoints[held - 1].pointer.completed_updates if held else None
    for checkpoint in entry.checkpoints[held:]:
        manifest = verify_method_checkpoint_content(store, checkpoint.pointer, checkpoint.content)
        if manifest.identity.request_id != entry.request.id:
            raise ValueError("Train checkpoint differs from the retained Train request")
        if manifest.validity != checkpoint.validity:
            raise ValueError("Train checkpoint validity differs from its exact transaction")
        if (
            manifest.metrics_prefix != checkpoint.metrics_prefix
            or checkpoint.metrics_prefix != prefixes.get(manifest.clock.completed_updates)
            or (history.chunks and history.chunks[0][1].start_exclusive != manifest.clock.segment_start)
        ):
            raise ValueError("Train checkpoint metric history differs from its exact transaction")
        if checkpoint.validity is not None:
            for ref in tree_objects(store, checkpoint.validity):
                store.verify_object(ref)
    for _, node in history.chunks:
        if verified is None or node.end_inclusive > verified:
            store.verify_object(node.container)


def extends(entry: TrainJobEntry, held: TrainJobEntry) -> bool:
    """Whether ``entry`` is ``held`` advanced by later publications of the same attempt."""
    return (entry.attempt, entry.request, entry.inputs) == (held.attempt, held.request, held.inputs) and (
        entry.checkpoints[:len(held.checkpoints)] == held.checkpoints
    )


def held_train_job_ref(store: ImmutableArtifactBlobProvider, attempt: str) -> ContentObjectRef | None:
    """The entry ``store`` holds for ``attempt``, without verifying its content."""
    raw = store.read_ref(_job_ref(attempt))
    return _entry_ref(read_store_closure_ref(raw), None) if raw is not None else None


def publish_train_job(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry) -> ContentObjectRef:
    """Retain the stopped attempt's authenticated binding and exact checkpoint trees."""
    name = _job_ref(entry.attempt)
    with store._exclusive_lock():
        _verify_entry(store, entry)
        ref = store.store_object(entry._canonical_bytes())
        closure = _closure(store, ref, entry).model_dump(mode="json")
        current = store.read_ref(name)
        if current == closure:
            return ref
        if current is not None or not store.compare_and_swap_ref(name, expected=None, replacement=closure):
            raise ValueError("Train attempt already has different retained custody")
        return ref


def read_train_job(
    store: ImmutableArtifactBlobProvider, attempt: str, *, expected: ContentObjectRef | None = None,
) -> TrainJobEntry:
    """Read a committed job entry and authenticate the custody needed for Resume."""
    with store._exclusive_lock(create=False):
        raw = store.read_ref(_job_ref(attempt))
        if raw is None:
            raise FileNotFoundError(f"No collected checkpoint for Train attempt {attempt!r}")
        entry = _read_entry(store, read_store_closure_ref(raw), attempt, expected=expected)
        _verify_entry(store, entry)
        return entry


def _entry_ref(closure: StoreClosureRef, expected: ContentObjectRef | None) -> ContentObjectRef:
    ref = closure.roots[0]
    if not isinstance(ref, ContentObjectRef):
        raise ValueError("Train job closure does not start with its binding object")
    if expected is not None and ref != expected:
        raise ValueError("Train job entry differs from the observed Store reference")
    return ref


def _read_entry(
    store: ImmutableArtifactBlobProvider, closure: StoreClosureRef, attempt: str,
    *, expected: ContentObjectRef | None,
) -> TrainJobEntry:
    ref = _entry_ref(closure, expected)
    data = store.get_object(ref)
    entry = TrainJobEntry.model_validate_json(data)
    if (
        entry.attempt != attempt or closure != _closure(store, ref, entry)
        or data != entry._canonical_bytes()
    ):
        raise ValueError("Train job entry differs from its named closure")
    return entry


def collect_train_job(
    source: StoreEndpoint, destination: ImmutableArtifactBlobProvider,
    *, attempt: str, request_id: str, expected: ContentObjectRef | None = None,
    progress: Callable[[StoreTransferProgress], None] | None = None,
) -> TrainJobEntry:
    """Advance ``destination``'s entry for ``attempt`` to the source's current one, or to exactly ``expected``.

    Only what the held entry does not already name is transferred and verified.
    """
    from feedbax.persistence.store_sync import _collect_train_job

    return _collect_train_job(
        source, destination, attempt=attempt, request_id=request_id, expected=expected, progress=progress,
    )
