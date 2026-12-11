"""Retain and transfer a Train attempt's exact bindings and the checkpoints it has published."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from pydantic import Field, model_validator

from feedbax.contracts.artifact_custody import (
    ContentBinding, ContentObjectRef, ContentTreeRef, StoreTransferProgress,
)
from feedbax.contracts.base import StrictModel, sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.effective_success import Bindings, CheckpointPublicationSource, HeldTrainSubject, RequestObject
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
    binding: ContentObjectRef
    """The exact bytes of the attempt's ``binding.json``."""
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
    return _entry_closure(ref, entry, history.references)


def _entry_closure(
    ref: ContentObjectRef, entry: TrainJobEntry, history: tuple[ContentObjectRef, ...],
) -> StoreClosureRef:
    return StoreClosureRef(
        roots=(ref, entry.request.object, *entry.request.documents, entry.binding,
               *(ReceiptRoot(receipt=origin) for origin in _origins(entry)),
               *_publication_roots(entry.checkpoints),
               *history),
        include_ancestry=True,
    )


def _publication_roots(checkpoints: tuple[TrainJobCheckpoint, ...]) -> tuple[ContentTreeRef, ...]:
    return (
        *(checkpoint.content.tree for checkpoint in checkpoints),
        *(checkpoint.validity for checkpoint in checkpoints if checkpoint.validity is not None),
    )


class _Added(NamedTuple):
    """What an entry's added publications introduce beyond the entry it extends."""

    history: tuple[ContentObjectRef, ...]
    """The metric history references the added publications add."""
    roots: tuple[ContentObjectRef | ContentTreeRef, ...]
    """The entry, the added publications' trees, and ``history``."""
    held: frozenset[str]
    """Digests of the objects named by the last held publication's validity tree."""


def _verify_entry(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry) -> None:
    _verify_origin(store, entry)
    _verify_checkpoints(store, entry)


def _verify_origin(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry) -> None:
    from feedbax.persistence.canonical_train import StoredTrainBinding

    SuccessView(store).verify_bindings(entry.request, entry.inputs)
    if StoredTrainBinding.model_validate_json(store.get_object(entry.binding)).request_id != entry.request.id:
        raise ValueError("Train binding differs from the retained Train request")


def _verify_checkpoints(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry) -> None:
    _verify_added(store, entry, None)


def _verify_added(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry, held: TrainJobEntry | None) -> _Added:
    """Verify the publications ``entry`` adds to ``held``, each object once.

    Objects named by the last held publication's validity tree are held already and are not verified again.
    """
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content
    from feedbax.persistence.receipt_content import tree_objects

    last = held.recovery if held is not None else None
    added = entry.checkpoints[len(held.checkpoints):] if held is not None else entry.checkpoints
    history = read_metric_prefix(
        store, entry.recovery.metrics_prefix, completed=entry.recovery.pointer.completed_updates,
        until=last.metrics_prefix if last is not None else None,
    )
    known = frozenset(
        ref.sha256 for ref in tree_objects(store, last.validity)
    ) if last is not None and last.validity is not None else frozenset()
    verified = set(known)
    prefixes = {node.end_inclusive: ref for ref, node in history.chunks}
    for checkpoint in added:
        manifest = verify_method_checkpoint_content(store, checkpoint.pointer, checkpoint.content)
        if manifest.identity.request_id != entry.request.id:
            raise ValueError("Train checkpoint differs from the retained Train request")
        if manifest.validity != checkpoint.validity:
            raise ValueError("Train checkpoint validity differs from its exact transaction")
        if (
            manifest.metrics_prefix != checkpoint.metrics_prefix
            or checkpoint.metrics_prefix != prefixes.get(manifest.clock.completed_updates)
            or (last is None and history.chunks and history.chunks[0][1].start_exclusive != manifest.clock.segment_start)
        ):
            raise ValueError("Train checkpoint metric history differs from its exact transaction")
        if checkpoint.validity is not None:
            for ref in tree_objects(store, checkpoint.validity):
                if ref.sha256 not in verified:
                    store.verify_object(ref)
                    verified.add(ref.sha256)
    for _, node in history.chunks:
        store.verify_object(node.container)
    return _Added(
        history=history.references,
        roots=(entry.object_ref, *_publication_roots(added), *history.references),
        held=known,
    )


def extends(entry: TrainJobEntry, held: TrainJobEntry) -> bool:
    """Whether ``entry`` is ``held`` with zero or more later publications."""
    return (
        (entry.attempt, entry.request, entry.inputs, entry.binding)
        == (held.attempt, held.request, held.inputs, held.binding)
        and entry.checkpoints[:len(held.checkpoints)] == held.checkpoints
    )


def advance_train_job(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry) -> ContentObjectRef:
    """Advance the attempt's retained entry to ``entry``, which must extend what the Store holds.

    Only the publications that ``entry`` adds are verified, so one advance costs the same at
    every publication.
    """
    name = _job_ref(entry.attempt)
    with store._exclusive_lock():
        current = store.read_ref(name)
        if current is None:
            _verify_origin(store, entry)
            held, kept = None, ()
        else:
            closure = read_store_closure_ref(current)
            held_ref = _entry_ref(closure, None)
            held = TrainJobEntry.model_validate_json(store.get_object(held_ref))
            if not extends(entry, held):
                raise ValueError("Train attempt already has different retained custody")
            kept = closure.roots[len(_entry_closure(held_ref, held, ()).roots):]
        history = (*kept, *_verify_added(store, entry, held).history)
        ref = store.store_object(entry._canonical_bytes())
        replacement = _entry_closure(ref, entry, history).model_dump(mode="json")
        if current != replacement and not store.compare_and_swap_ref(name, expected=current, replacement=replacement):
            raise ValueError("Train attempt custody changed during its advance")
        return ref


def read_train_job(
    store: ImmutableArtifactBlobProvider, attempt: str, *, expected: ContentObjectRef | None = None,
) -> TrainJobEntry:
    """Read a committed job entry and authenticate the custody needed for Resume: its origin and every checkpoint."""
    return _read_train_job(store, attempt, expected, _verify_entry, history=True)


def read_train_job_entry(store: ImmutableArtifactBlobProvider, attempt: str) -> TrainJobEntry:
    """Read a committed job entry and authenticate it and its origin, but not its checkpoints.

    A reader verifies the checkpoints it uses, so the cost follows what it returns, not the lineage: the entry's
    metric history is not read either.
    """
    return _read_train_job(store, attempt, None, _verify_origin, history=False)


def read_named_train_job(store: ImmutableArtifactBlobProvider, attempt: str) -> TrainJobEntry:
    """Read the entry the Store names for ``attempt``, authenticating neither its origin nor its checkpoints: a reader
    verifies the checkpoints it returns."""
    return _read_train_job(store, attempt, None, lambda store, entry: None, history=False)


def held_train_attempt(store: ImmutableArtifactBlobProvider, request: str) -> str | None:
    """The attempt whose entry the Store holds as ``request``'s progress, if any."""
    raw = store.read_ref(_held_ref(request))
    if raw is None:
        return None
    return TrainJobEntry.model_validate_json(store.get_object(_entry_ref(read_store_closure_ref(raw), None))).attempt


def _read_train_job(
    store: ImmutableArtifactBlobProvider, attempt: str, expected: ContentObjectRef | None,
    verify: Callable[[ImmutableArtifactBlobProvider, TrainJobEntry], None], *, history: bool,
) -> TrainJobEntry:
    def section() -> TrainJobEntry | None:
        raw = store.read_ref(_job_ref(attempt))
        if raw is None:
            return None
        entry = _read_entry(store, read_store_closure_ref(raw), attempt, expected=expected, history=history)
        verify(store, entry)
        return entry

    if (entry := store.read_section(section)) is None:
        raise FileNotFoundError(f"No collected checkpoint for Train attempt {attempt!r}")
    return entry


def _held_ref(request: str) -> str:
    return f"held/{request}"


def hold_train_job(store: ImmutableArtifactBlobProvider, entry: TrainJobEntry) -> None:
    """Name a collected attempt's entry as its request's held progress.

    It replaces the held entry unless that one continues this attempt: an older attempt collected late does not
    displace its continuation.
    """
    with store._exclusive_lock():
        closure = store.read_ref(_job_ref(entry.attempt))
        if closure is None or _entry_ref(read_store_closure_ref(closure), None) != entry.object_ref:
            raise ValueError("Held Train progress differs from the attempt's retained custody")
        name = _held_ref(entry.request.id)
        current = store.read_ref(name)
        if current is not None:
            lineage = read_held_lineage(store, entry.request.id)
            if entry.attempt in (held.attempt for held in lineage[1:]):
                return
        if not store.compare_and_swap_ref(name, expected=current, replacement=closure):
            raise ValueError(f"Held Train progress changed during collection: {name}")


def _closure_entry(store: ImmutableArtifactBlobProvider, raw: dict) -> TrainJobEntry:
    closure = read_store_closure_ref(raw)
    entry = TrainJobEntry.model_validate_json(store.get_object(_entry_ref(closure, None)))
    return _read_entry(store, closure, entry.attempt, expected=None)


def read_held_lineage(store: ImmutableArtifactBlobProvider, request: str) -> tuple[TrainJobEntry, ...]:
    """The newest collected attempt's entry for a Train request, then the held entries of the attempts it continues.

    Empty when nothing is held. The cost follows the length of the lineage, not the Store.
    """
    from feedbax.persistence.canonical_train import StoredTrainBinding

    def section() -> tuple[dict[str, dict | None], list[TrainJobEntry]]:
        refs = {_held_ref(request): (raw := store.read_ref(_held_ref(request)))}
        if raw is None:
            return refs, []
        lineage = [_closure_entry(store, raw)]
        while (prior := StoredTrainBinding.model_validate_json(
            store.get_object(lineage[-1].binding),
        ).collected_resume) is not None:
            refs[_job_ref(prior)] = raw = store.read_ref(_job_ref(prior))
            if raw is None:
                break
            lineage.append(_closure_entry(store, raw))
        return refs, lineage

    while True:
        refs, lineage = store.read_section(section)
        if all(store.read_ref(name) == value for name, value in refs.items()):
            break
    if any(entry.request.id != request for entry in lineage):
        raise ValueError("Held Train progress names a different request")
    return tuple(lineage)


def held_train_subject(
    store: ImmutableArtifactBlobProvider, request: str, lineage: tuple[TrainJobEntry, ...], coordinates: tuple[int, ...],
) -> HeldTrainSubject:
    """Pin the requested updates of a request's held lineage (from ``read_held_lineage``) as retained checkpoints."""
    from feedbax.persistence.checkpoint_publication import read_retained_checkpoint
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content

    if not lineage:
        raise FileNotFoundError(f"No held checkpoint for Train request {request!r}")
    held = {
        checkpoint.pointer.completed_updates: (checkpoint, entry)
        for entry in reversed(lineage) for checkpoint in entry.checkpoints
    }
    if absent := [update for update in coordinates if update not in held]:
        raise FileNotFoundError(f"Updates {absent} of {request!r} are not held")
    sources = []
    for update in coordinates:
        checkpoint, entry = held[update]
        verify_method_checkpoint_content(store, checkpoint.pointer, checkpoint.content)
        members = {file.relative_path: file.object for file in store.get_tree(checkpoint.content.tree).files}
        source = CheckpointPublicationSource(
            pointer=checkpoint.pointer, transaction=members[checkpoint.pointer.manifest_relative_path],
            train_binding=entry.binding,
        )
        read_retained_checkpoint(store, source, entry.request)
        sources.append(source)
    return HeldTrainSubject(producer=lineage[0].request, checkpoints=tuple(sources))


def _entry_ref(closure: StoreClosureRef, expected: ContentObjectRef | None) -> ContentObjectRef:
    ref = closure.roots[0]
    if not isinstance(ref, ContentObjectRef):
        raise ValueError("Train job closure does not start with its binding object")
    if expected is not None and ref != expected:
        raise ValueError("Train job entry differs from the observed Store reference")
    return ref


def _read_entry(
    store: ImmutableArtifactBlobProvider, closure: StoreClosureRef, attempt: str,
    *, expected: ContentObjectRef | None, history: bool = True,
) -> TrainJobEntry:
    """Read the entry ``closure`` names; ``history=False`` leaves its metric history roots unread and unchecked."""
    ref = _entry_ref(closure, expected)
    data = store.get_object(ref)
    entry = TrainJobEntry.model_validate_json(data)
    if history:
        named = closure == _closure(store, ref, entry)
    else:
        own = _entry_closure(ref, entry, ())
        named = closure.include_ancestry == own.include_ancestry and closure.roots[:len(own.roots)] == own.roots
    if entry.attempt != attempt or not named or data != entry._canonical_bytes():
        raise ValueError("Train job entry differs from its named closure")
    return entry


def held_train_job_ref(store: ImmutableArtifactBlobProvider, attempt: str) -> ContentObjectRef | None:
    """The entry ``store`` holds for ``attempt``, without verifying its content."""
    raw = store.read_ref(_job_ref(attempt))
    return _entry_ref(read_store_closure_ref(raw), None) if raw is not None else None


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
