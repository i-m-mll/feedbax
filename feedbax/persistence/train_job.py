"""A Train attempt's publications: one small object per checkpoint, each naming the publication before it.

``jobs/<attempt>`` and ``held/<request>`` name the newest publication; a walk follows ``previous`` to the attempt's
first publication, then the attempt's ``resumed``, so one chain is a Train's whole lineage.
"""

from __future__ import annotations

import re
from itertools import islice
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from feedbax.contracts.artifact_custody import (
    ContentBinding, ContentObjectRef, ContentTreeRef, StoreTransferProgress,
)
from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.effective_success import Bindings, RequestObject, Success, last_checkpoint
from feedbax.contracts.store_closure import PublicationRoot, StoreClosureRef, read_store_closure_ref
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_metrics import read_metric_prefix

if TYPE_CHECKING:
    from feedbax.persistence.store_sync import StoreEndpoint


class TrainJobCheckpoint(StrictModel):
    """What one publication adds: the Model at an update, its validity tree, and the metric prefix to that update."""

    pointer: CheckpointLatestPointer
    content: ContentBinding
    validity: ContentTreeRef | None = Field(default=None, exclude_if=lambda value: value is None)
    metrics_prefix: ContentObjectRef | None = Field(default=None, exclude_if=lambda value: value is None)


class TrainAttempt(StrictModel):
    """What every publication of one Train attempt shares, stored once per attempt."""

    attempt: str
    request: RequestObject
    inputs: Bindings
    binding: ContentObjectRef
    """The exact bytes of the attempt's ``binding.json``."""
    resumed: ContentObjectRef | None = Field(default=None, exclude_if=lambda value: value is None)
    """The publication of an earlier attempt of the request that this attempt resumed from."""

    @model_validator(mode="after")
    def train_request(self) -> TrainAttempt:
        if not self.request.id.startswith("train:"):
            raise ValueError("A Train attempt names a request that is no Train")
        return self


class TrainPublication(StrictModel):
    """One checkpoint a Train attempt published, after ``previous``, the publication before it in the attempt; the
    attempt's first has none."""

    attempt: ContentObjectRef
    previous: ContentObjectRef | None = Field(default=None, exclude_if=lambda value: value is None)
    checkpoint: TrainJobCheckpoint


@dataclass(frozen=True)
class TrainJob:
    """A publication as read, with its attempt: the newest of an attempt is what a Resume continues from."""

    ref: ContentObjectRef
    publication: TrainPublication
    header: TrainAttempt

    @property
    def attempt(self) -> str:
        return self.header.attempt

    @property
    def request(self) -> RequestObject:
        return self.header.request

    @property
    def inputs(self) -> Bindings:
        return self.header.inputs

    @property
    def binding(self) -> ContentObjectRef:
        return self.header.binding

    @property
    def recovery(self) -> TrainJobCheckpoint:
        return self.publication.checkpoint

    @property
    def previous(self) -> ContentObjectRef | None:
        """The publication before this one in its lineage: in its attempt, or the one its attempt resumed from."""
        return self.publication.previous or self.header.resumed

    @property
    def object_ref(self) -> ContentObjectRef:
        return self.ref


def _canonical(model: StrictModel) -> bytes:
    return canonical_json_v2_bytes(model.model_dump(mode="json"))


def _job_ref(attempt: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", attempt) is None:
        raise ValueError("Train attempt must be a single identifier")
    return f"jobs/{attempt}"


def _held_ref(request: str) -> str:
    return f"held/{request}"


def publication_ref(tip: ContentObjectRef) -> StoreClosureRef:
    """The value of a ref that names ``tip`` as its attempt's or request's newest publication."""
    return StoreClosureRef(roots=(PublicationRoot(publication=tip),), include_ancestry=True)


def _named(tip: ContentObjectRef) -> dict:
    return publication_ref(tip).model_dump(mode="json")


def named_publication(value: dict) -> ContentObjectRef:
    roots = read_store_closure_ref(value).roots
    if len(roots) != 1 or not isinstance(root := roots[0], PublicationRoot):
        raise ValueError("A Train ref names no publication")
    return root.publication


def _read[T: StrictModel](store: ImmutableArtifactBlobProvider, kind: type[T], ref: ContentObjectRef) -> T:
    raw = store.get_object(ref)
    model = kind.model_validate_json(raw)
    if _canonical(model) != raw:
        raise ValueError(f"{kind.__name__} is not canonical")
    return model


def write_attempt_header(store: ImmutableArtifactBlobProvider, header: TrainAttempt) -> ContentObjectRef:
    return store.store_object(_canonical(header))


def write_publication(store: ImmutableArtifactBlobProvider, publication: TrainPublication) -> ContentObjectRef:
    return store.store_object(_canonical(publication))


def read_publication(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> TrainJob:
    publication = read_publication_object(store, ref)
    header = read_attempt_header(store, publication.attempt)
    if publication.checkpoint.pointer.run_id != header.attempt:
        raise ValueError("A Train publication names a checkpoint of another attempt")
    return TrainJob(ref, publication, header)


def publications(
    store: ImmutableArtifactBlobProvider, tip: ContentObjectRef, *, until: ContentObjectRef | None = None,
) -> Iterator[TrainJob]:
    """The chain from ``tip``, newest first, stopping before ``until``. Within one attempt updates increase; an
    attempt's first publication follows the one it resumed from, of the same request."""
    ref: ContentObjectRef | None = tip
    newer: TrainJob | None = None
    while ref is not None and ref != until:
        job = read_publication(store, ref)
        if newer is not None and (
            job.request.id != newer.request.id
            or (job.attempt == newer.attempt) != (newer.publication.previous is not None)
            or (job.attempt == newer.attempt
                and job.recovery.pointer.completed_updates >= newer.recovery.pointer.completed_updates)
            or job.recovery.pointer.completed_updates > newer.recovery.pointer.completed_updates
        ):
            raise ValueError("A Train publication's previous is not an earlier publication of its lineage")
        yield job
        newer, ref = job, job.previous
    if ref != until:
        raise ValueError("A Train publication chain does not reach its held publication")


def attempt_publications(store: ImmutableArtifactBlobProvider, tip: ContentObjectRef) -> Iterator[TrainJob]:
    """The publications of ``tip``'s attempt up to ``tip``, newest first."""
    for job in publications(store, tip):
        yield job
        if job.publication.previous is None:
            return


def _resumed(store: ImmutableArtifactBlobProvider, header: TrainAttempt) -> TrainJob | None:
    """The publication ``header``'s attempt resumed from, which must be of the same request."""
    if header.resumed is None:
        return None
    job = read_publication(store, header.resumed)
    if job.request.id != header.request.id:
        raise ValueError("A Train attempt resumed from a publication of another request")
    return job


def _lineage_attempts(store: ImmutableArtifactBlobProvider, tip: ContentObjectRef) -> Iterator[str]:
    """The attempts of ``tip``'s lineage, newest first, reading one publication of each."""
    ref: ContentObjectRef | None = tip
    while ref is not None:
        header = read_publication(store, ref).header
        yield header.attempt
        ref = header.resumed


@dataclass(frozen=True)
class PublicationParts:
    """What one publication holds beyond the publication before it: itself, the metric chunks after the previous
    publication's prefix, and its checkpoint's content and validity trees."""

    objects: tuple[ContentObjectRef, ...]
    trees: tuple[ContentTreeRef, ...]


def publication_parts(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, publication: TrainPublication,
    before: ContentObjectRef | None,
) -> PublicationParts:
    """What the publication at ``ref`` holds beyond the one before it, whose metric prefix is ``before``."""
    checkpoint = publication.checkpoint
    history = read_metric_prefix(
        store, checkpoint.metrics_prefix, completed=checkpoint.pointer.completed_updates, until=before,
    )
    trees = (checkpoint.content.tree,) if checkpoint.validity is None else (checkpoint.content.tree, checkpoint.validity)
    return PublicationParts((ref, *history.references), trees)


def attempt_parts(
    ref: ContentObjectRef, header: TrainAttempt,
) -> tuple[tuple[ContentObjectRef, ...], tuple[ContentObjectRef, ...]]:
    """What the attempt header at ``ref`` holds, once for every publication of its attempt: itself, its request and
    documents and its binding; and the producer receipts its inputs bound."""
    return (ref, header.request.object, *header.request.documents, header.binding), _origins(header)


def read_publication_object(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> TrainPublication:
    """The publication at ``ref``, without its attempt header."""
    return _read(store, TrainPublication, ref)


def read_attempt_header(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> TrainAttempt:
    return _read(store, TrainAttempt, ref)


def _origins(header: TrainAttempt) -> tuple[ContentObjectRef, ...]:
    return tuple({
        member.selection.receipt.sha256: member.selection.receipt
        for members in header.inputs.values() for member in members if member.selection is not None
    }.values())


def _verify_origin(store: ImmutableArtifactBlobProvider, header: TrainAttempt) -> None:
    from feedbax.persistence.canonical_train import StoredTrainBinding

    SuccessView(store).verify_bindings(header.request, header.inputs)
    if StoredTrainBinding.model_validate_json(store.get_object(header.binding)).request_id != header.request.id:
        raise ValueError("Train binding differs from the retained Train request")


def _verify_added(
    store: ImmutableArtifactBlobProvider, header: TrainAttempt, added: Sequence[TrainJobCheckpoint],
    last: TrainJobCheckpoint | None,
) -> None:
    """Verify the checkpoints ``added`` after ``last``, each object once; what ``last`` names is held already."""
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content
    from feedbax.persistence.receipt_content import tree_objects

    updates = [checkpoint.pointer.completed_updates for checkpoint in added]
    if (
        not added or any(checkpoint.pointer.run_id != header.attempt for checkpoint in added)
        or updates != sorted(set(updates))
        or (last is not None and (
            updates[0] < last.pointer.completed_updates
            or (last.pointer.run_id == header.attempt and updates[0] == last.pointer.completed_updates)
        ))
    ):
        raise ValueError("Train progress does not name ordered publications of the exact attempt")
    newest = added[-1]
    history = read_metric_prefix(
        store, newest.metrics_prefix, completed=newest.pointer.completed_updates,
        until=last.metrics_prefix if last is not None else None,
    )
    known = frozenset(
        ref.sha256 for ref in tree_objects(store, last.validity)
    ) if last is not None and last.validity is not None else frozenset()
    verified = set(known)
    prefixes: dict[int, ContentObjectRef | None] = {node.end_inclusive: ref for ref, node in history.chunks}
    if last is not None:
        prefixes.setdefault(last.pointer.completed_updates, last.metrics_prefix)
    for checkpoint in added:
        manifest = verify_method_checkpoint_content(store, checkpoint.pointer, checkpoint.content)
        if manifest.identity.request_id != header.request.id:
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


def advance_train_job(
    store: ImmutableArtifactBlobProvider, held: TrainJob | TrainAttempt, added: Sequence[TrainJobCheckpoint],
) -> ContentObjectRef:
    """Publish ``added`` after ``held``, the attempt's newest publication, or as the first of attempt ``held``.

    Only ``added`` is verified and written, one object per checkpoint and one ref, so a publication costs the same
    however many the attempt holds.
    """
    previous: ContentObjectRef | None
    if isinstance(held, TrainAttempt):
        header, previous, expected = held, None, None
        last = resumed.recovery if (resumed := _resumed(store, held)) is not None else None
    else:
        header, previous, last, expected = held.header, held.ref, held.recovery, held.ref
    name = _job_ref(header.attempt)
    with store._exclusive_lock():
        current = store.read_ref(name)
        if (named_publication(current) if current is not None else None) != expected:
            raise ValueError("Train attempt custody changed during its advance")
        if isinstance(held, TrainAttempt):
            _verify_origin(store, header)
            attempt = write_attempt_header(store, header)
        else:
            attempt = held.publication.attempt
        _verify_added(store, header, added, last)
        published = []
        for checkpoint in added:
            publication = TrainPublication(attempt=attempt, previous=previous, checkpoint=checkpoint)
            previous = write_publication(store, publication)
            published.append((previous, publication))
        assert previous is not None
        if not store.compare_and_swap_ref(name, expected=current, replacement=_named(previous)):
            raise ValueError("Train attempt custody changed during its advance")
    _record(attempt, header, published)
    return previous


def _record(
    header_ref: ContentObjectRef, header: TrainAttempt, published: Sequence[tuple[ContentObjectRef, TrainPublication]],
) -> None:
    """Index publications in the summaries record as they are written or collected."""
    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    ReceiptSummaries.studio().record(header_ref, header, published)


@dataclass(frozen=True)
class Additions:
    """What a Store's newest publication of an attempt adds to the newest a destination holds."""

    newest: TrainJob
    added: tuple[TrainJob, ...]
    """The publications after ``last``, oldest first."""
    last: TrainJob | None
    """The publication ``added`` follows: the held one, the one the attempt resumed from, or None."""
    held: ContentObjectRef | None


def train_additions(
    store: ImmutableArtifactBlobProvider, tip: ContentObjectRef, attempt: str, request: str,
    held: ContentObjectRef | None,
) -> Additions:
    """The publications of ``attempt`` from ``tip`` back to ``held``, which they must extend."""
    added: list[TrainJob] = []
    last: TrainJob | None = None
    for job in attempt_publications(store, tip):
        if job.ref == held:
            last = job
            break
        added.append(job)
    newest = added[0] if added else last
    if newest is None or newest.attempt != attempt or newest.request.id != request:
        raise ValueError("Collected Train binding differs from the mirrored request")
    if held is not None and last is None:
        raise ValueError("Collected Train progress does not extend the held progress of its attempt")
    if last is None:
        last = _resumed(store, newest.header)
    return Additions(newest, tuple(reversed(added)), last, held)


def verify_additions(store: ImmutableArtifactBlobProvider, additions: Additions) -> None:
    """Verify what ``additions`` adds: its origin too when nothing of the attempt was held."""
    if not additions.added:
        return
    if additions.held is None:
        _verify_origin(store, additions.newest.header)
    _verify_added(
        store, additions.newest.header, tuple(job.recovery for job in additions.added),
        additions.last.recovery if additions.last is not None else None,
    )


def addition_roots(
    store: ImmutableArtifactBlobProvider, additions: Additions,
) -> tuple[tuple[ContentObjectRef | ContentTreeRef, ...], frozenset[str]]:
    """The roots of what ``additions`` adds to the publication a destination holds, with the attempt's shared objects
    when it holds none of the attempt, and the objects of that publication's validity tree, which it holds already."""
    from feedbax.persistence.receipt_content import tree_objects

    last = additions.last.recovery if additions.last is not None else None
    newest = additions.newest.recovery
    history = read_metric_prefix(
        store, newest.metrics_prefix, completed=newest.pointer.completed_updates,
        until=last.metrics_prefix if last is not None else None,
    )
    roots: list[ContentObjectRef | ContentTreeRef] = (
        list(attempt_parts(additions.newest.publication.attempt, additions.newest.header)[0]) if additions.held is None and additions.added else []
    )
    for job in additions.added:
        roots.extend((job.ref, job.recovery.content.tree))
        if job.recovery.validity is not None:
            roots.append(job.recovery.validity)
    held = frozenset(
        ref.sha256 for ref in tree_objects(store, last.validity)
    ) if last is not None and last.validity is not None else frozenset()
    return (*roots, *history.references), held


def admit_train_job(
    store: ImmutableArtifactBlobProvider, tip: ContentObjectRef, attempt: str, request: str,
) -> TrainJob:
    """Name ``tip``, whose objects ``store`` holds, as ``attempt``'s newest publication, verifying what the attempt
    published after the newest publication ``store`` held for it: its origin too when it held none."""
    name = _job_ref(attempt)
    with store._exclusive_lock():
        current = store.read_ref(name)
        additions = train_additions(store, tip, attempt, request, named_publication(current) if current is not None else None)
        verify_additions(store, additions)
        if additions.added and not store.compare_and_swap_ref(name, expected=current, replacement=_named(tip)):
            raise ValueError("Train attempt custody changed during its collection")
    if additions.added:
        _record(
            additions.newest.publication.attempt, additions.newest.header,
            tuple((job.ref, job.publication) for job in additions.added),
        )
    return additions.newest


def _verify_recovery(store: ImmutableArtifactBlobProvider, job: TrainJob) -> None:
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content

    _verify_origin(store, job.header)
    manifest = verify_method_checkpoint_content(store, job.recovery.pointer, job.recovery.content)
    if manifest.identity.request_id != job.request.id:
        raise ValueError("Train checkpoint differs from the retained Train request")


def read_train_job(
    store: ImmutableArtifactBlobProvider, attempt: str, *, expected: ContentObjectRef | None = None,
) -> TrainJob:
    """Read an attempt's newest publication and authenticate what a Resume needs: its origin and its checkpoint."""
    def section() -> TrainJob | None:
        job = read_named_train_job(store, attempt)
        if job is not None:
            if expected is not None and job.ref != expected:
                raise ValueError("Train job entry differs from the observed Store reference")
            _verify_recovery(store, job)
        return job

    if (job := store.read_section(section)) is None:
        raise FileNotFoundError(f"No collected checkpoint for Train attempt {attempt!r}")
    return job


def read_named_train_job(store: ImmutableArtifactBlobProvider, attempt: str) -> TrainJob | None:
    """The newest publication the Store names for ``attempt``, authenticating neither its origin nor its checkpoint: a
    reader verifies the checkpoints it returns. None when the Store collected no checkpoint of ``attempt``, as for an
    attempt lost or interrupted before its first."""
    raw = store.read_ref(_job_ref(attempt))
    if raw is None:
        return None
    job = read_publication(store, named_publication(raw))
    if job.attempt != attempt:
        raise ValueError("Train job entry differs from its named attempt")
    return job


def held_train_job_ref(store: ImmutableArtifactBlobProvider, attempt: str) -> ContentObjectRef | None:
    """The newest publication ``store`` holds for ``attempt``, without verifying its content."""
    raw = store.read_ref(_job_ref(attempt))
    return named_publication(raw) if raw is not None else None


def attempt_checkpoints(store: ImmutableArtifactBlobProvider, job: TrainJob) -> tuple[TrainJobCheckpoint, ...]:
    """The checkpoints ``job``'s attempt published up to ``job``, oldest first."""
    return tuple(reversed([item.recovery for item in attempt_publications(store, job.ref)]))


def published_at(store: ImmutableArtifactBlobProvider, run_id: str, transaction_id: str, manifest_sha256: str) -> TrainJob:
    """The publication of attempt ``run_id``'s checkpoint of ``transaction_id``, in its attempt's chain."""
    job = read_named_train_job(store, run_id)
    if job is not None:
        for item in attempt_publications(store, job.ref):
            pointer = item.recovery.pointer
            if (pointer.transaction_id, pointer.manifest_sha256) == (transaction_id, manifest_sha256):
                return item
    raise ValueError("The checkpoint a Train attempt resumed from is not in its predecessor's publications")


def attempt_start(store: ImmutableArtifactBlobProvider, receipt: Success) -> int:
    """The update the Train attempt of ``receipt`` started from: its segment's start, or the update of the checkpoint
    it resumed from."""
    if (last := last_checkpoint(receipt)) is None:
        raise ValueError("The Train receipt has no final update coordinate")
    recovery = receipt.recovery
    if recovery is None:
        return last.occurrence.clock.segment_start
    return published_at(
        store, recovery.run_id, recovery.transaction_id, recovery.manifest_sha256,
    ).recovery.pointer.completed_updates


def held_train_attempt(store: ImmutableArtifactBlobProvider, request: str) -> str | None:
    """The attempt whose newest publication the Store holds as ``request``'s progress, if any."""
    tip = held_train_tip(store, request)
    return read_publication(store, tip).attempt if tip is not None else None


def held_train_tip(store: ImmutableArtifactBlobProvider, request: str) -> ContentObjectRef | None:
    """The publication the Store holds as ``request``'s progress, if any."""
    raw = store.read_ref(_held_ref(request))
    return named_publication(raw) if raw is not None else None


def hold_train_job(store: ImmutableArtifactBlobProvider, job: TrainJob) -> None:
    """Name a collected attempt's newest publication as its request's held progress.

    It replaces the held publication unless that one continues this attempt: an older attempt collected late does not
    displace its continuation. The held lineage is read one publication per attempt.
    """
    with store._exclusive_lock():
        if held_train_job_ref(store, job.attempt) != job.ref:
            raise ValueError("Held Train progress differs from the attempt's retained custody")
        name = _held_ref(job.request.id)
        current = store.read_ref(name)
        if current is not None and job.attempt in islice(_lineage_attempts(store, named_publication(current)), 1, None):
            return
        if not store.compare_and_swap_ref(name, expected=current, replacement=_named(job.ref)):
            raise ValueError(f"Held Train progress changed during collection: {name}")


def collect_train_job(
    source: StoreEndpoint, destination: ImmutableArtifactBlobProvider,
    *, attempt: str, request_id: str, expected: ContentObjectRef | None = None,
    progress: Callable[[StoreTransferProgress], None] | None = None,
) -> TrainJob:
    """Advance ``destination``'s publications of ``attempt`` to the source's newest, or to exactly ``expected``.

    Only what the held publication does not already name is transferred and verified.
    """
    from feedbax.persistence.store_sync import _collect_train_job

    return _collect_train_job(
        source, destination, attempt=attempt, request_id=request_id, expected=expected, progress=progress,
    )
