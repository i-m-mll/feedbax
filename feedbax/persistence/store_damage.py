"""Local observations of verified failures at canonical object addresses."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
import os
from typing import TYPE_CHECKING

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.refusal import OutputUnreadable
from feedbax.contracts.request_refs import Sha256
from feedbax._atomic import sync_directory
from feedbax.persistence._store_metadata import write_store_metadata

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


EVALUATION_DETAIL = "evaluation detail"
"""The verifier of an Evaluate manifest whose sound bytes the code cannot read as the result's detail. Only a detail
read that succeeds clears its observation; a byte check does not."""

_explicit_checks: ContextVar[frozenset[Path]] = ContextVar("explicit_store_checks", default=frozenset())
_quiet_reads: ContextVar[bool] = ContextVar("inspect_store_without_recording_damage", default=False)


class ObjectVerificationError(ArtifactBlobIntegrityError):
    """Stable canonical bytes disagree with the expected size or digest."""

    def __init__(
        self, detail: str, *, found_size: int, found_sha256: str | None = None,
    ) -> None:
        self.found_size = found_size
        self.found_sha256 = found_sha256
        super().__init__(detail)


class KnownDamage(ArtifactBlobIntegrityError):
    """An object needed by a reader has an outstanding verification failure."""

    def __init__(self, observation: DamageObservation) -> None:
        self.observation = observation
        super().__init__(observation.reason)


READ_FAILURES = (OSError, ObjectVerificationError, KnownDamage)
"""Failures of a Store read, rather than of the code reading the bytes it returned."""


class Unreadable(OSError):
    """A read of a job's input that failed because the Store's bytes of it are gone or damaged, naming the output.
    It is a Store read failure to every reader that handles one; a job ends with its refusal."""

    def __init__(self, refusal: OutputUnreadable) -> None:
        super().__init__(refusal.text())
        self.refusal = refusal


@contextmanager
def opening(producer: str, output: str) -> Iterator[None]:
    """Read ``producer``'s ``output`` as an input: a Store read that fails, or a failure raised for one, is
    `Unreadable`. One already raised for a narrower read passes unchanged."""
    try:
        yield
    except Unreadable:
        raise
    except Exception as error:
        cause: BaseException | None = error
        while cause is not None and not isinstance(cause, READ_FAILURES):
            cause = cause.__cause__
        if cause is None:
            raise
        raise Unreadable(OutputUnreadable(producer=producer, output=output)) from error


@contextmanager
def explicit_check(store: ImmutableArtifactBlobProvider) -> Iterator[None]:
    token = _explicit_checks.set(_explicit_checks.get() | {store.root})
    try:
        yield
    finally:
        _explicit_checks.reset(token)


@contextmanager
def inspect_without_recording() -> Iterator[None]:
    token = _quiet_reads.set(True)
    try:
        yield
    finally:
        _quiet_reads.reset(token)


class DamageObservation(StrictModel):
    expected: ContentObjectRef
    found: str
    verifier: str
    observed_at: datetime
    descriptor_sha256: Sha256 | None = None
    occurrence: tuple[str, ...] | None
    found_size: int | None = None
    found_sha256: Sha256 | None = None

    @property
    def reason(self) -> str:
        return f"Damaged {self.expected.object_id}: {self.found}"


def _path(store: ImmutableArtifactBlobProvider, digest: str) -> Path:
    from feedbax.persistence.artifact_custody import content_object_relative_path

    _, _, prefix, name = content_object_relative_path(digest).parts
    return store.root / "integrity" / prefix / name


def read_damage(store: ImmutableArtifactBlobProvider, digest: str) -> DamageObservation | None:
    from feedbax.persistence.artifact_custody import _read_store_document

    path = _path(store, digest)
    try:
        os.lstat(path)
    except FileNotFoundError:
        return None
    record = _read_store_document(path)
    if record is None:
        return None
    observation = DamageObservation.model_validate(record[1])
    if observation.expected.sha256 != digest:
        raise ArtifactBlobIntegrityError(f"Damage observation names a different object: {path}")
    return observation


def damaged_digests(store: ImmutableArtifactBlobProvider) -> tuple[str, ...]:
    """The digests of the objects with an outstanding observation, from the folder listing alone."""
    folder = store.root / "integrity"
    try:
        prefixes = sorted(os.listdir(folder))
    except FileNotFoundError:
        return ()
    # A crashed metadata write leaves its temporary file beside the records.
    return tuple(
        digest for prefix in prefixes if not prefix.startswith(".")
        for digest in sorted(os.listdir(folder / prefix)) if not digest.startswith(".")
    )


_removals: dict[Path, dict[str, frozenset[str]]] = {}
"""Per Store, the digests each retirement record read in this process removed, by the record's ref name. A record is
immutable, so it is read once; an entry goes when its record's ref does."""


def removed_missing(store: ImmutableArtifactBlobProvider, digests: Collection[str]) -> frozenset[str]:
    """Those of ``digests``, each of an object a read found missing, that a retirement record lists as removed. Such an
    object's absence is not damage: no observation of it is written, and none already written is listed.

    It reads the retirement records alone, without recording what their reads find and without taking a lock, so
    that a read of the Store under its lock, or within a summary sync, can ask it. A record that cannot be read
    raises."""
    if not digests:
        return frozenset()
    from feedbax.persistence.retirement import retirement_record
    from feedbax.persistence.store_snapshot import RETIRED_REFS

    try:
        names = {name for name in os.listdir(store.root / "refs" / RETIRED_REFS) if not name.startswith(".")}
    except FileNotFoundError:
        return frozenset()
    read = _removals.setdefault(store.root, {})
    for name in read.keys() - names:
        read.pop(name, None)
    with inspect_without_recording():
        for name in sorted(names - read.keys()):
            if (record := retirement_record(store, name)) is not None:
                read[name] = frozenset(ref.sha256 for ref in (*record.plan.objects, *record.plan.unreferenced))
    wanted = frozenset(digests)
    return frozenset(digest for removed in list(read.values()) for digest in removed & wanted)


def _outstanding(
    store: ImmutableArtifactBlobProvider, observations: Collection[DamageObservation],
) -> tuple[DamageObservation, ...]:
    removed = removed_missing(store, {item.expected.sha256 for item in observations if item.occurrence is None})
    return tuple(
        item for item in observations if not (item.occurrence is None and item.expected.sha256 in removed)
    )


def outstanding_digests(store: ImmutableArtifactBlobProvider) -> frozenset[str]:
    """The digests of the objects with an outstanding observation: every observation but one of an object a retirement
    removed that found it missing."""
    return frozenset(item.expected.sha256 for item in damage_records(store))


def damage_records(store: ImmutableArtifactBlobProvider) -> tuple[DamageObservation, ...]:
    """Every outstanding observation, by object address, without reading the objects."""
    return _outstanding(store, _observations(store))


def stale_records(store: ImmutableArtifactBlobProvider) -> tuple[str, ...]:
    """The digests of the observations written that are not outstanding, which a verifying check clears."""
    observations = _observations(store)
    outstanding = {item.expected.sha256 for item in _outstanding(store, observations)}
    return tuple(item.expected.sha256 for item in observations if item.expected.sha256 not in outstanding)


def _observations(store: ImmutableArtifactBlobProvider) -> tuple[DamageObservation, ...]:
    return tuple(
        observation for digest in damaged_digests(store) if (observation := read_damage(store, digest)) is not None
    )


def record_damage(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, error: Exception,
    *, verifier: str, descriptor_sha256: str | None = None,
) -> None:
    """Record a failure; the Store lock is held for it."""
    with store._exclusive_lock(create=False):
        _record_damage(store, ref, error, verifier=verifier, descriptor_sha256=descriptor_sha256)


def _record_damage(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, error: Exception,
    *, verifier: str, descriptor_sha256: str | None,
) -> None:
    from feedbax.persistence.artifact_custody import _encode_store_document

    previous = read_damage(store, ref.sha256)
    if descriptor_sha256 is None and previous is not None:
        descriptor_sha256 = previous.descriptor_sha256
    current = occurrence(store, ref)
    observation = DamageObservation(
        expected=ref, found=str(error), verifier=verifier, observed_at=datetime.now(UTC),
        descriptor_sha256=descriptor_sha256,
        occurrence=tuple(map(str, current)) if current is not None else None,
        found_size=error.found_size if isinstance(error, ObjectVerificationError) else None,
        found_sha256=error.found_sha256 if isinstance(error, ObjectVerificationError) else None,
    )
    store.journal(f"integrity/{ref.sha256}")
    write_store_metadata(
        store.root, _path(store, ref.sha256),
        _encode_store_document(observation.model_dump(mode="json")),
        error_factory=ArtifactBlobIntegrityError,
    )


def clear_damage(store: ImmutableArtifactBlobProvider, digest: str) -> None:
    """Remove a settled observation; the Store lock is held for it."""
    path = _path(store, digest)
    with store._exclusive_lock(create=False):
        if read_damage(store, digest) is None:
            return
        store.journal(f"integrity/{digest}")
        try:
            path.unlink()
        except FileNotFoundError:
            return
        sync_directory(path.parent)


def checking_explicitly(store: ImmutableArtifactBlobProvider) -> bool:
    """Whether an explicit check of ``store`` is running, which reads every object it names whatever was read before."""
    return store.root in _explicit_checks.get()


def require_sound(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> None:
    if checking_explicitly(store):
        return
    if observation := read_damage(store, ref.sha256):
        raise KnownDamage(observation)


def occurrence(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> tuple[int, ...] | None:
    from feedbax.persistence.artifact_custody import _file_state

    try:
        return _file_state(store.object_path(ref).lstat())
    except FileNotFoundError:
        return None


def observe_failure(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, before: tuple[int, ...] | None,
    error: Exception, *, verifier: str, descriptor_sha256: str | None = None,
) -> None:
    if _quiet_reads.get() or store.recorded:
        return
    if before is None and removed_missing(store, (ref.sha256,)):
        return
    with store._exclusive_lock(create=False):
        if occurrence(store, ref) == before:
            record_damage(store, ref, error, verifier=verifier, descriptor_sha256=descriptor_sha256)


def observe_unreadable(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, error: Exception) -> None:
    """Record that the sound bytes of ``ref`` cannot be read as an Evaluate's detail.

    Every read the failure made succeeded, so it does not depend on a writer racing the reader, and a read outside
    the Store lock records it too. A Store reached through a record records nothing.
    """
    if store.recorded:
        return
    with store._exclusive_lock(create=False):
        if occurrence(store, ref) is not None:
            record_damage(store, ref, error, verifier=EVALUATION_DETAIL)
