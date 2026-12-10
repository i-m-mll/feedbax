"""Transactional retention records (roots, holds and leases) for the canonical CAS."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from feedbax.contracts.artifact_custody import (
    ArtifactBlobCustodyError,
    ArtifactBlobIntegrityError,
    ContentHoldRecord,
    ContentLeaseRecord,
    ContentObjectRef,
    ContentRetentionIndex,
    ContentRetentionTarget,
    ContentRootRecord,
)
from feedbax.contracts.canonical_json import canonical_json_v1_bytes
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.persistence._store_metadata import (
    ensure_store_directory,
    write_store_metadata,
)

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


class ContentRetentionError(ValueError):
    """Retention state is invalid, ambiguous, or conflicts with an existing record."""


_ensure_store_directory = partial(ensure_store_directory, error_factory=ContentRetentionError)
_write_new_or_replace = partial(write_store_metadata, error_factory=ContentRetentionError)


def _index_path(provider: ImmutableArtifactBlobProvider) -> Path:
    return provider.root / "retention" / "index.json"


def _read_index(provider: ImmutableArtifactBlobProvider) -> ContentRetentionIndex:
    path = _index_path(provider)
    try:
        before = path.lstat()
    except FileNotFoundError:
        return ContentRetentionIndex()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ContentRetentionError("retention index must be one regular file")
    raw = path.read_bytes()
    after = path.lstat()
    if (before.st_dev, before.st_ino, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
    ):
        raise ArtifactBlobIntegrityError("retention index identity changed during read")
    try:
        payload = strict_json_loads(raw.decode("utf-8"), ref=str(path))
        from feedbax.contracts.migrations import migrate_structured_spec_payload

        migrated = migrate_structured_spec_payload(
            "ContentRetentionIndex",
            payload,
            path=str(path),
        )
        index = ContentRetentionIndex.model_validate(migrated.payload)
    except Exception as exc:
        raise ContentRetentionError(f"retention index is corrupt or unsupported: {exc}") from exc
    if raw != canonical_json_v1_bytes(payload):
        raise ContentRetentionError("retention index is not canonical")
    return index


def _write_index(provider: ImmutableArtifactBlobProvider, index: ContentRetentionIndex) -> None:
    _write_new_or_replace(
        provider.root,
        _index_path(provider),
        canonical_json_v1_bytes(index.model_dump(mode="json")),
    )


def _replace_record(
    index: ContentRetentionIndex, field: str, record: object, key: str
) -> ContentRetentionIndex:
    records = list(getattr(index, field))
    for position, current in enumerate(records):
        if getattr(current, key) == getattr(record, key):
            if current == record:
                return index
            records[position] = record
            break
    else:
        records.append(record)
    records.sort(key=lambda value: getattr(value, key))
    return index.model_copy(update={field: tuple(records), "generation": index.generation + 1})


def _target_objects(
    provider: ImmutableArtifactBlobProvider,
    target: ContentRetentionTarget,
) -> Iterator[ContentObjectRef]:
    if target.ref_kind == "object":
        assert target.object is not None
        yield target.object
    elif target.ref_kind == "tree":
        assert target.tree is not None
        tree = provider.get_tree(target.tree)
        yield target.tree.descriptor
        yield from (member.object for member in tree.files)
    else:
        assert target.manifest is not None
        resolved = provider._resolve_manifest_ref(target.manifest.kind, target.manifest.id)
        if resolved != target.manifest:
            raise ContentRetentionError(
                f"manifest retention target identity drifted: {target.manifest.ref}"
            )
        yield resolved.object


def _validate_targets(
    provider: ImmutableArtifactBlobProvider,
    targets: tuple[ContentRetentionTarget, ...],
) -> set[str]:
    digests: set[str] = set()
    for target in targets:
        for ref in _target_objects(provider, target):
            provider.verify_object(ref)
            digests.add(ref.sha256)
    return digests


def _active_roots(index: ContentRetentionIndex, root_ids: tuple[str, ...]) -> tuple[ContentRootRecord, ...]:
    if index.pending_gc is not None:
        raise ContentRetentionError("recover the pending GC generation before verifying roots")
    wanted = set(root_ids)
    active = {
        root.root_id: root for root in index.roots
        if root.root_id in wanted and not root.released and root.domain == "canonical"
    }
    try:
        return tuple(active[root_id] for root_id in root_ids)
    except KeyError as error:
        raise ContentRetentionError(f"active retention root is unavailable: {error.args[0]}") from error


def read_active_roots(
    provider: ImmutableArtifactBlobProvider, root_ids: tuple[str, ...],
) -> tuple[ContentRootRecord, ...]:
    """Read active retention metadata for a caller that authenticates selected data."""
    return provider.read_section(lambda: _active_roots(_read_index(provider), root_ids))


def require_active_root(
    provider: ImmutableArtifactBlobProvider, root_id: str,
) -> ContentRootRecord:
    """Verify one active canonical root and its retained objects without changing it."""
    with provider._exclusive_lock():
        (root,) = _active_roots(_read_index(provider), (root_id,))
        _validate_targets(provider, root.targets)
        return root


def register_roots(
    provider: ImmutableArtifactBlobProvider,
    roots: Iterable[ContentRootRecord],
) -> None:
    """Register exact durable roots in one transaction; a reused ID must carry identical meaning."""
    roots = tuple(roots)
    for root in roots:
        if root.released:
            raise ContentRetentionError("new roots must be active")
        if root.domain != "canonical":
            raise ContentRetentionError(
                "remote attempt caches are non-authoritative and cannot be roots"
            )
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError("recover the pending GC generation before changing roots")
        known = {item.root_id: item for item in index.roots}
        added = {}
        for root in roots:
            _validate_targets(provider, root.targets)
            existing = known.get(root.root_id, added.get(root.root_id))
            if existing is None:
                added[root.root_id] = root
            elif existing != root:
                raise ContentRetentionError(
                    f"root ID already has different exact content: {root.root_id}"
                )
        if added:
            _write_index(provider, index.model_copy(update={
                "roots": tuple(sorted((*index.roots, *added.values()), key=lambda item: item.root_id)),
                "generation": index.generation + 1,
            }))


def set_run_state(
    provider: ImmutableArtifactBlobProvider,
    root_id: str,
    *,
    nonterminal: bool,
    restartable: bool,
) -> ContentRootRecord:
    """Update explicit run liveness without deriving it from elapsed time."""
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError("recover the pending GC generation before changing roots")
        current = next((item for item in index.roots if item.root_id == root_id), None)
        if current is None or current.root_kind != "run" or current.released:
            raise ContentRetentionError(f"active run root is unavailable: {root_id}")
        updated_record = current.model_copy(
            update={"nonterminal": nonterminal, "restartable": restartable}
        )
        updated = _replace_record(index, "roots", updated_record, "root_id")
        if updated != index:
            _write_index(provider, updated)
        return updated_record


def release_root(provider: ImmutableArtifactBlobProvider, root_id: str) -> ContentRootRecord:
    """Explicitly release a terminal, non-restartable root."""
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError("recover the pending GC generation before changing roots")
        current = next((item for item in index.roots if item.root_id == root_id), None)
        if current is None:
            raise ContentRetentionError(f"root is unavailable: {root_id}")
        if current.nonterminal or current.restartable:
            raise ContentRetentionError("nonterminal or restartable run roots cannot be released")
        released = current.model_copy(update={"released": True})
        updated = _replace_record(index, "roots", released, "root_id")
        if updated != index:
            _write_index(provider, updated)
        return released


def place_hold(
    provider: ImmutableArtifactBlobProvider,
    hold: ContentHoldRecord,
) -> ContentHoldRecord:
    """Place one explicit scientific or owner hold."""
    if hold.released:
        raise ContentRetentionError("new holds must be active")
    if hold.domain != "canonical":
        raise ContentRetentionError("remote attempt caches cannot become authoritative holds")
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError("recover the pending GC generation before changing holds")
        _validate_targets(provider, hold.targets)
        existing = next((item for item in index.holds if item.hold_id == hold.hold_id), None)
        if existing is not None and existing != hold:
            raise ContentRetentionError(
                f"hold ID already has different exact content: {hold.hold_id}"
            )
        updated = _replace_record(index, "holds", hold, "hold_id")
        if updated != index:
            _write_index(provider, updated)
        return hold


def release_hold(provider: ImmutableArtifactBlobProvider, hold_id: str) -> ContentHoldRecord:
    """Release one exact hold idempotently."""
    return _release_record(provider, "holds", "hold_id", hold_id)


def acquire_lease(
    provider: ImmutableArtifactBlobProvider,
    lease: ContentLeaseRecord,
) -> ContentLeaseRecord:
    """Acquire an exact lease under the same lock used to mark GC candidates."""
    if lease.released:
        raise ContentRetentionError("new leases must be active")
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError(
                "recover the pending GC generation before acquiring a lease"
            )
        _validate_targets(provider, lease.targets)
        existing = next((item for item in index.leases if item.lease_id == lease.lease_id), None)
        if existing is not None and existing != lease:
            same_identity = (
                existing.model_copy(
                    update={
                        "expires_at": lease.expires_at,
                        "expiry_disposition": lease.expiry_disposition,
                    }
                )
                == lease
            )
            if not existing.released and same_identity and existing.expiry_disposition == "release":
                return existing
            same_owner = existing.model_copy(update={"expires_at": lease.expires_at}) == lease
            if existing.released or not same_owner or lease.expires_at < existing.expires_at:
                raise ContentRetentionError(
                    f"lease ID already has different exact content: {lease.lease_id}"
                )
        updated = _replace_record(index, "leases", lease, "lease_id")
        if updated != index:
            _write_index(provider, updated)
        return lease


def renew_lease(
    provider: ImmutableArtifactBlobProvider,
    lease_id: str,
    *,
    expires_at: datetime,
) -> ContentLeaseRecord:
    """Renew one active lease; callers choose the timestamp and cadence."""
    if expires_at.tzinfo is None or expires_at.utcoffset() is None:
        raise ContentRetentionError("lease expiry must be timezone-aware")
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError("recover the pending GC generation before renewing a lease")
        current = next((item for item in index.leases if item.lease_id == lease_id), None)
        if current is None or current.released:
            raise ContentRetentionError(f"active lease is unavailable: {lease_id}")
        renewed = current.model_copy(update={"expires_at": expires_at.astimezone(timezone.utc)})
        updated = _replace_record(index, "leases", renewed, "lease_id")
        if updated != index:
            _write_index(provider, updated)
        return renewed


def schedule_lease_release(
    provider: ImmutableArtifactBlobProvider,
    lease_id: str,
    *,
    expires_at: datetime,
) -> ContentLeaseRecord:
    """Atomically turn one blocking in-flight lease into a bounded grace lease."""
    if expires_at.tzinfo is None or expires_at.utcoffset() is None:
        raise ContentRetentionError("lease expiry must be timezone-aware")
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError(
                "recover the pending GC generation before scheduling a lease release"
            )
        current = next((item for item in index.leases if item.lease_id == lease_id), None)
        if current is None or current.released:
            raise ContentRetentionError(f"active lease is unavailable: {lease_id}")
        if current.expiry_disposition == "release":
            return current
        scheduled = current.model_copy(
            update={
                "expires_at": expires_at.astimezone(timezone.utc),
                "expiry_disposition": "release",
            }
        )
        updated = _replace_record(index, "leases", scheduled, "lease_id")
        if updated != index:
            _write_index(provider, updated)
        return scheduled


def release_lease(provider: ImmutableArtifactBlobProvider, lease_id: str) -> ContentLeaseRecord:
    """Durably release one lease; expiry alone never releases it."""
    return _release_record(provider, "leases", "lease_id", lease_id)


def release_owned_lease(
    provider: ImmutableArtifactBlobProvider, lease_id: str, *, owner: str
) -> ContentLeaseRecord | None:
    """Release only a lease belonging to the given owner, if one exists."""
    return _release_record(provider, "leases", "lease_id", lease_id, owner=owner)


def _release_record(provider, field: str, key: str, record_id: str, *, owner: str | None = None):
    with provider._exclusive_lock():
        index = _read_index(provider)
        if index.pending_gc is not None:
            raise ContentRetentionError(
                "recover the pending GC generation before releasing custody"
            )
        current = next(
            (item for item in getattr(index, field) if getattr(item, key) == record_id), None
        )
        if current is None:
            if owner is not None:
                return None
            raise ContentRetentionError(f"retention record is unavailable: {record_id}")
        if owner is not None and current.owner != owner:
            raise ContentRetentionError(f"lease has a different owner: {record_id}")
        released = current.model_copy(update={"released": True})
        updated = _replace_record(index, field, released, key)
        if updated != index:
            _write_index(provider, updated)
        return released


def _inventory_stats(provider: ImmutableArtifactBlobProvider) -> tuple[dict[str, os.stat_result], list[str]]:
    root = provider.root / "artifacts" / "sha256"
    try:
        root_mode = root.lstat().st_mode
    except FileNotFoundError:
        return {}, []
    if not stat.S_ISDIR(root_mode):
        return {}, ["canonical object namespace is not one directory"]
    objects: dict[str, os.stat_result] = {}
    errors: list[str] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        current = path.lstat()
        if stat.S_ISDIR(current.st_mode):
            if path.name == ".feedbax-materialization-staging" and any(path.iterdir()):
                errors.append(f"incomplete materialization staging directory: {relative}")
            continue
        digest = path.name
        expected = len(relative.parts) == 2 and relative.parts[0] == digest[:2]
        expected = expected and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
        if not expected or not stat.S_ISREG(current.st_mode) or current.st_nlink != 1:
            errors.append(f"unsafe or unknown object-store entry: {relative}")
            continue
        objects[digest] = current
    return objects, errors


def _inventory(provider: ImmutableArtifactBlobProvider) -> tuple[dict[str, int], list[str]]:
    stats, errors = _inventory_stats(provider)
    objects = {}
    for digest, current in stats.items():
        try:
            path = provider._canonical_path(digest)
            provider._verify_blob(path, sha256=digest, size_bytes=current.st_size)
        except (ArtifactBlobCustodyError, OSError) as exc:
            errors.append(f"object identity drift: {digest}: {exc}")
            continue
        objects[digest] = current.st_size
    return objects, errors


__all__ = [
    "ContentRetentionError",
    "acquire_lease",
    "place_hold",
    "register_roots",
    "release_hold",
    "release_lease",
    "release_owned_lease",
    "release_root",
    "renew_lease",
    "schedule_lease_release",
    "set_run_state",
]


LIGHT_STAGING_PREFIX = "light-staging:"
EVALUATE_ATTEMPT_PREFIX = "feedbax-evaluate-attempt:"


def light_staging_id(job_id: str) -> str:
    """The retention root that holds a light job's staged outputs."""
    return f"{LIGHT_STAGING_PREFIX}{job_id}"


def staging_attempt(root_id: str) -> str | None:
    """The attempt whose outputs the root ``root_id`` holds until its receipt is committed, if it is a light job's or
    an Evaluate's staging root. Once that attempt has a committed receipt, the receipt holds them and the root does
    not."""
    for prefix in (LIGHT_STAGING_PREFIX, EVALUATE_ATTEMPT_PREFIX):
        if root_id.startswith(prefix):
            return root_id.removeprefix(prefix)
    return None
