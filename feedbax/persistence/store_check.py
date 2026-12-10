"""Verify a committed result closure or the declared Store in a read-only snapshot."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import os

from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError, ContentObjectRef
from feedbax.contracts.effective_success import INDEX_REF, decode_success_index, read_success_object
from feedbax.contracts.store_check import AttemptScope, CheckResult, StoreCheckFinding, StoreScope
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence.array_container import ArrayContainerError, TensorDigestError, verify_container_chunks
from feedbax.persistence.artifact_custody import (
    _READ_CHUNK_SIZE, ImmutableArtifactBlobProvider, _open_blob_for_read, _require_identity,
)
from feedbax.persistence.content_retention import _inventory_stats, _target_objects
from feedbax.persistence.reachability import store_roots
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.receipt_content import ClosureVisitors
from feedbax.persistence.store_damage import (
    EVALUATION_DETAIL, READ_FAILURES, ObjectVerificationError, clear_damage, damage_records, explicit_check,
    observe_failure, occurrence, read_damage, record_damage,
)


_THREADS = min(8, os.cpu_count() or 1)


@dataclass(frozen=True)
class _Sound:
    pass


@dataclass(frozen=True)
class _Damaged:
    error: Exception
    before: tuple[int, ...] | None


@dataclass(frozen=True)
class _DamagedTensors:
    error: TensorDigestError
    descriptor: str


@dataclass(frozen=True)
class _Unverifiable:
    error: Exception


type _Verdict = _Sound | _Damaged | _DamagedTensors | _Unverifiable


class _Reading:
    """One sequential read of an open object, hashing the whole as it goes."""

    def __init__(self, descriptor: int) -> None:
        os.lseek(descriptor, 0, os.SEEK_SET)
        self.descriptor = descriptor
        self.digest = sha256()
        self.size = 0

    def __iter__(self) -> "_Reading":
        return self

    def __next__(self) -> bytes:
        if not (chunk := os.read(self.descriptor, _READ_CHUNK_SIZE)):
            raise StopIteration
        self.digest.update(chunk)
        self.size += len(chunk)
        return chunk


def _tensors(chunks: _Reading, descriptor: str) -> _Verdict:
    try:
        verify_container_chunks(chunks, expected_descriptor_sha256=descriptor)
    except TensorDigestError as error:
        return _DamagedTensors(error, descriptor)
    except ArrayContainerError as error:
        return _Unverifiable(error)
    return _Sound()


def _verify_bytes(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, descriptors: Sequence[str]) -> _Verdict:
    """Hash an object, and each tensor range of a container, in one sequential read."""
    target = store.object_path(ref)
    before = occurrence(store, ref)
    try:
        with _open_blob_for_read(target, None) as descriptor:
            whole = _Reading(descriptor)
            verdicts = [_tensors(whole, descriptors[0])] if descriptors else []
            for _ in whole:
                pass
            _require_identity(target, (ref.sha256, ref.size_bytes), (whole.digest.hexdigest(), whole.size))
            # A container embeds one descriptor, so a second binding to the same bytes is read again only to fail.
            verdicts += [_tensors(_Reading(descriptor), other) for other in descriptors[1:]]
    except (ObjectVerificationError, FileNotFoundError) as error:
        return _Damaged(error, before)
    except (ValueError, OSError) as error:
        return _Unverifiable(error)
    return next((verdict for verdict in verdicts if not isinstance(verdict, _Sound)), _Sound())


class _Check:
    def __init__(self, store: ImmutableArtifactBlobProvider) -> None:
        self.store = store
        self.objects: dict[str, ContentObjectRef] = {}
        self.arrays: dict[str, set[str]] = {}
        self.sound: dict[str, bool] = {}
        self.findings: list[StoreCheckFinding] = []
        self.visitors = ClosureVisitors(object=self.record, array=self.record_array)

    def record(self, ref: ContentObjectRef) -> None:
        if (previous := self.objects.get(ref.sha256)) is None:
            self.objects[ref.sha256] = ref
        elif previous != ref:
            self.incomplete(ref.object_id, f"conflicting size for {ref.object_id}")

    def record_array(self, ref: ContentObjectRef, descriptor: str) -> None:
        self.record(ref)
        self.arrays.setdefault(ref.sha256, set()).add(descriptor)

    def verify(self) -> None:
        """Verify every recorded object not yet verified, in parallel, and settle its damage records."""
        observed = {
            observation.expected.sha256: observation for observation in damage_records(self.store)
            if observation.expected.sha256 in self.objects and observation.expected.sha256 not in self.sound
        }
        for digest, observation in observed.items():
            if observation.descriptor_sha256 is not None:
                self.arrays.setdefault(digest, set()).add(observation.descriptor_sha256)
        pending = [ref for digest, ref in self.objects.items() if digest not in self.sound]
        with ThreadPoolExecutor(_THREADS) as pool:
            # The largest objects start first, so that none of them is left running alone at the end.
            verdicts = {
                ref.sha256: pool.submit(_verify_bytes, self.store, ref, sorted(self.arrays.get(ref.sha256, ())))
                for ref in sorted(pending, key=lambda ref: ref.size_bytes, reverse=True)
            }
            for ref in pending:
                self.settle(ref, verdicts[ref.sha256].result())
        for digest, observation in observed.items():
            if self.sound[digest] and observation.verifier != EVALUATION_DETAIL:
                clear_damage(self.store, digest)

    def details(self, receipts: Sequence[ContentObjectRef]) -> None:
        """Read the detail of each sound Evaluate receipt again: record a failure, and clear the record of an earlier
        one once the detail reads."""
        from feedbax.result_accounts import read_evaluation_detail

        for ref in receipts:
            if not self.sound.get(ref.sha256):
                continue
            try:
                success = read_success_object(ref, self.store.get_object)
            except (OSError, ArtifactBlobCustodyError):
                continue  # The receipt's own read is reported by its byte check or its closure walk.
            if (manifest := success.evaluation_manifest) is None or not self.sound.get(manifest.sha256, True):
                continue
            try:
                read_evaluation_detail(self.store, success)
            except READ_FAILURES:
                continue
            except (TypeError, KeyError, ValueError) as error:
                record_damage(self.store, manifest, error, verifier=EVALUATION_DETAIL)
                self.damaged(manifest, error)
                continue
            if (observation := read_damage(self.store, manifest.sha256)) and observation.verifier == EVALUATION_DETAIL:
                clear_damage(self.store, manifest.sha256)

    def settle(self, ref: ContentObjectRef, verdict: _Verdict) -> None:
        self.sound[ref.sha256] = isinstance(verdict, _Sound)
        match verdict:
            case _Sound():
                pass
            case _Damaged(error, before):
                observe_failure(self.store, ref, before, error, verifier="check")
                self.damaged(ref, error)
            case _DamagedTensors(error, descriptor):
                record_damage(self.store, ref, error, verifier="check", descriptor_sha256=descriptor)
                self.damaged(ref, error)
            case _Unverifiable(error):
                self.incomplete(ref.object_id, str(error))

    def damaged(self, ref: ContentObjectRef, error: Exception) -> None:
        self.findings.append(StoreCheckFinding(
            code="damaged_object", address=ref.object_id, path=str(self.store.object_path(ref)),
            detail=str(error),
        ))

    def incomplete(self, address: str, detail: str) -> None:
        self.findings.append(StoreCheckFinding(
            code="check_incomplete", address=address, path=str(self.store.root), detail=detail,
        ))

    def receipt(self, attempt: str) -> ContentObjectRef:
        index = decode_success_index(self.store.read_ref(INDEX_REF))
        if (ref := index.attempts.get(attempt)) is None:
            from feedbax.persistence.retirement import no_committed_receipt

            raise ValueError(no_committed_receipt(self.store, attempt))
        self.record(ref)
        self.verify()
        if not self.sound[ref.sha256]:
            return ref
        closure = ReceiptClosure(self.store, index, visitors=self.visitors)
        try:
            closure.receipt_for_attempt(attempt)
            selection = StoreClosureRef(roots=(ReceiptRoot(receipt=ref),), include_ancestry=True)
            closure.walk(selection)
        except (ValueError, OSError, KeyError) as error:
            self.incomplete(ref.object_id, str(error))
        return ref

    def inventory(self) -> None:
        inventory, errors = _inventory_stats(self.store)
        for digest, info in inventory.items():
            self.record(ContentObjectRef((digest, info.st_size)))
        # Retention blockers do not imply damage to known objects or references.
        for root in store_roots(
            self.store, datetime.now(UTC), errors, retention_gaps=[], include_history=True,
            visitors=self.visitors,
        ):
            for target in root.targets:
                try:
                    if target.tree is not None:
                        self.record(target.tree.descriptor)
                    if target.manifest is not None:
                        self.record(target.manifest.object)
                    for ref in _target_objects(self.store, target):
                        self.record(ref)
                except (ValueError, OSError, KeyError) as error:
                    self.incomplete(root.name, str(error))
        for error in errors:
            self.incomplete(str(self.store.root), error)
        self.supersession_times()
        self.retirements()

    def supersession_times(self) -> None:
        """Report each supersession time in the success index that names no committed receipt: neither an attempt's
        newest receipt nor the not-kept receipt that one keeps."""
        index = decode_success_index(self.store.read_ref(INDEX_REF))
        unnamed = index.supersession_times.keys() - {ref.sha256 for ref in index.attempts.values()}
        if not unnamed:
            return
        closure = ReceiptClosure(self.store, index)
        for ref in index.attempts.values():
            try:
                if (kept := closure.kept_predecessor(ref)) is not None:
                    unnamed.discard(kept.sha256)
            except (ValueError, OSError):
                continue  # A receipt the walk cannot read is reported by the walk.
        for digest in sorted(unnamed):
            self.findings.append(StoreCheckFinding(
                code="uncommitted_supersession_time", address=digest, path=str(self.store._ref_path(INDEX_REF)),
                detail="The success index records a supersession time for a receipt it does not commit.",
            ))

    def retirements(self) -> None:
        """Read every retirement record, and report one whose commit was interrupted."""
        from feedbax.persistence.retirement import RETIRING_REF, retirement_records, unfinished_retirement

        try:
            retirement_records(self.store)
            unfinished = unfinished_retirement(self.store)
        except (ValueError, OSError) as error:
            self.incomplete(str(self.store.root / "refs" / "retired"), str(error))
            return
        if unfinished is not None:
            self.incomplete(
                str(self.store.root / "refs" / RETIRING_REF),
                f"the retirement of {len(unfinished.plan.attempts)} attempts on {unfinished.retired_at.isoformat()} "
                "was interrupted; feedbax store retire finishes it",
            )

    def verified_objects(self) -> int:
        return sum(self.sound.values())

    def verified_bytes(self) -> int:
        return sum(self.objects[digest].size_bytes for digest, sound in self.sound.items() if sound)


def check_store(store: ImmutableArtifactBlobProvider, *, attempt: str | None = None) -> CheckResult:
    """Check exact Store bytes without changing refs, receipts, or object contents.

    The closure walk records what to verify; one parallel pass then reads each object once.
    """
    check = _Check(store)
    scope: StoreScope | AttemptScope
    with store._exclusive_lock(create=False), explicit_check(store):
        if attempt is None:
            check.inventory()
            check.verify()
            check.details(tuple(decode_success_index(store.read_ref(INDEX_REF)).attempts.values()))
            scope = StoreScope(kind="store", verified_objects=check.verified_objects(), verified_bytes=check.verified_bytes())
        else:
            receipt = check.receipt(attempt)
            check.verify()
            check.details((receipt,))
            scope = AttemptScope(
                kind="attempt", attempt=attempt, receipt=receipt,
                verified_objects=check.verified_objects(), verified_bytes=check.verified_bytes(),
            )
    # Damage comes first: a closure that cannot be walked is often the consequence of a damaged object.
    findings = sorted(check.findings, key=lambda finding: finding.code != "damaged_object")
    return CheckResult(store=str(store.root), scope=scope, findings=tuple(findings))


def recorded_damage(store: ImmutableArtifactBlobProvider) -> tuple[StoreCheckFinding, ...]:
    """The damage records already in the Store, without reading any object or taking the Store lock."""
    return tuple(
        StoreCheckFinding(
            code="damaged_object", address=observation.expected.object_id,
            path=str(store.object_path(observation.expected)), detail=observation.found,
        )
        for observation in damage_records(store)
    )
