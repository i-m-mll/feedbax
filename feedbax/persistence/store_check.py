"""Verify a committed result closure or the declared Store in a read-only snapshot."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import os

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import read_success_object
from feedbax.contracts.store_check import AttemptScope, CheckResult, StoreCheckFinding, StoreScope
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence.array_container import ArrayContainerError, TensorDigestError, verify_container_chunks
from feedbax.persistence.artifact_custody import (
    _READ_CHUNK_SIZE, ImmutableArtifactBlobProvider, _open_blob_for_read, _require_identity,
)
from feedbax.persistence.committed import ATTEMPT_REFS, CommittedResults, run_receipt
from feedbax.persistence.liveness import list_objects
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.receipt_content import ClosureVisitors
from feedbax.persistence.store_damage import (
    EVALUATION_DETAIL, READ_FAILURES, DamageObservation, ObjectVerificationError, clear_damage, damage_records,
    explicit_check, observe_failure, occurrence, read_damage, record_damage, stale_records,
)
from feedbax.persistence.store_refs import read_ref_file, ref_files, ref_names
from feedbax.persistence.store_snapshot import read_unlocked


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
        self.verdicts: dict[str, _Verdict] = {}
        self.visitors = ClosureVisitors(object=self.record, array=self.record_array)
        self.restart()

    def restart(self) -> None:
        """Forget what a walk recorded, keeping the verdicts: objects are immutable, so a sound one stays sound."""
        self.objects: dict[str, ContentObjectRef] = {}
        self.arrays: dict[str, set[str]] = {}
        self.sound: dict[str, bool] = {}
        self.observed: dict[str, DamageObservation] = {}
        self.findings: list[StoreCheckFinding] = []

    def record(self, ref: ContentObjectRef) -> None:
        if (previous := self.objects.get(ref.sha256)) is None:
            self.objects[ref.sha256] = ref
        elif previous != ref:
            self.incomplete(ref.object_id, f"conflicting size for {ref.object_id}")

    def record_array(self, ref: ContentObjectRef, descriptor: str) -> None:
        self.record(ref)
        self.arrays.setdefault(ref.sha256, set()).add(descriptor)

    def verify(self) -> None:
        """Hash, in parallel, every recorded object not yet judged in this walk and not found sound before."""
        judging = {digest: ref for digest, ref in self.objects.items() if digest not in self.sound}
        for observation in damage_records(self.store):
            if (digest := observation.expected.sha256) in judging:
                self.observed[digest] = observation
                if observation.descriptor_sha256 is not None:
                    self.arrays.setdefault(digest, set()).add(observation.descriptor_sha256)
        pending = [ref for digest, ref in judging.items() if not isinstance(self.verdicts.get(digest), _Sound)]
        with ThreadPoolExecutor(_THREADS) as pool:
            # The largest objects start first, so that none of them is left running alone at the end.
            verdicts = {
                ref.sha256: pool.submit(_verify_bytes, self.store, ref, sorted(self.arrays.get(ref.sha256, ())))
                for ref in sorted(pending, key=lambda ref: ref.size_bytes, reverse=True)
            }
            for digest, verdict in verdicts.items():
                self.verdicts[digest] = verdict.result()
        for digest in judging:
            self.sound[digest] = isinstance(self.verdicts[digest], _Sound)

    def settle(self) -> None:
        """Record each verdict's damage, and clear what a sound object's earlier observation recorded and every
        observation that is not outstanding, under the lock."""
        for digest, ref in self.objects.items():
            match self.verdicts[digest]:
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
        for digest, observation in self.observed.items():
            if self.sound[digest] and observation.verifier != EVALUATION_DETAIL:
                clear_damage(self.store, digest)
        for digest in stale_records(self.store):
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
            except (OSError, ValueError):
                continue  # The receipt's own read is reported by its byte check or its closure walk.
            if (manifest := success.evaluation_manifest) is None or not self.sound.get(manifest.sha256, True):
                continue
            try:
                read_evaluation_detail(self.store, success)
            except READ_FAILURES:
                continue
            except (TypeError, KeyError, ValueError) as error:
                with self.store._exclusive_lock(create=False):
                    record_damage(self.store, manifest, error, verifier=EVALUATION_DETAIL)
                self.damaged(manifest, error)
                continue
            if (observation := read_damage(self.store, manifest.sha256)) and observation.verifier == EVALUATION_DETAIL:
                with self.store._exclusive_lock(create=False):
                    clear_damage(self.store, manifest.sha256)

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
        committed = CommittedResults(self.store)
        if (ref := committed.attempt_ref(attempt)) is None:
            from feedbax.persistence.retirement import no_committed_receipt

            raise ValueError(no_committed_receipt(self.store, attempt))
        self.record(ref)
        self.verify()
        if not self.sound[ref.sha256]:
            return ref
        closure = ReceiptClosure(self.store, committed, visitors=self.visitors)
        try:
            closure.receipt_for_attempt(attempt)
            selection = StoreClosureRef(roots=(ReceiptRoot(receipt=ref),), include_ancestry=True)
            closure.walk(selection)
        except (ValueError, OSError, KeyError) as error:
            self.incomplete(ref.object_id, str(error))
        return ref

    def inventory(self) -> None:
        """Record every object the Store lists, and every object a committed result or a ref names, so that a missing
        one is found."""
        listing = list_objects(self.store)
        for digest in listing.objects:
            try:
                size = os.lstat(self.store.root / "artifacts" / "sha256" / digest[:2] / digest).st_size
            except FileNotFoundError:
                continue
            self.record(ContentObjectRef((digest, size)))
        for gap in listing.gaps:
            self.incomplete(gap.subject, gap.detail)
        committed = CommittedResults(self.store)
        closure = ReceiptClosure(self.store, committed, visitors=self.visitors)
        for attempt, ref in committed.attempt_refs().items():
            try:
                self.record(ref)
                _, newest = closure.receipt_for_attempt(attempt)
                for receipt in closure.custody_receipts(ref, newest):
                    closure.walk(StoreClosureRef(roots=(ReceiptRoot(receipt=receipt),), include_ancestry=True))
            except (ValueError, OSError, KeyError) as error:
                self.incomplete(f"successful attempt {attempt}", str(error))
        for name, path in ref_files(self.store):
            if name.startswith(f"{ATTEMPT_REFS}/") or any(part.startswith(".") for part in name.split("/")):
                continue
            try:
                self.ref(closure, name, read_ref_file(self.store, name, path)[1])
            except (ValueError, OSError, KeyError) as error:
                self.incomplete(f"ref {name}", str(error))
        self.retirements()

    def ref(self, closure: ReceiptClosure, name: str, value: dict) -> None:
        """Record what the ref ``name`` names; report a run ref that names a result of another request."""
        names = ref_names(name, value)
        if names.array is not None:
            self.visitors.array(names.array.object_ref, names.array.descriptor_sha256)
        if (selection := names.selection) is not None:
            if name.startswith("runs/") and not selection.imported:
                request = name.rsplit("/", 1)[1]
                if closure.receipt_at(run_receipt(selection).receipt).request.id != request:
                    raise ValueError(f"successful authored ref {request}: authored ref points to a different request")
            closure.walk(selection)
        for target in names.targets:
            if target.tree is not None:
                self.record(target.tree.descriptor)
                for member in self.store.get_tree(target.tree).files:
                    self.record(member.object)
            if target.manifest is not None:
                self.record(target.manifest.object)
            if target.object is not None:
                self.record(target.object)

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

    The closure walk records what to verify; one parallel pass then reads each object once. Both run without the
    Store lock, which is taken only to record what they found.
    """
    check = _Check(store)

    def read() -> ContentObjectRef | None:
        check.restart()
        receipt = None
        if attempt is None:
            check.inventory()
        else:
            receipt = check.receipt(attempt)
        check.verify()
        return receipt

    def settle(receipt: ContentObjectRef | None) -> ContentObjectRef | None:
        check.settle()
        return receipt

    scope: StoreScope | AttemptScope
    with explicit_check(store):
        receipt = read_unlocked(store, read, settle)
        if attempt is None:
            check.details(tuple(CommittedResults(store).attempt_refs().values()))
            scope = StoreScope(kind="store", verified_objects=check.verified_objects(), verified_bytes=check.verified_bytes())
        else:
            assert receipt is not None
            check.details((receipt,))
            scope = AttemptScope(
                kind="attempt", attempt=attempt, receipt=receipt,
                verified_objects=check.verified_objects(), verified_bytes=check.verified_bytes(),
            )
    # Damage comes first: a closure that cannot be walked is often the consequence of a damaged object.
    findings = sorted(check.findings, key=lambda finding: finding.code != "damaged_object")
    return CheckResult(store=str(store.root), scope=scope, findings=tuple(findings))


def recorded_damage(store: ImmutableArtifactBlobProvider) -> tuple[StoreCheckFinding, ...]:
    """The outstanding damage records already in the Store, without reading any object or taking the Store lock."""
    return tuple(
        StoreCheckFinding(
            code="damaged_object", address=observation.expected.object_id,
            path=str(store.object_path(observation.expected)), detail=observation.found,
        )
        for observation in damage_records(store)
    )
