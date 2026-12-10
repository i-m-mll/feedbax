"""What a Store says about its results, kept while what they read is unchanged.

A kept value is a function of the Store objects it parsed, of the index entries it looked up, of the few files the
Store keeps outside its objects, and of the Store's damage records. It is used again while each entry it looked up and
each file it read, its parsed objects included, stat the same and no damage has been recorded or cleared since. The
objects it only checked for soundness are not looked at again. Which result is current is read on every request.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from threading import Lock
from typing import Any, Literal, cast

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import AttemptProvenance, ExecutionEvidenceRef, ReceiptEvidence
from feedbax.contracts.dataset import REPLICATE_DIM, DatasetProductRef
from feedbax.contracts.effective_success import (
    BoundMember, EvaluationSubjectValue, RequestObject, Success, TerminalTrainSubject, UncommittedReceipt,
    read_success_object, read_success_request,
)
from feedbax.contracts.execution_target import attempt_target
from feedbax.contracts.jobs import (
    JobReceipt, StudioBoundBestSubject, StudioEvaluationCheckpointGap, StudioTrainCheckpointSource,
)
from feedbax.contracts.loaded_model import ImportedModelProvenance
from feedbax.contracts.model_origin import ModelOrigin
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import (
    BestCandidate, BestRank, ContentRef, ProductRef, RequestId, is_synthesized_model_product,
)
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, _file_state
from feedbax.persistence.effective_success import SuccessView, run_ref_name, terminal_train_subject
from feedbax.persistence.evidence import (
    EvidenceSegment, execution_evidence_identity, read_evidence_segment, segment_objects, walk_evidence,
)
from feedbax.persistence.store_damage import require_sound

type _FileState = tuple[int, ...] | None
type _Source = Path | tuple[Literal["authored", "attempt"], str]
"""A file the Store keeps outside its objects, or an entry of the success index: a request's authored receipt or an
attempt's receipt."""


@dataclass
class _Reads:
    """What one computation has read: each file's state and each index entry, from before the read."""

    sources: dict[_Source, Any] = field(default_factory=dict)
    complete: bool = True


@dataclass(frozen=True)
class StoreStamp:
    """What a kept value read from a Store, and the Store's damage records when it read them."""

    sources: dict[_Source, Any]
    damage: Hashable


class _ObservedStore(ImmutableArtifactBlobProvider):
    """A Store reader that records what each kept computation reads, for one request."""

    _computing: list[_Reads]
    _bytes: dict[tuple[str, int], bytes]
    _states: dict[Path, _FileState]
    _sound: set[str]
    _damage: list[Hashable]

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        for name, value in (("_computing", []), ("_bytes", {}), ("_states", {}), ("_sound", set()), ("_damage", [])):
            object.__setattr__(self, name, value)

    @contextmanager
    def recording(self) -> Iterator[_Reads]:
        reads = _Reads()
        self._computing.append(reads)
        try:
            yield reads
        except BaseException:
            reads.complete = False
            raise
        finally:
            self._computing.pop()
            if self._computing:
                parent = self._computing[-1]
                parent.sources.update(reads.sources)
                parent.complete &= reads.complete
            else:
                self._bytes.clear()

    def reuse(self, sources: dict[_Source, Any]) -> None:
        if self._computing:
            self._computing[-1].sources.update(sources)

    def record(self, source: _Source, value: Any) -> None:
        if self._computing:
            self._computing[-1].sources.setdefault(source, value)

    def check_sound(self, ref: ContentObjectRef) -> None:
        """Look up known damage once per object."""
        if ref.sha256 not in self._sound:
            require_sound(self, ref)
            self._sound.add(ref.sha256)

    def damage_state(self) -> Hashable:
        """The state of the damage records' folders, read once per request: recording or clearing damage changes it."""
        if not self._damage:
            folder = self.root / "integrity"
            try:
                names = sorted(name for name in os.listdir(folder) if not name.startswith("."))
                state: Hashable = (
                    self.path_state(folder), tuple((name, self.path_state(folder / name)) for name in names),
                )
            except FileNotFoundError:
                state = None
            self._damage.append(state)
        return self._damage[0]

    def path_state(self, path: Path) -> _FileState:
        if path not in self._states:
            try:
                self._states[path] = _file_state(path.lstat())
            except FileNotFoundError:
                self._states[path] = None
        return self._states[path]

    @contextmanager
    def reading(self, path: Path | None = None) -> Iterator[None]:
        """Read inside the current computation: a read that fails leaves it incomplete, and a file is recorded."""
        if not self._computing:
            yield
            return
        reads = self._computing[-1]
        if path is not None:
            reads.sources.setdefault(path, self.path_state(path))
        try:
            yield
        except BaseException:
            reads.complete = False
            raise

    def get_object(self, object_ref: ContentObjectRef | str, *, size_bytes: int | None = None) -> bytes:
        if not self._computing or not isinstance(object_ref, ContentObjectRef) or size_bytes is not None:
            return super().get_object(object_ref, size_bytes=size_bytes)
        source = object_ref.root
        with self.reading(self.object_path(object_ref)):
            if source not in self._bytes:
                self._bytes[source] = super().get_object(object_ref)
            return self._bytes[source]

    @contextmanager
    def open_owned_object(
        self, object_ref: ContentObjectRef, *, allow_damaged: bool = False,
    ) -> Iterator[Path]:
        with self.reading(), super().open_owned_object(object_ref, allow_damaged=allow_damaged) as path:
            yield path

    def verify_object(self, object_ref: ContentObjectRef, *, verifier: str = "object verification") -> None:
        with self.reading():
            if not self._computing or object_ref.root not in self._bytes:
                super().verify_object(object_ref, verifier=verifier)


@dataclass
class _Stamped:
    value: StoreStamp | None = None


@dataclass(frozen=True)
class _Kept:
    value: Any
    stamp: StoreStamp


class _StoreAccounts:
    """One Store's kept values, limited to what recent requests used."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[Hashable, _Kept] = {}
        self._used: dict[Hashable, int] = {}
        self._requests = 0
        self._last_project_read = 0

    def begin(self) -> int:
        with self._lock:
            self._requests += 1
            return self._requests

    def get(self, key: Hashable) -> _Kept | None:
        return self._entries.get(key)

    def publish(self, key: Hashable, kept: _Kept, request: int) -> None:
        with self._lock:
            self._entries[key] = kept
            self._used[key] = max(request, self._used.get(key, 0))

    def finish_project_read(self, request: int) -> None:
        """Drop what no request has used since the previous whole-project read began."""
        with self._lock:
            for key in [key for key, used in self._used.items() if used < self._last_project_read]:
                del self._entries[key], self._used[key]
            self._last_project_read = max(request, self._last_project_read)


@lru_cache(maxsize=16)
def _store_accounts(_root: Path) -> _StoreAccounts:
    return _StoreAccounts()


@dataclass(frozen=True)
class EvaluationAccount:
    receipt: JobReceipt
    states: DatasetProductRef
    checkpoint_gaps: tuple[StudioEvaluationCheckpointGap, ...] | None
    placement: Literal["ordinary", "live"]
    manifest_object: ContentObjectRef
    subject_input: BoundMember
    checkpoint_source: StudioTrainCheckpointSource | None = None
    checkpoint_sources: tuple[StudioTrainCheckpointSource, ...] = ()
    bound_subject: StudioBoundBestSubject | None = None
    trials: tuple[str, ...] = ()
    loaded_model: ImportedModelProvenance | None = None
    model_origin: ModelOrigin | None = None


@dataclass(frozen=True)
class ResultAccount:
    """One committed result, apart from whether it is current."""

    ref: ContentObjectRef
    success: Success
    evaluation: EvaluationAccount | None
    replicates: int | None
    provenance: AttemptProvenance | None
    checkpoint_source: StudioTrainCheckpointSource | None
    evidence: EvidenceSegment | None = None
    """The execution's own evidence, when the receipt records it."""

    @property
    def receipt(self) -> JobReceipt:
        if self.evaluation is not None:
            return self.evaluation.receipt
        return JobReceipt(manifest_id=self.success.attempt, manifest_sha256=self.ref.sha256)


class ResultView(SuccessView):
    """One request's view of a Store, whose parsed content outlives the request."""

    store: _ObservedStore

    def __init__(self, root: Path) -> None:
        super().__init__(_ObservedStore(root))
        self._accounts = _store_accounts(self.store.root)
        self._request = self._accounts.begin()

    def keep[T](self, key: Hashable, compute: Callable[[], T], *, file: Path | None = None) -> T:
        """Return a function of Store content, computed again if anything it read has changed.

        ``compute`` reads only through this view, and ``file`` outside it. A computation in which a
        read fails is not kept.
        """
        kept = self._accounts.get(key)
        if kept is None or not self.unchanged(kept.stamp):
            with self.recorded() as stamp:
                if file is None:
                    value = compute()
                else:
                    with self.store.reading(file):
                        value = compute()
            if stamp.value is None:
                return value
            kept = _Kept(value, stamp.value)
        else:
            self.store.reuse(kept.stamp.sources)
        self._accounts.publish(key, kept, self._request)
        return cast(T, kept.value)

    @contextmanager
    def recorded(self) -> Iterator[_Stamped]:
        """Record what the block reads through this view; its stamp is set when every read succeeded."""
        damage = self.store.damage_state()
        stamped = _Stamped()
        with self.store.recording() as reads:
            yield stamped
        if reads.complete:
            stamped.value = StoreStamp(reads.sources, damage)

    def unchanged(self, stamp: StoreStamp) -> bool:
        """Whether everything ``stamp`` records reads the same in this view."""
        if stamp.damage != self.store.damage_state():
            return False
        for source, before in stamp.sources.items():
            if isinstance(source, Path):
                current = self.store.path_state(source)
            else:
                ref = (self._index.authored if source[0] == "authored" else self._index.attempts).get(source[1])
                current = ref.root if ref is not None else None
            if current != before:
                return False
        return True

    def authored_ref(self, request_id: RequestId) -> ContentObjectRef | None:
        ref = super().authored_ref(request_id)
        self.store.record(("authored", request_id), ref.root if ref is not None else None)
        return ref

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        ref = super().attempt_ref(attempt)
        self.store.record(("attempt", attempt), ref.root if ref is not None else None)
        return ref

    def finish_project_read(self) -> None:
        self._accounts.finish_project_read(self._request)

    def read_receipt(self, ref: ContentObjectRef) -> Success:
        receipt = self.keep(("receipt", ref.root), lambda: read_success_object(ref, self.store.get_object))
        if self.attempt_ref(receipt.attempt) != ref:
            raise UncommittedReceipt("Receipt has no attempt in this committed Store generation")
        return receipt

    def read_request(self, request: RequestObject) -> DecodedRequest:
        key = "request", request.id, request.object.root, tuple(ref.root for ref in request.documents)
        return self.keep(key, lambda: read_success_request(request, self.store.get_object))

    def _segment(self, ref: ExecutionEvidenceRef) -> EvidenceSegment:
        return self.keep(
            ("segment", execution_evidence_identity(ref)), lambda: read_evidence_segment(self.store, ref),
        )

    def _receipt_segment(self, receipt: Success) -> EvidenceSegment | None:
        if receipt.evidence is None:
            return None
        segment = self._segment(receipt.evidence)
        if segment.attempt != receipt.attempt:
            raise ValueError("Receipt evidence belongs to a different attempt.")
        return segment

    def read_execution_evidence(self, ref: ExecutionEvidenceRef) -> ReceiptEvidence:
        return self.keep(("evidence", execution_evidence_identity(ref)), lambda: self._segment(ref).evidence())

    def read_result_evidence(self, receipt: Success) -> ReceiptEvidence | None:
        if self._receipt_segment(receipt) is None:
            return None
        assert receipt.evidence is not None
        return self.read_execution_evidence(receipt.evidence)

    def read_source(self, ref: ContentObjectRef) -> bytes:
        return self.keep(("source", ref.root), lambda: self.store.get_object(ref))

    def terminal_train_subject(self, run: RequestId) -> TerminalTrainSubject | None:
        with self.store.reading(self.store._ref_path(run_ref_name(run))):
            return terminal_train_subject(self.store, run, read=self.terminal_train_subject_at)

    def terminal_train_subject_at(
        self, receipt: ContentObjectRef, request: RequestId, selection: ProductRef | None = None,
    ) -> TerminalTrainSubject:
        """The model product ``selection`` of ``request`` chooses in the committed receipt ``receipt``, by default its
        last."""
        from feedbax.persistence.evaluation_subject import terminal_train_subject_at

        selected = selection.model_dump_json() if selection is not None else None
        return self.keep(
            ("terminal", receipt.root, request, selected),
            lambda: terminal_train_subject_at(self.store, receipt, request, selection=selection),
        )

    def evidence_objects(self, receipt: Success) -> tuple[ContentObjectRef, ...]:
        if self._receipt_segment(receipt) is None:
            return ()
        assert receipt.evidence is not None
        distinct: dict[tuple[str, int], ContentObjectRef] = {}
        for segment, objects in walk_evidence(
            (receipt.evidence,), self._segment_objects, lambda item: item[0].prefixes,
        ):
            distinct.update((ref.root, ref) for ref in objects)
        return tuple(distinct.values())

    def _segment_objects(
        self, ref: ExecutionEvidenceRef,
    ) -> tuple[EvidenceSegment, tuple[ContentObjectRef, ...]]:
        def compute() -> tuple[EvidenceSegment, tuple[ContentObjectRef, ...]]:
            segment = self._segment(ref)
            return segment, tuple(segment_objects(self.store, segment))

        return self.keep(("evidence objects", execution_evidence_identity(ref)), compute)

    def owned_objects(self, ref: ContentObjectRef, receipt: Success) -> tuple[ContentObjectRef, ...]:
        return self.keep(("owned", ref.root), lambda: super(ResultView, self).owned_objects(ref, receipt))

    def require_sound(self, ref: ContentObjectRef) -> None:
        self.store.check_sound(ref)

    def read_current_format(self, ref: ContentObjectRef) -> Success:
        self.keep(("format", ref.root), lambda: super(ResultView, self).read_current_format(ref))
        return self.read_receipt(ref)

    def account(self, request: RequestId, ref: ContentObjectRef) -> ResultAccount | str:
        """Read a result, or say why something it owns cannot be read.

        Raises ValueError or KeyError when the receipt is not a valid current receipt of the request.
        """
        return self.keep(("account", request, ref.root), lambda: self._account(request, ref))

    def _account(self, request: RequestId, ref: ContentObjectRef) -> ResultAccount | str:
        try:
            success = self.read_current_format(ref)
        except (OSError, ArtifactBlobIntegrityError) as error:
            return str(error)
        if success.request.id != request:
            raise ValueError("The Store receipt names a different request.")
        if (damage := self.owned_damage(success.attempt, ref)) is not None:
            return damage
        try:
            evaluation = self.keep(("evaluation", ref.root), lambda: _read_evaluation(self.store, success))
            replicates = None
            if evaluation is not None:
                try:
                    replicates = self.keep(
                        ("replicates", ref.root), lambda: _evaluation_replicates(self.store, evaluation.states),
                    )
                except (OSError, ValueError) as error:
                    return f"Cannot read the retained Evaluate state descriptor: {error}"
            segment = self._receipt_segment(success)
        except (OSError, TypeError, KeyError, ValueError) as error:
            return f"Cannot assess the committed result: {error}"
        return ResultAccount(
            ref, success, evaluation, replicates, segment.provenance if segment is not None else None,
            evaluation.checkpoint_source if evaluation is not None else self._collected_checkpoint(success),
            segment,
        )

    def job_account(self, job: dict[str, Any]) -> ResultAccount | str:
        """Read the result a succeeded Host job published, or say why it is not that job's result."""
        kind = job["request"].partition(":")[0]
        try:
            outcome = job["outcome"]
            ref = ContentObjectRef.model_validate(outcome["store_success"])
            account = self.account(job["request"], ref)
            if isinstance(account, str):
                return account
            if account.success.attempt != job["id"]:
                raise ValueError("its receipt names another attempt.")
            if kind == "train" and not is_collected_train(job):
                return account
            if (
                JobReceipt.model_validate(outcome["receipt"]) != account.receipt
                or account.success.target != attempt_target(job["data"].get("target"))
                or (kind == "train" and account.success.continuation is None)
            ):
                label = {"train": "training", "evaluate": "evaluation"}.get(kind, kind)
                return f"The {label} receipt is missing or has changed."
        except (TypeError, ValueError, KeyError) as error:
            return f"Cannot authenticate the committed result: {error}"
        return account

    def final_train_metrics(self, ref: ContentObjectRef, request: RequestId) -> Callable[[str], float]:
        from feedbax.persistence.train_metrics import read_final_train_metrics

        success = self.read_receipt(ref)
        return self.keep(
            ("final metrics", ref.root, request),
            lambda: read_final_train_metrics(self.store, success, request),
        )

    def _collected_checkpoint(self, result: Success) -> StudioTrainCheckpointSource | None:
        checkpoints = result.inputs.get("checkpoint", ())
        if result.continuation is None or len(checkpoints) != 1 or (selection := checkpoints[0].selection) is None:
            return None
        try:
            source = self.read_receipt(selection.receipt)
            if source.continuation is None or source.continuation.provenance != selection.occurrence:
                return None
            return StudioTrainCheckpointSource(
                job_id=source.attempt, request_id=source.request.id,
                completed_updates=source.continuation.clock.completed_updates,
            )
        except (OSError, TypeError, ValueError, KeyError):
            return None


def is_collected_train(job: dict[str, Any]) -> bool:
    return job["request"].startswith("train:") and job["data"].get("collected_train") is True


def _read_evaluation(store: ImmutableArtifactBlobProvider, success: Success) -> EvaluationAccount | None:
    from feedbax.persistence.evaluation_subject import verify_evaluation_success_evidence
    from feedbax.persistence.canonical_evaluate import (
        decode_evaluation_manifest, evaluation_manifest_id, read_resolved_evaluation, recorded_rollout_trials, states_ref,
    )
    from feedbax.contracts.rollout_request import evaluation_checkpoint_coordinates

    if (manifest_object := success.evaluation_manifest) is None:
        if success.request.id.startswith("evaluate:"):
            raise ValueError("Evaluate result has no committed manifest.")
        return None
    receipt = JobReceipt(
        manifest_id=evaluation_manifest_id(success.attempt), manifest_sha256=manifest_object.sha256,
    )
    verify_evaluation_success_evidence(store, success, verify_bound_closure=False)
    manifest, _, subject = decode_evaluation_manifest(
        store, store.get_object(manifest_object), manifest_object, success.attempt, success.request.id, receipt,
    )
    (bound,) = success.inputs["subject"]
    trials = recorded_rollout_trials(read_resolved_evaluation(store, manifest))
    if isinstance(subject, ContentRef) or is_synthesized_model_product(subject):
        return EvaluationAccount(
            receipt, states_ref(manifest), None, "ordinary", manifest_object, bound,
            trials=trials, loaded_model=manifest.loaded_model, model_origin=manifest.model_origin,
        )
    source = bound.evaluation_subject
    assert source is not None
    value = EvaluationSubjectValue.model_validate(bound.descriptor)
    members = value.resolved.members if value.resolved is not None else ()
    occurrences = (
        (source.terminal_checkpoint,) if source.terminal_checkpoint is not None
        else tuple(checkpoint.occurrence for checkpoint in source.checkpoints)
    )
    checkpoints = tuple(
        StudioTrainCheckpointSource(
            job_id=checkpoint.run_id, request_id=source.producer.id, completed_updates=member.coordinate,
        )
        for checkpoint, member in zip(occurrences, members, strict=True)
    )
    single = evaluation_checkpoint_coordinates(subject) is None
    checkpoint_source = None
    if single:
        (checkpoint_source,) = checkpoints
    gaps = None
    if value.axis == "update":
        gaps = tuple(StudioEvaluationCheckpointGap(update=gap.update, reason=gap.reason) for gap in value.gaps)
    best = None
    if isinstance(subject, BestRank):
        evidence = manifest.provenance.metadata["best_rank"]["candidates"]
        (checkpoint,) = checkpoints
        chosen = subject.candidates[subject.winner([candidate["score"] for candidate in evidence])]
        if chosen.reference.request_id != checkpoint.request_id:
            raise ValueError("Collected Best result differs from its selected Train subject.")
        best = project_best_subject(subject, chosen, success.attempt, checkpoint, evidence)
    return EvaluationAccount(
        receipt=receipt, states=states_ref(manifest), checkpoint_gaps=gaps,
        placement="live" if manifest.metadata.get("placement") == "live" else "ordinary",
        manifest_object=manifest_object, subject_input=bound,
        checkpoint_source=checkpoint_source,
        checkpoint_sources=() if single else checkpoints,
        bound_subject=best,
        trials=trials,
    )


def _evaluation_replicates(store: ImmutableArtifactBlobProvider, states: DatasetProductRef) -> int | None:
    from feedbax.persistence.dataset import open_stored_dataset
    from feedbax.persistence.evaluation_trial_records import read_trial_layout

    with open_stored_dataset(store, states) as dataset:
        if "trial" in dataset.descriptor.dimensions:
            read_trial_layout(dataset.descriptor)
        count = dataset.descriptor.dimensions.get(REPLICATE_DIM)
        if count == 0:
            raise ValueError("The retained Evaluate has no replicate members.")
        return count


def project_best_subject(
    rank: BestRank, chosen: BestCandidate, attempt: str, checkpoint: StudioTrainCheckpointSource, evidence: Any,
) -> StudioBoundBestSubject:
    selection = {
        "metric": rank.metric, "order": rank.order, "count": rank.count,
        "candidates": [item.model_dump(mode="json") for item in rank.candidates],
        "evidence": evidence,
    }
    if rank.group:
        selection["group"] = rank.group
    digest = sha256(canonical_json_v2_bytes(selection)).hexdigest()
    return StudioBoundBestSubject(
        key=rank.key, variant=chosen.variant, row=chosen.row, consumer_job_id=attempt,
        producer_job_id=checkpoint.job_id, producer_request_id=checkpoint.request_id,
        completed_updates=checkpoint.completed_updates, selection_sha256=digest,
    )


