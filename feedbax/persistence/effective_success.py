"""Bind inputs and publish typed successful results in the immutable Store."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
import os
from typing import TYPE_CHECKING

from pydantic import JsonValue, TypeAdapter, ValidationError

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.checkpoint_projection import CheckpointOccurrenceRef, ContinuationOccurrence
from feedbax.contracts.execution_target import AttemptTarget, LOCAL_TARGET
from feedbax.contracts.effective_success import (
    INDEX_REF,
    Bindings,
    ExcludedInputs,
    BoundMember,
    Product,
    Products,
    RequestObject,
    Selection,
    Success,
    SuccessIndex,
    UncommittedReceipt,
    decode_success_index,
    exact_model_checkpoint_input,
    kept_form,
    read_committed_success,
    read_effective_request,
    select_bound_product,
)
from feedbax.contracts.request_identity import (
    DecodedRequest,
    EncodedRequest,
    effective_binding_id,
    retained_request_inputs,
)
from feedbax.contracts.request_refs import (
    BestRank,
    ConditionalProduct,
    ContentRef,
    EffectiveBindingId,
    InputMember,
    ProductRef,
    RequestId,
    RequestInputs,
)
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef, read_store_closure_ref
from feedbax.contracts.strict_json import StrictJsonError
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, RootedImports, content_object_ref
from feedbax.persistence.checkpoint_publication import checkpoint_model_objects, checkpoint_series_objects
from feedbax.persistence.receipt_content import continuation_objects, verify_success_content
from feedbax.persistence.evaluation_subject import (
    evaluation_subject_objects,
    terminal_train_subject_at,
    verify_evaluation_success_evidence,
)
from feedbax.persistence.store_damage import (
    EVALUATION_DETAIL, KnownDamage, checking_explicitly, damaged_digests, require_sound,
)

if TYPE_CHECKING:
    from feedbax.contracts.code_validity import ReceiptEvidence
    from feedbax.contracts.effective_success import TerminalTrainSubject
    from feedbax.plugins.declarations import DistributionSource


class PublicationConflict(ValueError):
    """The index generation moved before publication."""


class ReceiptFormatError(ValueError):
    """The retained receipt or its evidence fails the current format."""


@dataclass(frozen=True)
class PublishedSuccess:
    ref: ContentObjectRef
    receipt: Success


def run_ref_name(request_id: RequestId) -> str:
    return f"runs/{request_id.partition(':')[0]}/{request_id}"


def _receipt_root(selection: StoreClosureRef) -> ReceiptRoot:
    if len(selection.roots) != 1 or not isinstance(root := selection.roots[0], ReceiptRoot):
        raise ValueError("A run ref requires one exact receipt root")
    return root


_REQUEST_ID = TypeAdapter(RequestId)


type TerminalReader = Callable[[ContentObjectRef, RequestId, ProductRef | None], TerminalTrainSubject]


def terminal_train_subject(
    store: ImmutableArtifactBlobProvider, run: str, *, read: TerminalReader | None = None,
) -> TerminalTrainSubject | None:
    """Read an exact terminal model using the authoritative run ref."""
    request_id = _REQUEST_ID.validate_python(run)
    if not request_id.startswith("train:"):
        raise ValueError(f"Evaluate subject {request_id!r} is not a Train result")
    name = run_ref_name(request_id)
    if not os.path.lexists(store._ref_path(name)):
        return None

    def section() -> TerminalTrainSubject | None:
        value = store.read_ref(name)
        if value is None:
            return None
        root = _receipt_root(read_store_closure_ref(value))
        if read is not None:
            return read(root.receipt, request_id, root.product)
        return terminal_train_subject_at(store, root.receipt, request_id, selection=root.product)

    return store.read_section(section)


def request_object(
    request_id: RequestId, data: bytes, documents: Mapping[str, bytes],
    add: Callable[[bytes, str], ContentObjectRef] = lambda data, _: content_object_ref(data),
) -> RequestObject:
    """The Store objects of a request whose bytes are ``data`` and whose factored documents are ``documents``, each
    given to ``add`` with its root's namespace."""
    return RequestObject(
        id=request_id,
        object=add(data, "proof-effective-request"),
        documents=tuple(add(raw, "proof-effective-document") for _, raw in sorted(documents.items())),
    )


def store_request(store: ImmutableArtifactBlobProvider, request: EncodedRequest) -> RequestObject:
    imports = RootedImports(store)
    stored = request_object(request.id, request.data, request.documents, imports.add)
    imports.commit()
    return stored


class SuccessView:
    """One committed index generation, shared by binding and successful-result lookup."""

    def __init__(self, store: ImmutableArtifactBlobProvider):
        self.store = store
        try:
            store._ref_path(INDEX_REF).lstat()
        except FileNotFoundError:
            self._expected = None
        else:
            self._expected = store.read_ref(INDEX_REF)
        self._index = decode_success_index(self._expected)

    def read_request(self, request: RequestObject) -> DecodedRequest:
        from feedbax.persistence.stored_request import read_stored_request

        return read_stored_request(self.store, request)

    def read_receipt(self, ref: ContentObjectRef) -> Success:
        return read_committed_success(self._index, ref, self.store.get_object)

    def read_result_evidence(self, receipt: Success) -> ReceiptEvidence | None:
        from feedbax.persistence.evidence import read_result_evidence

        return read_result_evidence(self.store, receipt)

    def read_execution_evidence(self, ref: ContentObjectRef) -> ReceiptEvidence:
        from feedbax.persistence.evidence import read_execution_evidence

        return read_execution_evidence(self.store, ref)

    def read_source(self, ref: ContentObjectRef) -> bytes:
        return self.store.get_object(ref)

    def terminal_train_subject(self, run: RequestId) -> TerminalTrainSubject | None:
        return terminal_train_subject(self.store, run)

    def terminal_train_subject_at(
        self, receipt: ContentObjectRef, request: RequestId, selection: ProductRef | None = None,
    ) -> TerminalTrainSubject:
        """The model product ``selection`` of ``request`` chooses in the committed receipt ``receipt``, by default its
        last."""
        from feedbax.persistence.evaluation_subject import terminal_train_subject_at

        return terminal_train_subject_at(self.store, receipt, request, selection=selection)

    def evidence_objects(self, receipt: Success) -> tuple[ContentObjectRef, ...]:
        from feedbax.persistence.evidence import receipt_evidence_objects

        return tuple(receipt_evidence_objects(self.store, receipt))

    def owned_objects(self, ref: ContentObjectRef, receipt: Success) -> tuple[ContentObjectRef, ...]:
        from feedbax.persistence.receipt_closure import result_objects

        return result_objects(self.store, ref, receipt, self.evidence_objects(receipt))

    def require_sound(self, ref: ContentObjectRef) -> None:
        require_sound(self.store, ref)

    def damaged(self) -> frozenset[str]:
        """The digests of the objects the Store has a damage record for; a result owns none of them in the ordinary
        case, so its owned objects are listed only when there are some."""
        if checking_explicitly(self.store):
            return frozenset()
        return frozenset(damaged_digests(self.store))

    def read_current_format(self, ref: ContentObjectRef) -> Success:
        """Read the receipt and its format-dependent evidence without opening product tensors."""
        from feedbax.persistence.canonical_train import StoredTrainBinding

        try:
            receipt = self.read_receipt(ref)
            bindings = []
            for members in receipt.inputs.values():
                for member in members:
                    if source := member.checkpoint_model:
                        bindings.append(source.publication.train_binding)
                    if series := member.checkpoint_series:
                        bindings.extend(item.train_binding for item in series.checkpoints)
                        if series.closure is not None:
                            bindings.append(series.closure.checkpoint.train_binding)
                    if subject := member.evaluation_subject:
                        bindings.extend(item.train_binding for item in subject.checkpoints)
                        bindings.extend(item.checkpoint.train_binding for item in subject.ranked_candidates)
                        if subject.closure is not None:
                            bindings.append(subject.closure.checkpoint.train_binding)
            for binding in {ref.root: ref for ref in bindings}.values():
                StoredTrainBinding.model_validate_json(self.store.get_object(binding))
            self.evidence_objects(receipt)
            if (manifest := receipt.evaluation_manifest) is not None:
                from feedbax.contracts.jobs import JobReceipt
                from feedbax.persistence.canonical_evaluate import decode_evaluation_manifest, evaluation_manifest_id

                decode_evaluation_manifest(
                    self.store, self.store.get_object(manifest), manifest, receipt.attempt, receipt.request.id,
                    JobReceipt(manifest_id=evaluation_manifest_id(receipt.attempt), manifest_sha256=manifest.sha256),
                )
        except (ValidationError, StrictJsonError) as error:
            raise ReceiptFormatError("Result evidence fails the current Store format.") from error
        return receipt

    @staticmethod
    def _require_readable_train_metrics(receipt: Success) -> None:
        if receipt.request.id.startswith("train:") and "metrics" in receipt.products:
            from feedbax.persistence.train_metrics import train_metrics_ref

            train_metrics_ref(receipt)

    def resolve(
        self, request: DecodedRequest, member: InputMember, origin: ContentObjectRef | None,
    ) -> BoundMember:
        reference = member.reference
        if isinstance(reference, ContentRef):
            verify_success_content(self.store, reference)
            return BoundMember(key=member.key, content=reference)
        if isinstance(reference, BestRank):
            raise ValueError("Best requires an authenticated Host selection")
        if origin is None:
            raise ValueError(f"Producer success is unavailable for {member.key!r}")
        producer = self.read_receipt(origin)
        self._require_readable_train_metrics(producer)
        if isinstance(reference, ConditionalProduct):
            from feedbax.persistence.train_metrics import passes_final_metric_condition

            if not passes_final_metric_condition(self.store, producer, reference):
                raise ValueError("The producer's final metrics do not meet the rule")
        else:
            read_effective_request(producer, self.store.get_object)
        product, occurrence = select_bound_product(request, reference, producer)
        verify_success_content(self.store, product)
        return BoundMember(
            key=member.key,
            content=product.recorded,
            descriptor=product.descriptor,
            selection=Selection(receipt=origin, member=product.name, occurrence=occurrence),
            kept=isinstance(product, Product),
        )

    def _verify_bound(self, decoded: DecodedRequest, member: InputMember, bound: BoundMember) -> None:
        if bound.checkpoint_bound:
            exact = exact_model_checkpoint_input(decoded)
            if exact is None or exact[1] != member:
                raise ValueError("Unexpected checkpoint model evidence")
            objects = checkpoint_model_objects if bound.checkpoint_model is not None else checkpoint_series_objects
            for ref in objects(self.store, member, bound):
                require_sound(self.store, ref)
                self.store.verify_object(ref)
        elif bound.evaluation_subject is not None:
            for ref in evaluation_subject_objects(self.store, decoded, member, bound):
                require_sound(self.store, ref)
                self.store.verify_object(ref)
        else:
            origin = bound.selection.receipt if bound.selection else None
            if self.resolve(decoded, member, origin) != bound:
                raise ValueError(f"Receipt input provenance differs for {member.key!r}")

    def bind(
        self, request: RequestObject, *, origins: Mapping[RequestId, ContentObjectRef] | None = None,
        checkpoint_bound: BoundMember | None = None, excluded: ExcludedInputs | None = None,
    ) -> tuple[EffectiveBindingId, Bindings]:
        decoded = self.read_request(request)
        retained = self.retained_inputs(decoded, excluded or {})
        checkpoint = exact_model_checkpoint_input(decoded)
        if (checkpoint is None) != (checkpoint_bound is None):
            raise ValueError("Analyze requires the exact Host checkpoint binding")
        model_member = checkpoint[1] if checkpoint is not None else None
        if model_member is not None and checkpoint_bound is not None:
            self._verify_bound(decoded, model_member, checkpoint_bound)
        if origins is None:
            origin = self._index.authored_ref
        else:
            expected = {
                member.reference.request_id
                for members in retained.values()
                for member in members
                if member != model_member and isinstance(member.reference, ProductRef)
            }
            if origins.keys() != expected:
                raise ValueError("Explicit origins must cover the exact authored producer requests")
            origin = origins.get
        inputs = {
            role: tuple(
                checkpoint_bound if member == model_member and checkpoint_bound is not None else self.resolve(
                    decoded, member,
                    origin(member.reference.request_id)
                    if isinstance(member.reference, ProductRef)
                    else None,
                )
                for member in members
            )
            for role, members in retained.items()
        }
        return effective_binding_id(decoded, inputs, excluded=excluded), inputs

    def read_success(self, receipt_ref: ContentObjectRef) -> PublishedSuccess:
        receipt = self.read_receipt(receipt_ref)
        self._require_readable_train_metrics(receipt)
        decoded = read_effective_request(receipt, self.store.get_object)
        self._verify_inputs(decoded, receipt.inputs, receipt.excluded)
        if receipt.evaluation_manifest is not None:
            verify_evaluation_success_evidence(self.store, receipt)
        for products in receipt.products.values():
            for product in products:
                verify_success_content(self.store, product)
        if receipt.continuation is not None:
            for slot_ref in continuation_objects(receipt.continuation):
                require_sound(self.store, slot_ref)
                self.store.verify_object(slot_ref)
        return PublishedSuccess(receipt_ref, receipt)

    def verify_bindings(
        self, request: RequestObject, bindings: Bindings, *, excluded: ExcludedInputs | None = None,
    ) -> EffectiveBindingId:
        """Authenticate a frozen binding without consulting current producer aliases."""
        decoded = self.read_request(request)
        effective = effective_binding_id(decoded, bindings, excluded=excluded)
        self._verify_inputs(decoded, bindings, excluded or {})
        return effective

    def retained_inputs(self, decoded: DecodedRequest, excluded: ExcludedInputs) -> RequestInputs:
        if not excluded:
            return decoded.inputs

        from feedbax.persistence.metric_exclusion import exclusion_objects

        if decoded.kind not in {"analyze", "render", "report"}:
            raise ValueError("Only a gathered input can omit an excluded producer")
        retained = retained_request_inputs(decoded, excluded)
        if not all(retained.values()):
            raise ValueError("A successful gather requires a chosen member for each input")
        for role, members in decoded.inputs.items():
            for member in members:
                if (proof := excluded.get(role, {}).get(member.key)) is not None:
                    assert isinstance(member.reference, ProductRef)
                    for ref in exclusion_objects(self.store, proof, member.reference.request_id):
                        require_sound(self.store, ref)
        return retained

    def _verify_inputs(self, decoded: DecodedRequest, bindings: Bindings, excluded: ExcludedInputs) -> None:
        for role, members in self.retained_inputs(decoded, excluded).items():
            for member, bound in zip(members, bindings[role], strict=True):
                self._verify_bound(decoded, member, bound)

    def read_owned_success(self, receipt_ref: ContentObjectRef) -> PublishedSuccess:
        """Verify committed replay evidence without rereading historical inputs."""
        from feedbax.persistence.receipt_closure import ReceiptClosure

        closure = ReceiptClosure(self.store, self._index)
        receipt = closure.receipt_at(receipt_ref)
        self._require_readable_train_metrics(receipt)
        for ref in closure.owned_objects(receipt_ref):
            require_sound(self.store, ref)
            self.store.verify_object(ref)
        read_effective_request(receipt, self.store.get_object)
        if receipt.evaluation_manifest is not None:
            verify_evaluation_success_evidence(self.store, receipt, verify_bound_closure=False)
        return PublishedSuccess(receipt_ref, receipt)

    def owned_damage(self, attempt: str, ref: ContentObjectRef) -> str | None:
        """Say why this result's current read dependencies cannot be read, without rereading its product bytes."""
        if self.attempt_ref(attempt) != ref:
            raise ValueError(f"Receipt differs from the indexed attempt {attempt!r}")
        try:
            receipt = self.read_receipt(ref)
            if receipt.attempt != attempt:
                raise ValueError(f"Receipt differs from the indexed attempt {attempt!r}")
            self._require_readable_train_metrics(receipt)
            if damaged := self.damaged():
                for member in self.owned_objects(ref, receipt):
                    if member.sha256 in damaged:
                        self.require_sound(member)
        except (OSError, KeyError, ValueError) as error:
            return str(error)
        return None

    def authored_ref(self, request_id: RequestId) -> ContentObjectRef | None:
        return self._index.authored_ref(request_id)

    def authored(self, request_id: RequestId) -> PublishedSuccess | None:
        ref = self.authored_ref(request_id)
        if ref is None:
            return None
        result = self.read_success(ref)
        if result.receipt.request.id != request_id:
            raise ValueError("Authored index entry points to a different request")
        return result

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        return self._index.attempt_ref(attempt)

    def attempt_refs(self) -> Mapping[str, ContentObjectRef]:
        """Every attempt with its newest receipt."""
        return self._index.attempt_refs()

    def receipt_attempt(self, ref: ContentObjectRef) -> str | None:
        """The attempt the index commits this receipt to, without reading the receipt."""
        return next((attempt for attempt, held in self._index.attempt_refs().items() if held == ref), None)

    def read_attempt(self, attempt: str) -> PublishedSuccess | None:
        ref = self.attempt_ref(attempt)
        return None if ref is None else self.read_success(ref)

    def lookup(self, request: RequestObject) -> PublishedSuccess | None:
        effective, _ = self.bind(request)
        ref = self._index.effective.get(effective)
        if ref is None:
            return None
        result = self.read_success(ref)
        if result.receipt.effective != effective:
            raise ValueError("Effective index entry points to different bindings")
        return result

    def admit_collected(
        self, receipt_ref: ContentObjectRef, *, attempt: str, request_id: RequestId,
        supersession_times: Mapping[str, datetime], promote: bool,
        expected_target: AttemptTarget | None = None,
        selection: StoreClosureRef | None = None,
        custody: Mapping[str, tuple[ContentObjectRef, ...]] | None = None,
    ) -> PublishedSuccess:
        """Admit exact transferred bytes and update visibility in one Store generation. An imported ``selection``
        brings the ``custody`` of the attempts it carries, as `adopt_custody` commits it."""
        from feedbax.persistence.receipt_closure import ReceiptClosure

        with self.store._exclusive_lock():
            closure = ReceiptClosure(self.store, custody=self._index)
            receipt = closure.receipt_at(receipt_ref)
            if (receipt.attempt, receipt.request.id) != (attempt, request_id):
                raise ValueError("Collected receipt differs from the expected attempt and request")
            if expected_target is not None and receipt.target != expected_target:
                raise ValueError("Collected receipt differs from the expected execution target")
            if selection is not None:
                if _receipt_root(selection).receipt != receipt_ref or not promote:
                    raise ValueError("Imported selection differs from the receipt being admitted")
                current = self._index.authored_ref(request_id)
                if current not in (None, receipt_ref):
                    raise PublicationConflict(
                        f"Run {request_id} already has receipt {current.sha256}; incoming receipt is {receipt_ref.sha256}"
                    )
                adopted = self._adopted(custody or {}, supersession_times)
                if adopted is not None:
                    closure = ReceiptClosure(self.store, custody=adopted)
                self._verify_collected_objects(closure.walk(selection))
                if adopted is not None:
                    self._commit(adopted)
                if current == receipt_ref:
                    selection = StoreClosureRef(roots=(ReceiptRoot(receipt=receipt_ref),))
                self._publish_run_ref(request_id, selection, previous=None, importing=True)
                return PublishedSuccess(receipt_ref, receipt)
            graph = closure.for_admission(receipt_ref)
            authored = dict(self._index.authored)
            effective = dict(self._index.effective)
            attempts = dict(self._index.attempts)
            times = dict(self._index.supersession_times)
            current = authored.get(request_id)
            if promote:
                if current not in (None, receipt_ref, receipt.supersedes):
                    raise PublicationConflict("Destination has a different authored success")
                authored[request_id] = receipt_ref
                if effective.get(receipt.effective) in (None, receipt_ref, receipt.supersedes):
                    effective[receipt.effective] = receipt_ref

            for ref, result in graph.receipts:
                if attempts.setdefault(result.attempt, ref) != ref:
                    raise PublicationConflict("Destination attempt names a different success receipt")
                if result.supersedes is not None:
                    when = supersession_times.get(ref.sha256)
                    if when is None or times.setdefault(ref.sha256, when) != when:
                        raise PublicationConflict("Collected receipt has missing or conflicting supersession time")

            self._verify_collected_objects(graph.objects)
            if promote:
                self._check_run_predecessor(request_id, receipt_ref, receipt.supersedes)
            self._commit_index(SuccessIndex(
                authored=authored, effective=effective, attempts=attempts, supersession_times=times,
            ))
            if promote:
                self._publish_run_ref(request_id, StoreClosureRef(roots=(ReceiptRoot(receipt=receipt_ref),)),
                                      previous=receipt.supersedes)
        return PublishedSuccess(receipt_ref, receipt)

    def adopt_custody(
        self, custody: Mapping[str, tuple[ContentObjectRef, ...]], times: Mapping[str, datetime],
    ) -> None:
        """Commit, for each attempt a transfer carried, its newest custody receipt as the attempt's entry, with the
        chain's supersession times. An attempt this Store already names keeps its entry: custody is a fact about one
        Store, and its bytes leave it only by a release run on it."""
        with self.store._exclusive_lock():
            self._expected = self.store.read_ref(INDEX_REF)
            self._index = decode_success_index(self._expected)
            if (adopted := self._adopted(custody, times)) is not None:
                self._commit(adopted)

    def _adopted(
        self, custody: Mapping[str, tuple[ContentObjectRef, ...]], times: Mapping[str, datetime],
    ) -> SuccessIndex | None:
        """The index with the carried custody of the attempts it does not name; None when it names them all."""
        index = self._index
        adopted = {attempt: chain for attempt, chain in custody.items() if index.attempt_ref(attempt) is None}
        if not adopted:
            return None
        return SuccessIndex(
            authored=index.authored, effective=index.effective,
            attempts={**index.attempts, **{attempt: chain[0] for attempt, chain in adopted.items()}},
            supersession_times={**index.supersession_times, **{
                ref.sha256: times[ref.sha256] for chain in adopted.values() for ref in chain if ref.sha256 in times
            }},
        )

    def _commit(self, updated: SuccessIndex) -> None:
        self._commit_index(updated)
        self._expected = updated.model_dump(mode="json")
        self._index = updated

    def _verify_collected_objects(self, objects: tuple[ContentObjectRef, ...]) -> None:
        """Require each object present at its size with no known damage. The transfer that brought or reused it
        verified its bytes before the lock was taken; reading them again is `feedbax check`'s."""
        for ref in objects:
            require_sound(self.store, ref)
            if self.store.object_path(ref).lstat().st_size != ref.size_bytes:
                raise ArtifactBlobIntegrityError(f"collected object changed size: {ref.object_id}")

    def _check_run_predecessor(
        self, request_id: RequestId, receipt: ContentObjectRef, previous: ContentObjectRef | None,
    ) -> dict[str, JsonValue] | None:
        value = self.store.read_ref(run_ref_name(request_id))
        if value is not None:
            current = _receipt_root(read_store_closure_ref(value)).receipt
            if current not in (receipt, previous):
                try:
                    SuccessView(self.store).read_current_format(current)
                except ReceiptFormatError:
                    return value  # A prior format can remain on disk after the new index commits.
                except UncommittedReceipt:
                    pass  # An imported receipt has a run ref and no index entry.
                raise PublicationConflict(
                    f"Run {request_id} already has receipt {current.sha256}; incoming receipt is {receipt.sha256}"
                )
        return value

    def _publish_run_ref(
        self, request_id: RequestId, selection: StoreClosureRef, *, previous: ContentObjectRef | None,
        importing: bool = False,
    ) -> None:
        receipt = _receipt_root(selection).receipt
        expected = self._check_run_predecessor(request_id, receipt, previous)
        if expected is not None and (
            importing or _receipt_root(read_store_closure_ref(expected)).receipt == receipt
        ):
            return
        if not self.store.compare_and_swap_ref(
            run_ref_name(request_id), expected=expected, replacement=selection.model_dump(mode="json"),
        ):
            raise PublicationConflict(f"Run {request_id} moved during publication")

    def ensure_published_run_ref(self, ref: ContentObjectRef, receipt: Success) -> None:
        """Reconcile the ordinary ref when replay observes an already committed result."""
        with self.store._exclusive_lock():
            index = decode_success_index(self.store.read_ref(INDEX_REF))
            if index.authored_ref(receipt.request.id) == ref:
                self._publish_run_ref(
                    receipt.request.id, StoreClosureRef(roots=(ReceiptRoot(receipt=ref),)),
                    previous=receipt.supersedes,
                )

    def publish(
        self, request: RequestObject, *, attempt: str, products: Products
    ) -> PublishedSuccess:
        return self._publish(request, attempt, products, bindings=None)

    def publish_bound(
        self, request: RequestObject, *, attempt: str, products: Products, bindings: Bindings,
        continuation: ContinuationOccurrence | None = None,
        recovery: CheckpointOccurrenceRef | None = None,
        evaluation_manifest: ContentObjectRef | None = None,
        provider: DistributionSource | None = None,
        target: AttemptTarget = LOCAL_TARGET,
        execution_evidence: ContentObjectRef | None = None, excluded: ExcludedInputs | None = None,
    ) -> PublishedSuccess:
        """Commit an accepted attempt using its pinned bindings, including on replay."""
        return self._publish(
            request, attempt, products, bindings=bindings, continuation=continuation, recovery=recovery,
            evaluation_manifest=evaluation_manifest, provider=provider, target=target,
            execution_evidence=execution_evidence, excluded=excluded,
        )

    def keep(self, ref: ContentObjectRef) -> PublishedSuccess:
        """Supersede the authored receipt `ref`, whose not-kept products' bytes are now in the Store, with the same
        result kept: the same attempt, inputs and execution evidence, each product in its kept form. The products'
        objects are verified first. Keeping a result kept already returns its receipt."""
        with self.store._exclusive_lock():
            receipt = self.read_receipt(ref)
            if self._index.authored_ref(receipt.request.id) != ref:
                raise PublicationConflict(f"Receipt {ref.sha256} is no longer the authored result of its request")
            products = kept_form(receipt.products)
            if products == receipt.products:
                return PublishedSuccess(ref, receipt)
            kept = receipt.model_copy(update={"products": products, "supersedes": ref})
            for members in products.values():
                for product in members:
                    verify_success_content(self.store, product)
            kept_ref = self.store.store_object(canonical_json_v2_bytes(kept.model_dump(mode="json")))
            self._commit_index(SuccessIndex(
                authored={**self._index.authored, receipt.request.id: kept_ref},
                effective={**self._index.effective, receipt.effective: kept_ref},
                attempts={**self._index.attempts, receipt.attempt: kept_ref},
                supersession_times={**self._index.supersession_times, kept_ref.sha256: datetime.now(UTC)},
            ))
            self._publish_run_ref(
                receipt.request.id, StoreClosureRef(roots=(ReceiptRoot(receipt=kept_ref),)), previous=ref,
            )
        return PublishedSuccess(kept_ref, kept)

    def _publish(
        self, request: RequestObject, attempt: str, products: Products, *, bindings: Bindings | None,
        continuation: ContinuationOccurrence | None = None,
        recovery: CheckpointOccurrenceRef | None = None,
        evaluation_manifest: ContentObjectRef | None = None,
        provider: DistributionSource | None = None,
        target: AttemptTarget = LOCAL_TARGET,
        execution_evidence: ContentObjectRef | None = None, excluded: ExcludedInputs | None = None,
    ) -> PublishedSuccess:
        from feedbax.persistence.evidence import read_staged_evidence, release_staged_evidence, verify_execution_replay

        exclusions = excluded or {}
        with self.store._exclusive_lock():
            if existing := self._index.attempt_ref(attempt):
                if bindings is None:
                    raise ValueError("This attempt already published a success")
                published = self.read_owned_success(existing)
                if (
                    published.receipt.request, published.receipt.products, published.receipt.inputs,
                    published.receipt.continuation, published.receipt.recovery, published.receipt.evaluation_manifest,
                    published.receipt.provider, published.receipt.target, published.receipt.excluded,
                ) != (request, products, bindings, continuation, recovery, evaluation_manifest, provider, target, exclusions):
                    raise ValueError("Published attempt has different request, bindings, or products")
                verify_execution_replay(published.receipt, execution_evidence)
                self.ensure_published_run_ref(existing, published.receipt)
                if execution_evidence is not None:
                    release_staged_evidence(self.store, attempt)
                return published
            if execution_evidence is not None:
                read_staged_evidence(self.store, attempt, execution_evidence)
            if bindings is None:
                effective, inputs = self.bind(request)
            else:
                effective = self.verify_bindings(request, bindings, excluded=exclusions)
                inputs = bindings
            previous = self._index.authored_ref(request.id)
            supersedes = previous
            if previous is not None:
                try:
                    prior = self.read_current_format(previous)
                except ReceiptFormatError:
                    supersedes = None
                except KnownDamage as error:
                    if error.observation.expected != previous and error.observation.verifier != EVALUATION_DETAIL:
                        raise
                    # The authenticated index still pins the exact superseded receipt, whose damage or unreadable
                    # detail is why it is replaced.
                else:
                    if prior.request.id != request.id:
                        raise ValueError("Superseded receipt belongs to a different authored request")
            receipt = Success(
                request=request,
                attempt=attempt,
                target=target,
                effective=effective,
                inputs=inputs,
                excluded=exclusions,
                products=products,
                supersedes=supersedes,
                continuation=continuation,
                recovery=recovery,
                evaluation_manifest=evaluation_manifest,
                provider=provider,
                evidence=execution_evidence,
            )
            if evaluation_manifest is not None:
                verify_evaluation_success_evidence(self.store, receipt)
            for members in receipt.products.values():
                for product in members:
                    verify_success_content(self.store, product)
            if continuation is not None:
                for slot_ref in continuation_objects(continuation):
                    self.store.verify_object(slot_ref)
            raw = canonical_json_v2_bytes(receipt.model_dump(mode="json"))
            ref = (
                self.store.store_rooted_object(raw, namespace="proof-effective-receipt")
                if bindings is None else self.store.store_object(raw)
            )
            times = dict(self._index.supersession_times)
            if supersedes is not None:
                times[ref.sha256] = datetime.now(UTC)
            updated = SuccessIndex(
                authored={**self._index.authored, request.id: ref},
                effective={**self._index.effective, effective: ref},
                attempts={**self._index.attempts, attempt: ref},
                supersession_times=times,
            )
            self._check_run_predecessor(request.id, ref, previous)
            self._commit_index(updated)
            self._publish_run_ref(request.id, StoreClosureRef(roots=(ReceiptRoot(receipt=ref),)), previous=previous)
            if execution_evidence is not None:
                release_staged_evidence(self.store, attempt)
        return PublishedSuccess(ref, receipt)

    def _commit_index(self, updated: SuccessIndex) -> None:
        if not self.store.compare_and_swap_ref(
            INDEX_REF, expected=self._expected, replacement=updated.model_dump(mode="json"),
        ):
            raise PublicationConflict("Successful-result index moved during publication")
