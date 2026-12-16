"""Bind inputs and publish typed successful results in the immutable Store."""

from __future__ import annotations

from collections.abc import Callable, Container, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
import os
from types import MappingProxyType
from typing import TYPE_CHECKING

from pydantic import JsonValue, TypeAdapter, ValidationError

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.checkpoint_projection import CheckpointOccurrenceRef, ContinuationOccurrence
from feedbax.contracts.execution_target import AttemptTarget, LOCAL_TARGET
from feedbax.contracts.effective_success import (
    Bindings,
    ExcludedInputs,
    BoundMember,
    Product,
    Products,
    ReceiptProduct,
    RequestObject,
    Selection,
    Success,
    UncommittedReceipt,
    exact_model_checkpoint_input,
    kept_form,
    last_checkpoint,
    states_made,
    read_committed_success,
    read_effective_request,
    read_success_object,
    select_bound_products,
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
    ReadItems,
    RequestInputs,
    by_member,
)
from feedbax.contracts.outputs import joins_items
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef, read_store_closure_ref
from feedbax.contracts.strict_json import StrictJsonError
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, ObjectBatch, content_object_ref
from feedbax.persistence.committed import (
    Attempts, CommittedResults, attempt_ref_name, attempt_value, run_receipt, run_ref_name,
)
from feedbax.persistence.checkpoint_publication import checkpoint_model_objects, checkpoint_series_objects
from feedbax.persistence.receipt_content import continuation_objects, verify_success_content
from feedbax.persistence.trash import InTrash
from feedbax.persistence.evaluation_subject import (
    evaluation_subject_objects,
    terminal_train_subject_at,
    verify_evaluation_success_evidence,
)
from feedbax.persistence.store_damage import (
    EVALUATION_DETAIL, KnownDamage, checking_explicitly, opening, outstanding_digests, require_sound,
)

if TYPE_CHECKING:
    from feedbax.contracts.code_validity import ReceiptEvidence
    from feedbax.contracts.effective_success import TerminalTrainSubject
    from feedbax.plugins.declarations import DistributionSource


class PublicationConflict(ValueError):
    """A ref the publication read moved before it was written."""


class ResultChangedHere(PublicationConflict):
    """A collected attempt does not supersede the request's result in the destination: that result changed after
    the attempt's machine was given the one it supersedes."""


class ReceiptFormatError(ValueError):
    """The retained receipt or its evidence fails the current format."""


@dataclass(frozen=True)
class PublishedSuccess:
    ref: ContentObjectRef
    receipt: Success
    differs: tuple[str, ...] = ()
    """The outputs a publication made again differently from the result it superseded (`_compared`), from the same inputs,
    code and environment on the same target. A replay of a publication already committed does not compare."""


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
        root = run_receipt(read_store_closure_ref(value))
        if read is not None:
            return read(root.receipt, request_id, root.product)
        return terminal_train_subject_at(store, root.receipt, request_id, selection=root.product)

    return store.read_section(section)


def request_object(
    request_id: RequestId, data: bytes, documents: Mapping[str, bytes],
    add: Callable[[bytes], ContentObjectRef] = content_object_ref,
) -> RequestObject:
    """The Store objects of a request whose bytes are ``data`` and whose factored documents are ``documents``, each
    given to ``add``."""
    return RequestObject(
        id=request_id, object=add(data), documents=tuple(add(raw) for _, raw in sorted(documents.items())),
    )


def store_request(store: ImmutableArtifactBlobProvider, request: EncodedRequest) -> RequestObject:
    imports = ObjectBatch(store)
    stored = request_object(request.id, request.data, request.documents, imports.add)
    imports.commit()
    return stored


def _named_product(products: Products, role: str, name: str) -> ReceiptProduct:
    return next(product for product in products[role] if product.name == name)


def _named_items(member: InputMember, items: tuple[BoundMember, ...]) -> tuple[str, ...] | None:
    """The items a bound member names, when it reads an output whose items its reader names."""
    reference = member.reference
    if not isinstance(reference, ProductRef) or not joins_items(reference.request_id, reference.role):
        return None
    return tuple(item.selection.member for item in items if item.selection is not None)


class SuccessView:
    """One view of the results a Store commits, shared by binding and successful-result lookup. Each ref it asks
    about is read once; a write reads again under the Store lock."""

    def __init__(self, store: ImmutableArtifactBlobProvider):
        self.store = store
        self._committed = CommittedResults(store)

    def read_request(self, request: RequestObject) -> DecodedRequest:
        from feedbax.persistence.stored_request import read_stored_request

        return read_stored_request(self.store, request)

    def read_receipt(self, ref: ContentObjectRef) -> Success:
        return read_committed_success(self._committed, ref, self.store.get_object)

    def held_receipt(self, ref: ContentObjectRef) -> Success | None:
        """The receipt at ``ref``, committed or not; None when the Store does not hold it."""
        return read_success_object(ref, self.store.get_object) if self.store.holds(ref) else None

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

        return result_objects(
            self.store, ref, receipt, self.newest_products(ref, receipt), self.evidence_objects(receipt),
        )

    def require_sound(self, ref: ContentObjectRef) -> None:
        require_sound(self.store, ref)

    def damaged(self) -> frozenset[str]:
        """The digests of the objects the Store has an outstanding damage record for; a result owns none of them in the
        ordinary case, so its owned objects are listed only when there are some."""
        if checking_explicitly(self.store):
            return frozenset()
        return outstanding_digests(self.store)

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
        items: tuple[str, ...] | None = None,
    ) -> tuple[BoundMember, ...]:
        """The items one authored member binds: its content, or what it selects of its producer's result, which for
        an output whose items its reader names is ``items``."""
        reference = member.reference
        if isinstance(reference, ContentRef):
            verify_success_content(self.store, reference)
            return (BoundMember(key=member.key, content=reference),)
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
        if joins_items(reference.request_id, reference.role) and reference.select is None:
            if items is None:
                raise ValueError(f"Input {member.key!r} names none of the items it reads")
            return self._named_members(member.key, reference, origin, items)
        products, occurrence = select_bound_products(request, reference, producer, items)
        newest = self.newest_products(origin, producer)
        for product in products:
            with opening(reference.request_id, f"{reference.role}/{product.name}"):
                verify_success_content(self.store, _named_product(newest, reference.role, product.name))
        return tuple(
            BoundMember(
                key=member.key,
                content=product.recorded,
                descriptor=product.descriptor,
                selection=Selection(receipt=origin, member=product.name, occurrence=occurrence),
                kept=isinstance(product, Product),
            )
            for product in products
        )

    def newest_products(self, ref: ContentObjectRef, receipt: Success) -> Products:
        """The products of ``receipt`` (at ``ref``) in the form its attempt's newest receipt states them: where they
        are now. A product since released is not kept there, and its bytes are not looked for."""
        from feedbax.persistence.outputs import read_result

        return read_result(self, ref).receipt.products if self.attempt_ref(receipt.attempt) not in (None, ref) else (
            receipt.products
        )

    def _named_members(
        self, key: str, reference: ProductRef, origin: ContentObjectRef, items: tuple[str, ...],
    ) -> tuple[BoundMember, ...]:
        """The items ``items`` names of ``reference``'s output, from the newest receipt of ``origin``'s attempt, which
        states its whole result (`read_result`)."""
        from feedbax.persistence.outputs import read_result

        bound = []
        reading = read_result(self, origin)
        for item in reading.named(reference.role, items):
            with opening(reference.request_id, f"{reference.role}/{item.product.name}"):
                verify_success_content(self.store, item.product)
            bound.append(BoundMember(
                key=key, content=item.product.recorded, descriptor=item.product.descriptor,
                selection=Selection(receipt=reading.ref, member=item.product.name),
                kept=isinstance(item.product, Product),
            ))
        return tuple(bound)

    def _verify_bound(self, decoded: DecodedRequest, member: InputMember, items: tuple[BoundMember, ...]) -> None:
        bound = items[0]
        if bound.checkpoint_bound or bound.evaluation_subject is not None:
            if len(items) != 1:
                raise ValueError(f"Input {member.key!r} binds one Model")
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
        elif _named_items(member, items) is not None:
            # Each item is bound from the receipt that holds it; together they are one result's.
            effective = set()
            for item in items:
                assert item.selection is not None
                if self.resolve(decoded, member, item.selection.receipt, (item.selection.member,)) != (item,):
                    raise ValueError(f"Receipt input provenance differs for {member.key!r}")
                effective.add(self.read_receipt(item.selection.receipt).effective)
            if len(effective) != 1:
                raise ValueError(f"Input {member.key!r} binds items of more than one result")
        else:
            origin = bound.selection.receipt if bound.selection else None
            if self.resolve(decoded, member, origin, None) != items:
                raise ValueError(f"Receipt input provenance differs for {member.key!r}")

    def bind(
        self, request: RequestObject, *, origins: Mapping[RequestId, ContentObjectRef] | None = None,
        checkpoint_bound: BoundMember | None = None, excluded: ExcludedInputs | None = None,
        items: ReadItems = MappingProxyType({}),
    ) -> tuple[EffectiveBindingId, Bindings]:
        """Bind ``request``'s inputs from ``origins``; a member of an output whose items its reader names reads
        ``items``."""
        decoded = self.read_request(request)
        retained = self.retained_inputs(decoded, excluded or {})
        checkpoint = exact_model_checkpoint_input(decoded)
        if (checkpoint is None) != (checkpoint_bound is None):
            raise ValueError("Analyze requires the exact Host checkpoint binding")
        model_member = checkpoint[1] if checkpoint is not None else None
        if model_member is not None and checkpoint_bound is not None:
            self._verify_bound(decoded, model_member, (checkpoint_bound,))
        if origins is None:
            origin = self.authored_ref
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
                item
                for member in members
                for item in (
                    (checkpoint_bound,) if member == model_member and checkpoint_bound is not None else self.resolve(
                        decoded, member,
                        origin(member.reference.request_id)
                        if isinstance(member.reference, ProductRef)
                        else None,
                        items.get(role, {}).get(member.key),
                    )
                )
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
        for products in self.newest_products(receipt_ref, receipt).values():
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
            for member, items in zip(members, by_member(bindings[role]).values(), strict=True):
                self._verify_bound(decoded, member, items)

    def read_owned_success(self, receipt_ref: ContentObjectRef) -> PublishedSuccess:
        """Verify committed replay evidence without rereading historical inputs."""
        from feedbax.persistence.receipt_closure import ReceiptClosure

        closure = ReceiptClosure(self.store, self._committed)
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
        """Say why this result's current read dependencies cannot be read, without rereading its product bytes. A read
        of an object in the trash raises `InTrash`: the object is not damaged."""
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
        except InTrash:
            raise
        except (OSError, KeyError, ValueError) as error:
            return str(error)
        return None

    def authored_ref(self, request_id: RequestId) -> ContentObjectRef | None:
        return self._committed.authored_ref(request_id)

    def result_ref(self, request_id: RequestId) -> ContentObjectRef | None:
        """The request's current receipt, as `authored_ref` gives it or written by an import."""
        run = self._committed.run(request_id)
        return None if run is None else run_receipt(run).receipt

    def authored(self, request_id: RequestId) -> PublishedSuccess | None:
        ref = self.authored_ref(request_id)
        if ref is None:
            return None
        result = self.read_success(ref)
        if result.receipt.request.id != request_id:
            raise ValueError("Run ref points to a different request")
        return result

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        return self._committed.attempt_ref(attempt)

    def attempt_refs(self) -> Mapping[str, ContentObjectRef]:
        """Every attempt with its newest receipt: a whole-Store operation."""
        return self._committed.attempt_refs()

    def receipt_attempt(self, ref: ContentObjectRef) -> str | None:
        """The attempt whose newest receipt is at ``ref``, when that receipt can be read."""
        try:
            attempt = read_success_object(ref, self.store.get_object).attempt
        except (OSError, ValueError):
            return None
        return attempt if self.attempt_ref(attempt) == ref else None

    def read_attempt(self, attempt: str) -> PublishedSuccess | None:
        ref = self.attempt_ref(attempt)
        return None if ref is None else self.read_success(ref)

    def admit_collected(
        self, receipt_ref: ContentObjectRef, *, attempt: str, request_id: RequestId, promote: bool,
        expected_target: AttemptTarget | None = None,
        selection: StoreClosureRef | None = None,
        custody: Mapping[str, tuple[ContentObjectRef, ...]] | None = None,
    ) -> PublishedSuccess:
        """Admit exact transferred bytes and commit them here: an attempt ref for each attempt the admission brings,
        accepted now, and with ``promote`` the request's run ref. An imported ``selection`` brings the ``custody`` of
        the attempts it carries, as `adopt_custody` commits it, and its run ref is marked imported."""
        from feedbax.persistence.receipt_closure import ReceiptClosure

        with self.store._exclusive_lock():
            self._committed.forget()
            closure = ReceiptClosure(self.store, custody=self._committed)
            receipt = closure.receipt_at(receipt_ref)
            if (receipt.attempt, receipt.request.id) != (attempt, request_id):
                raise ValueError("Collected receipt differs from the expected attempt and request")
            if expected_target is not None and receipt.target != expected_target:
                raise ValueError("Collected receipt differs from the expected execution target")
            if selection is not None:
                if run_receipt(selection).receipt != receipt_ref or not promote:
                    raise ValueError("Imported selection differs from the receipt being admitted")
                current = self.authored_ref(request_id)
                if current not in (None, receipt_ref):
                    raise PublicationConflict(
                        f"Run {request_id} already has receipt {current.sha256}; incoming receipt is {receipt_ref.sha256}"
                    )
                adopted = self._adopted(custody or {})
                if adopted:
                    closure = ReceiptClosure(self.store, custody=Attempts(adopted, under=self._committed))
                self._verify_collected_objects(closure.walk(selection))
                self._commit_attempts(adopted)
                selection = (
                    StoreClosureRef(roots=(ReceiptRoot(receipt=receipt_ref),)) if current == receipt_ref
                    else selection.model_copy(update={"imported": True})
                )
                self._publish_run_ref(request_id, selection, previous=None, importing=True)
                return PublishedSuccess(receipt_ref, receipt)
            graph = closure.for_admission(receipt_ref)
            current = self.authored_ref(request_id)
            if promote and current not in (None, receipt_ref, receipt.supersedes):
                raise ResultChangedHere("Destination has a different authored success")
            added: dict[str, ContentObjectRef] = {}
            for ref, result in graph.receipts:
                held = self.attempt_ref(result.attempt) or added.setdefault(result.attempt, ref)
                if held != ref:
                    raise PublicationConflict("Destination attempt names a different success receipt")
            self._verify_collected_objects(graph.objects)
            if promote:
                self._check_run_predecessor(request_id, receipt_ref, receipt.supersedes)
            self._commit_attempts(added)
            if promote:
                self._publish_run_ref(request_id, StoreClosureRef(roots=(ReceiptRoot(receipt=receipt_ref),)),
                                      previous=receipt.supersedes)
        return PublishedSuccess(receipt_ref, receipt)

    def adopt_custody(self, custody: Mapping[str, tuple[ContentObjectRef, ...]]) -> None:
        """Commit, for each attempt a transfer carried, its newest custody receipt as the attempt's ref, accepted
        now. An attempt this Store already names keeps its ref: custody is a fact about one Store, and its bytes leave
        it only by a release run on it."""
        with self.store._exclusive_lock():
            self._committed.forget()
            self._commit_attempts(self._adopted(custody))

    def _adopted(self, custody: Mapping[str, tuple[ContentObjectRef, ...]]) -> dict[str, ContentObjectRef]:
        """The newest carried receipt of each attempt this Store does not name."""
        return {attempt: chain[0] for attempt, chain in custody.items() if self.attempt_ref(attempt) is None}

    def _commit_attempts(self, added: Mapping[str, ContentObjectRef]) -> None:
        """Write an attempt ref for each attempt in ``added``, accepted now; each is absent."""
        accepted = datetime.now(UTC)
        for attempt, ref in added.items():
            if not self.store.compare_and_swap_ref(
                attempt_ref_name(attempt), expected=None, replacement=attempt_value(ref, accepted),
            ):
                raise PublicationConflict(f"Attempt {attempt} was committed during admission")
        self._committed.forget()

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
            current = run_receipt(read_store_closure_ref(value)).receipt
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
        receipt = run_receipt(selection).receipt
        expected = self._check_run_predecessor(request_id, receipt, previous)
        if expected is not None and (
            importing or run_receipt(read_store_closure_ref(expected)).receipt == receipt
        ):
            return
        if not self.store.compare_and_swap_ref(
            run_ref_name(request_id), expected=expected, replacement=selection.model_dump(mode="json"),
        ):
            raise PublicationConflict(f"Run {request_id} moved during publication")
        self._committed.forget()

    def ensure_published_run_ref(self, ref: ContentObjectRef, receipt: Success) -> None:
        """Repair a publish that wrote the attempt ref of ``ref`` and stopped before moving the run ref: move it while
        it still holds what that publish read, the receipt ``ref`` supersedes or one in a format no receipt supersedes.
        Otherwise a newer publish has moved it, and nothing is repaired."""
        with self.store._exclusive_lock():
            self._committed.forget()
            try:
                self._publish_run_ref(
                    receipt.request.id, StoreClosureRef(roots=(ReceiptRoot(receipt=ref),)), previous=receipt.supersedes,
                )
            except PublicationConflict:
                pass  # A newer publish holds the run ref.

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
        adds: bool = False, predecessor: ContentObjectRef | None = None,
    ) -> PublishedSuccess:
        """Commit an accepted attempt using its pinned bindings, including on replay. An attempt that ``adds`` to its
        request's result restates each output of it that it did not make. ``predecessor`` is the receipt, in another
        Store, of the result the attempt supersedes when this Store has no result of its request."""
        return self._publish(
            request, attempt, products, bindings=bindings, continuation=continuation, recovery=recovery,
            evaluation_manifest=evaluation_manifest, provider=provider, target=target,
            execution_evidence=execution_evidence, excluded=excluded, adds=adds, predecessor=predecessor,
        )

    def keep(self, ref: ContentObjectRef, names: Container[str]) -> PublishedSuccess:
        """Supersede ``ref``, the newest receipt of its attempt, whose not-kept products ``names`` have their bytes in
        the Store now, with the same result keeping them: the same attempt, inputs and execution evidence. The
        products' objects are verified first. The run ref moves with it when ``ref`` is the authored result. Keeping
        products kept already returns ``ref``'s receipt."""
        with self.store._exclusive_lock():
            self._committed.forget()
            receipt = self.read_receipt(ref)
            if self.attempt_ref(receipt.attempt) != ref:
                raise PublicationConflict(f"Receipt {ref.sha256} is no longer the newest of attempt {receipt.attempt}")
            products = kept_form(receipt.products, names)
            if products == receipt.products:
                return PublishedSuccess(ref, receipt)
            kept = receipt.model_copy(update={"products": products, "supersedes": ref})
            for members in products.values():
                for product in members:
                    if product.name in names:
                        verify_success_content(self.store, product)
            authored = self.authored_ref(receipt.request.id) == ref
            kept_ref = self.store.store_object(canonical_json_v2_bytes(kept.model_dump(mode="json")))
            self._move_attempt(receipt.attempt, ref, kept_ref)
            if authored:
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
        adds: bool = False, predecessor: ContentObjectRef | None = None,
    ) -> PublishedSuccess:
        """Commit ``attempt``'s receipt, which states its whole result: what it made and, when it ``adds`` to the
        request's current result, each output of that result it did not make, restated as that receipt lists it."""
        from feedbax.persistence.evidence import require_attempt_evidence, verify_execution_replay

        exclusions = excluded or {}
        with self.store._exclusive_lock():
            self._committed.forget()
            if existing := self.attempt_ref(attempt):
                if bindings is None:
                    raise ValueError("This attempt already published a success")
                published = self.read_owned_success(existing)
                if (
                    published.receipt.request, published.receipt.inputs,
                    published.receipt.continuation, published.receipt.recovery, published.receipt.evaluation_manifest,
                    published.receipt.provider, published.receipt.target, published.receipt.excluded,
                ) != (request, bindings, continuation, recovery, evaluation_manifest, provider, target, exclusions) or not (
                    states_made(published.receipt, products, self.held_receipt)
                ):
                    raise ValueError("Published attempt has different request, bindings, or products")
                verify_execution_replay(published.receipt, execution_evidence)
                self.ensure_published_run_ref(existing, published.receipt)
                return published
            if execution_evidence is not None:
                require_attempt_evidence(self.store, attempt, execution_evidence)
            if bindings is None:
                effective, inputs = self.bind(request)
            else:
                effective = self.verify_bindings(request, bindings, excluded=exclusions)
                inputs = bindings
            previous = self.authored_ref(request.id)
            supersedes = previous if previous is not None else predecessor
            prior = None
            if previous is not None:
                try:
                    prior = self.read_current_format(previous)
                except ReceiptFormatError:
                    supersedes = None
                except KnownDamage as error:
                    if error.observation.expected != previous and error.observation.verifier != EVALUATION_DETAIL:
                        raise
                    # The run ref still pins the exact superseded receipt, whose damage or unreadable detail is why
                    # it is replaced.
                else:
                    if prior.request.id != request.id:
                        raise ValueError("Superseded receipt belongs to a different authored request")
                    if adds and prior.effective == effective:
                        products = _restated(products, prior.products)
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
            ref = self.store.store_object(raw)
            self._check_run_predecessor(request.id, ref, previous)
            published = self._remade(PublishedSuccess(ref, receipt), prior)
            self._commit_attempts({attempt: ref})
            self._publish_run_ref(request.id, StoreClosureRef(roots=(ReceiptRoot(receipt=ref),)), previous=previous)
        return published

    def _remade(self, published: PublishedSuccess, prior: Success | None) -> PublishedSuccess:
        """``published`` with the outputs it made again differently from ``prior``. Outputs are compared only between
        results of the same inputs on the same target at the same update, and code evidence is read only when an
        output's digest differs."""
        from feedbax.persistence.evidence import read_evidence_segment

        receipt = published.receipt
        if prior is None or (prior.effective, prior.target, _clock(prior)) != (
            receipt.effective, receipt.target, _clock(receipt),
        ):
            return published
        before = {(role, product.name): _compared(role, product) for role, members in prior.products.items() for product in members}
        differs = tuple(dict.fromkeys(
            product.name for role, members in receipt.products.items() for product in members
            if None not in (made := _compared(role, product), held := before.get((role, product.name), made))
            and made != held
        ))
        if not differs or receipt.evidence is None or prior.evidence is None or (
            read_evidence_segment(self.store, receipt.evidence).code != read_evidence_segment(self.store, prior.evidence).code
        ):
            return published
        return PublishedSuccess(published.ref, receipt, differs)

    def _move_attempt(self, attempt: str, before: ContentObjectRef, after: ContentObjectRef) -> None:
        """Make ``after`` the attempt's newest receipt in place of ``before``, keeping when it was accepted."""
        found = self._committed.attempt(attempt)
        if found is None or found.receipt != before:
            raise PublicationConflict(f"Receipt {before.sha256} is no longer the newest of attempt {attempt}")
        if not self.store.compare_and_swap_ref(
            attempt_ref_name(attempt), expected=found.model_dump(mode="json"),
            replacement=attempt_value(after, found.accepted),
        ):
            raise PublicationConflict(f"Attempt {attempt} moved during publication")
        self._committed.forget()


def _compared(role: str, product: ReceiptProduct) -> str | None:
    """The digest a remade output is compared by: for a Train's metrics, whose bytes follow where its checkpoints fell,
    the head of its values, and none when it states no head; for any other output, its bytes'."""
    if role == "metrics":
        return product.values_sha256 if isinstance(product, Product) else None
    return product.recorded.sha256


def _clock(receipt: Success) -> int | None:
    return last.update if (last := last_checkpoint(receipt)) is not None else None


def _restated(made: Products, result: Products) -> Products:
    """``made`` with each output of ``result`` it does not name, as ``result`` lists it, after its own of each role."""
    return {
        role: (*made.get(role, ()), *(
            product for product in result.get(role, ())
            if product.name not in {own.name for own in made.get(role, ())}
        ))
        for role in (*made, *(role for role in result if role not in made))
    }
