"""Typed records for the bounded effective-binding Store publication."""

from __future__ import annotations

from collections.abc import Callable, Collection, Container, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal, Protocol, TypeGuard, assert_never

from pydantic import AwareDatetime, ConfigDict, Field, JsonValue, model_validator

from feedbax.contracts.artifact_custody import (
    ContentObjectRef,
    ContentTreeRef,
)
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.checkpoint_projection import CheckpointOccurrenceRef, ContinuationOccurrence
from feedbax.contracts.execution_target import AttemptTarget
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE, SemanticModelEncoding
from feedbax.contracts.model_input import INITIAL_MODEL_MEDIA_TYPE, OBJECTIVE_INPUT_MEDIA_TYPE, TASK_INPUT_MEDIA_TYPE
from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE
from feedbax.contracts.outputs import OUTPUTS, declared_output, joins_items, kind_of
from feedbax.contracts.rollout import ResolvedRolloutBinding, ResolvedRolloutMember
from feedbax.contracts.request_identity import DecodedRequest, decode_request, effective_binding_id
from feedbax.contracts.request_refs import (
    BatchMember,
    ContentRef,
    EffectiveBindingId,
    EffectiveInputMember,
    InputMember,
    LastMember,
    Name,
    NamedMember,
    ProductRef,
    ReferenceValue,
    RequestId,
    Sha256,
    UpdateSeriesMember,
)
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.plugins.declarations import DistributionSource


class RequestObject(ReferenceValue):
    id: RequestId
    object: ContentObjectRef
    documents: tuple[ContentObjectRef, ...]


class Product(ReferenceValue):
    """A kept product: its content is in the Store."""

    name: Name
    content: ContentRef
    descriptor: JsonValue = None
    values_sha256: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    """A digest of the output's values that does not depend on how its bytes were cut: a Train's metrics history's
    head. A remade output is compared by it where its bytes follow where checkpoints fell."""

    @property
    def recorded(self) -> ContentRef:
        """The content the receipt records, for comparison; the same as ``content``."""
        return self.content


class NotKeptProduct(ReferenceValue):
    """A product whose bytes the Store does not hold.

    The receipt records the content under ``content``; in Python it is ``recorded``, so that no caller reading
    ``product.content`` looks in the Store for bytes that were never written there. The dataset's array descriptor
    (fields, dimensions, dtypes) is the Store object ``descriptor_object``, so its shape stays readable."""

    model_config = ConfigDict(extra="forbid", frozen=True, serialize_by_alias=True)

    name: Name
    recorded: ContentRef = Field(alias="content")
    descriptor: JsonValue
    descriptor_object: ContentObjectRef
    kept: Literal[False]

    @model_validator(mode="after")
    def _dataset(self) -> NotKeptProduct:
        if (
            self.recorded.media_type != DATASET_MEDIA_TYPE or self.recorded.tree
            or self.descriptor != {"descriptor_sha256": self.descriptor_object.sha256}
        ):
            raise ValueError("A product not kept must be a dataset that names its descriptor object")
        return self


type ReceiptProduct = Product | NotKeptProduct


class TerminalTrainSubject(ReferenceValue):
    """A Train receipt and its selected terminal model on an Evaluate edge."""

    receipt: ContentObjectRef
    model: Product


type Products = dict[Name, Annotated[tuple[ReceiptProduct, ...], Field(min_length=1)]]


class Selection(ReferenceValue):
    receipt: ContentObjectRef
    member: Name
    occurrence: CheckpointOccurrenceRef | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


EVALUATION_SUBJECT_MEDIA_TYPE = "application/vnd.feedbax.evaluate-subject.v1+tree"


class EvaluationGap(ReferenceValue):
    update: int = Field(ge=0)
    reason: Literal["checkpoint_unavailable"]


class EvaluationSubjectValue(ReferenceValue):
    axis: Literal["checkpoint", "update"]
    requested: Annotated[tuple[int, ...], Field(min_length=1)]
    gaps: tuple[EvaluationGap, ...]
    resolved: ResolvedRolloutBinding | None

    def matches_terminal_model(self, content: ContentRef) -> bool:
        members = self.resolved.members if self.resolved is not None else ()
        return (
            len(members) == 1
            and isinstance(members[0], ResolvedRolloutMember)
            and members[0].model_tree == content.sha256
        )

    @model_validator(mode="after")
    def _ordered_coverage(self) -> EvaluationSubjectValue:
        missing = tuple(gap.update for gap in self.gaps)
        absent = set(missing)
        observed = tuple(member.coordinate for member in self.resolved.members) if self.resolved else ()
        if (
            len(set(self.requested)) != len(self.requested) or any(update < 0 for update in self.requested)
            or missing != tuple(update for update in self.requested if update in absent)
            or observed != tuple(update for update in self.requested if update not in absent)
            or (self.gaps and self.axis != "update")
        ):
            raise ValueError("Evaluate subject does not account for its exact ordered coverage")
        return self


class CheckpointPublicationSource(ReferenceValue):
    pointer: CheckpointLatestPointer
    transaction: ContentObjectRef
    train_binding: ContentObjectRef

    @property
    def occurrence(self) -> CheckpointOccurrenceRef:
        return CheckpointOccurrenceRef(
            run_id=self.pointer.run_id, transaction_id=self.pointer.transaction_id,
            manifest_sha256=self.pointer.manifest_sha256,
        )

    @model_validator(mode="after")
    def _exact_transaction(self) -> CheckpointPublicationSource:
        if self.transaction.sha256 != self.pointer.manifest_sha256:
            raise ValueError("Checkpoint publication differs from its retained transaction")
        return self



class EvaluationClosure(ReferenceValue):
    kind: Literal["completion", "recovery"]
    checkpoint: CheckpointPublicationSource
    receipt: ContentObjectRef | None = None

    @model_validator(mode="after")
    def _completion_receipt(self) -> EvaluationClosure:
        if (self.kind == "completion") != (self.receipt is not None):
            raise ValueError("Evaluate coverage must distinguish completion and recovery evidence")
        return self


class BestCandidateEvidence(ReferenceValue):
    """A ranked candidate's Train receipt, from which its score is read again."""

    receipt: ContentObjectRef


class EvaluationSubjectSource(ReferenceValue):
    producer: RequestObject
    checkpoints: tuple[CheckpointPublicationSource, ...]
    closure: EvaluationClosure | None = None
    terminal_receipt: ContentObjectRef | None = None
    terminal_checkpoint: CheckpointOccurrenceRef | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    ranked_candidates: tuple[BestCandidateEvidence, ...] = Field(default=(), exclude_if=lambda items: not items)


class CheckpointModelSourceEvidence(ReferenceValue):
    producer: RequestObject
    publication: CheckpointPublicationSource


CHECKPOINT_SERIES_MEDIA_TYPE = "application/vnd.feedbax.checkpoint-series.v1+json"


class CheckpointSeriesValue(ReferenceValue):
    """The updates a model input requested, those its Train did not save, and the model of each saved one."""

    requested: Annotated[tuple[int, ...], Field(min_length=1)]
    gaps: tuple[EvaluationGap, ...]
    models: tuple[Product, ...]

    @property
    def updates(self) -> tuple[int, ...]:
        absent = {gap.update for gap in self.gaps}
        return tuple(update for update in self.requested if update not in absent)

    @model_validator(mode="after")
    def _ordered_coverage(self) -> CheckpointSeriesValue:
        absent = {gap.update for gap in self.gaps}
        if (
            len(set(self.requested)) != len(self.requested)
            or tuple(gap.update for gap in self.gaps) != tuple(update for update in self.requested if update in absent)
            or len(self.models) != len(self.requested) - len(absent)
        ):
            raise ValueError("A checkpoint series does not account for its exact ordered coverage")
        return self


class HeldTrainSubject(ReferenceValue):
    """Checkpoints of a Train lineage held in the Store, in requested order, that an Evaluate or a series reads, with
    the closure that shows the lineage will not publish the requested updates missing from them. It holds no
    checkpoint only with a closure: every requested update is then a gap."""

    producer: RequestObject
    checkpoints: tuple[CheckpointPublicationSource, ...]
    closure: EvaluationClosure | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _closed_when_empty(self) -> HeldTrainSubject:
        if not self.checkpoints and self.closure is None:
            raise ValueError("Held Train checkpoints without a closure hold at least one checkpoint")
        return self


class BoundMember(EffectiveInputMember):
    selection: Selection | None = None
    evaluation_subject: EvaluationSubjectSource | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    checkpoint_model: CheckpointModelSourceEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    checkpoint_series: HeldTrainSubject | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    kept: bool = Field(default=True, exclude_if=lambda kept: kept)
    """False when the selected product is not kept: the Store holds no bytes for this content."""

    @property
    def checkpoint_bound(self) -> bool:
        """Whether the Host bound this member to exact checkpoint publications."""
        return self.checkpoint_model is not None or self.checkpoint_series is not None

    @model_validator(mode="after")
    def _one_source(self) -> BoundMember:
        if sum(value is not None for value in (
            self.selection, self.evaluation_subject, self.checkpoint_model, self.checkpoint_series,
        )) > 1:
            raise ValueError("Input has conflicting source evidence")
        if not self.kept and self.selection is None:
            raise ValueError("Only a selected product can be bound not kept")
        return self


type Bindings = dict[Name, tuple[BoundMember, ...]]


class MetricExclusion(ReferenceValue):
    kind: Literal["metric"] = "metric"
    train: ContentObjectRef


class EmptyInputExclusion(ReferenceValue):
    kind: Literal["empty_input"] = "empty_input"
    role: Name
    members: dict[Name, ExcludedProduct] = Field(min_length=1)


class ExcludedProduct(ReferenceValue):
    """Why an exact producer could not supply a product for a gather."""

    request: RequestObject
    cause: Annotated[MetricExclusion | EmptyInputExclusion, Field(discriminator="kind")]


type ExcludedInputs = dict[Name, dict[Name, ExcludedProduct]]
type LightOrigins = dict[RequestId, ContentObjectRef | ExcludedProduct]


def excluded_inputs(request: DecodedRequest, origins: Mapping[RequestId, ContentObjectRef | ExcludedProduct]) -> ExcludedInputs:
    return {
        role: excluded
        for role, members in request.inputs.items()
        if (excluded := {
            member.key: absence for member in members
            if isinstance(member.reference, ProductRef)
            and isinstance(absence := origins.get(member.reference.request_id), ExcludedProduct)
        })
    }


def exact_model_checkpoint_input(
    request: DecodedRequest,
) -> tuple[str, InputMember, ProductRef] | None:
    if request.kind != "analyze":
        return None
    matches = [
        (role, member, reference)
        for role, members in request.inputs.items()
        for member in members
        if isinstance(reference := member.reference, ProductRef)
        and reference.role == "checkpoint" and isinstance(reference.select, (BatchMember, UpdateSeriesMember))
    ]
    if len(matches) > 1:
        raise ValueError("Analyze requires at most one exact model checkpoint input")
    return matches[0] if matches else None


class Success(ReferenceValue):
    schema_version: Literal["feedbax.proof.effective-success.v2"] = (
        "feedbax.proof.effective-success.v2"
    )
    request: RequestObject
    attempt: Name
    target: AttemptTarget
    effective: EffectiveBindingId
    inputs: Bindings
    excluded: ExcludedInputs = Field(default_factory=dict, exclude_if=lambda value: not value)
    products: Products = Field(min_length=1)
    supersedes: ContentObjectRef | None
    evidence: ContentObjectRef | None = Field(default=None, exclude_if=lambda value: value is None)
    provider: DistributionSource | None = Field(default=None, exclude_if=lambda value: value is None)
    evaluation_manifest: ContentObjectRef | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    continuation: ContinuationOccurrence | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    recovery: CheckpointOccurrenceRef | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def validate_products(self) -> Success:
        projected = [
            role for role, members in self.inputs.items() for member in members
            if member.evaluation_subject is not None
        ]
        if projected or self.evaluation_manifest is not None:
            inputs = self.inputs
            subject = inputs.get("subject", ())
            initial = len(subject) == 1 and subject[0].content.media_type in {INITIAL_MODEL_MEDIA_TYPE, IMPORTED_MODEL_MEDIA_TYPE}
            synthesized = (
                len(subject) == 1 and subject[0].content.media_type == MODEL_TREE_MEDIA_TYPE and subject[0].content.tree
            )
            roles = {"subject": subject[0].content.media_type, "task": TASK_INPUT_MEDIA_TYPE} if initial else {}
            if "objective" in inputs:
                roles["objective"] = OBJECTIVE_INPUT_MEDIA_TYPE
            valid_documents = inputs.keys() == {"subject", *roles} and all(
                len(inputs[role]) == 1 and inputs[role][0].content.media_type == media_type
                and not inputs[role][0].content.tree and inputs[role][0].selection is None
                for role, media_type in roles.items()
            )
            if initial:
                valid = not projected
            elif synthesized:
                valid = (
                    not projected
                    and subject[0].selection is not None and subject[0].selection.member == "model"
                )
            else:
                valid = projected == ["subject"] and len(subject) == 1
            if (
                self.evaluation_manifest is None or not valid or not valid_documents
                or not self.request.id.startswith("evaluate:")
            ):
                raise ValueError("Evaluate success requires its accepted manifest and one subject")
        kind = OUTPUTS[kind_of(self.request.id)]
        for role, members in self.products.items():
            if declared_output(self.request.id, role) is None:
                raise ValueError(f"A {kind_of(self.request.id)} run makes no output {role!r}")
            if len({member.name for member in members}) != len(members):
                raise ValueError(f"Repeated product member in {role!r}")
            if (output := kind.output(role)) is not None and (any(
                member.recorded.media_type != output.media_type or output.item not in (None, member.name)
                for member in members
            ) or len(members) != 1 and output.items == "one"):
                raise ValueError(f"Output {role!r} differs from its declaration")
        if self.continuation is not None and (
            not self.request.id.startswith("train:")
            or len(self.products.get("checkpoint", ())) != 1
            or not isinstance(checkpoint := self.products["checkpoint"][0], Product)
            or not checkpoint.content.tree
        ):
            raise ValueError("Continuation evidence requires one Train checkpoint occurrence")
        if self.recovery is not None and not self.request.id.startswith("train:"):
            raise ValueError("Only Train successes can record checkpoint recovery")
        return self


ATTEMPT_REF_SCHEMA = "feedbax.attempt_ref.v1"


class AttemptRef(ReferenceValue):
    """The value of ``refs/attempts/<attempt>``: the attempt's newest receipt, committed to this Store, and when the
    attempt's result was first accepted here. A later receipt of the same attempt (a keep or a release) replaces
    ``receipt`` and leaves ``accepted``."""

    schema_version: Literal["feedbax.attempt_ref.v1"] = ATTEMPT_REF_SCHEMA
    receipt: ContentObjectRef
    accepted: AwareDatetime


def read_attempt_ref(value: dict[str, JsonValue]) -> AttemptRef:
    attempt = AttemptRef.model_validate(value)
    if attempt.model_dump(mode="json") != value:
        raise ValueError("Attempt ref is incomplete or noncanonical")
    return attempt


class Committed(Protocol):
    """Which receipt is each attempt's newest, as a Store or a transfer states it."""

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None: ...


def success_content_ref(content: ContentRef) -> ContentObjectRef | ContentTreeRef:
    """Project content the Store holds to its exact canonical Store reference.

    A product not kept has no ``content`` to pass here: its bytes are not in the Store."""
    object_ref = ContentObjectRef((content.sha256, content.size))
    if content.tree:
        return ContentTreeRef(descriptor=object_ref)
    return object_ref


class UncommittedReceipt(ValueError):
    """The Store commits no attempt to this receipt."""


def kept_form(products: Products, names: Container[str] | None = None) -> Products:
    """``products`` with each not-kept product in its kept form, its bytes then in the Store; with ``names``, only the
    products so named."""
    return {
        role: tuple(_kept(product) if names is None or product.name in names else product for product in members)
        for role, members in products.items()
    }


def _kept(product: ReceiptProduct) -> Product:
    """``product`` in its kept form."""
    if isinstance(product, Product):
        return product
    return Product(name=product.name, content=product.recorded, descriptor=product.descriptor)


def not_kept_form(products: Products, descriptors: Mapping[Sha256, ContentObjectRef]) -> Products:
    """``products`` with each kept dataset whose descriptor digest ``descriptors`` names in its not-kept form, naming
    that descriptor object. Other products stay as they are."""
    return {
        name: tuple(
            NotKeptProduct(
                name=product.name, content=product.content, descriptor=product.descriptor,
                descriptor_object=descriptors[product.descriptor["descriptor_sha256"]],  # type: ignore[index]
                kept=False,
            )
            if releasable(product) and product.descriptor["descriptor_sha256"] in descriptors else product  # type: ignore[index]
            for product in members
        )
        for name, members in products.items()
    }


def releasable(product: ReceiptProduct) -> TypeGuard[Product]:
    """Whether ``product`` is a kept dataset, whose bytes the Store can release keeping only its descriptor."""
    return (
        isinstance(product, Product) and product.content.media_type == DATASET_MEDIA_TYPE and not product.content.tree
        and isinstance(product.descriptor, dict) and product.descriptor.keys() == {"descriptor_sha256"}
    )


class AttemptLink(Protocol):
    """What a receipt, or its summary, says of where it stands among its request's receipts."""

    @property
    def attempt(self) -> str | None: ...

    @property
    def effective(self) -> str | None: ...

    @property
    def supersedes(self) -> ContentObjectRef | None: ...


class Succession(Enum):
    """What a receipt is to the receipt it supersedes (`successor`)."""

    CUSTODY = "custody"
    """The same attempt: only the form of its outputs differs, kept or not kept (a release or Keep Result)."""
    PAST = "past"
    """Another attempt: the earlier is a past result of the request. A later attempt that added outputs to it restates
    the ones it did not make, so the earlier supplies nothing."""


def predecessor_data(ref: ContentObjectRef | None) -> dict[str, JsonValue]:
    """The job data that names ``ref`` as the result its attempt was admitted over: its request's result then, in its
    own Store, or for a delegated row the receipt of its current result in the delegating Store
    (`Delegation.predecessors`). The attempt's success supersedes ``ref`` when its Store has none of its request, and
    a Resume of it is refused once another result stands (`JobService.continuable`)."""
    return {} if ref is None else {"predecessor": ref.model_dump(mode="json")}


def attempt_predecessor(data: Mapping[str, object]) -> ContentObjectRef | None:
    """The receipt a job's ``data`` names with `predecessor_data`, or None."""
    value = data.get("predecessor")
    return None if value is None else ContentObjectRef.model_validate(value)


def successor(newer: AttemptLink, older: AttemptLink) -> Succession:
    """What ``newer`` is to ``older``, the receipt it supersedes. The only reader of what ``supersedes`` means."""
    if newer.attempt is not None and newer.attempt == older.attempt:
        return Succession.CUSTODY
    return Succession.PAST


def custody_chain[L: AttemptLink](
    ref: ContentObjectRef, link: L, read: Callable[[ContentObjectRef], L | None],
) -> Iterator[tuple[ContentObjectRef, L]]:
    """``link``, the receipt at ``ref``, then each receipt it supersedes in turn while `successor` says custody: its
    attempt's receipts from ``ref`` down, newest first. ``read`` gives a receipt's link, None when it cannot be read."""
    yield ref, link
    while (older := link.supersedes) is not None and (found := read(older)) is not None:
        match successor(link, found):
            case Succession.CUSTODY:
                ref, link = older, found
                yield ref, link
            case Succession.PAST:
                return
            case unreachable:
                assert_never(unreachable)


def custody_pair(newer: Success, ref: ContentObjectRef, older: Success) -> bool:
    """Whether ``newer`` supersedes ``older`` (at ``ref``) as the same result with its products in another form, kept
    or not kept: the same attempt, request, inputs and evidence. An attempt's custody receipts form a chain of such
    pairs, and the newest states where its output is."""
    return (
        newer.supersedes == ref
        and successor(newer, older) is Succession.CUSTODY
        and newer.products != older.products
        and kept_form(newer.products) == kept_form(older.products)
        and newer.model_copy(update={"products": older.products, "supersedes": older.supersedes}) == older
    )


def newest_form(newest: Success, receipt: Success) -> Products:
    """``receipt``'s products in the form its attempt's newest receipt, ``newest``, states them: where they are now."""
    if newest is not receipt and (
        successor(newest, receipt) is not Succession.CUSTODY or kept_form(newest.products) != kept_form(receipt.products)
    ):
        raise ValueError(f"The newest receipt of attempt {receipt.attempt!r} states another result")
    return newest.products


def states_made(receipt: Success, made: Products, read: Callable[[ContentObjectRef], Success | None]) -> bool:
    """Whether ``receipt`` states ``made``, what its attempt made as its run recorded it: as made, or, when it is a
    custody successor (a release or Keep Result), in the other form. Any other output it states is restated from the
    result its attempt added to: the receipt its attempt's first receipt supersedes states it, in its kept form, with
    the same effective id, which is checked where the Store holds that receipt. ``read`` gives a receipt, None when
    the Store does not hold it."""
    if receipt.products == made:
        return True
    stated = {(role, product.name): product for role, members in receipt.products.items() for product in members}
    own = {(role, product.name): product for role, members in made.items() for product in members}
    if any(key not in stated or _kept(stated[key]) != _kept(product) for key, product in own.items()):
        return False
    first, older = receipt, None
    while first.supersedes is not None and (older := read(first.supersedes)) is not None:
        if successor(first, older) is not Succession.CUSTODY:
            break
        first, older = older, None
    if first is receipt and any(stated[key] != product for key, product in own.items()):
        return False
    restated = {key: product for key, product in stated.items() if key not in own}
    if not restated:
        return True
    if first.supersedes is None:
        return False
    if older is None:
        return True
    earlier = {(role, product.name): product for role, members in older.products.items() for product in members}
    return older.effective == receipt.effective and all(
        key in earlier and _kept(earlier[key]) == _kept(product) for key, product in restated.items()
    )


def read_committed_success(
    committed: Committed,
    ref: ContentObjectRef,
    read_object: Callable[[ContentObjectRef], bytes],
) -> Success:
    """The receipt at ``ref`` when ``committed`` commits it: its attempt's newest receipt, or one of that attempt's
    earlier custody receipts."""
    receipt = read_success_object(ref, read_object)
    if (at := committed.attempt_ref(receipt.attempt)) == ref:
        return receipt
    if at is not None:
        chain = custody_chain(
            at, read_success_object(at, read_object),
            lambda older: receipt if older == ref else read_success_object(older, read_object),
        )
        newer = next(chain)[1]
        for older_ref, older in chain:
            if not custody_pair(newer, older_ref, older):
                break
            if older_ref == ref:
                return receipt
            newer = older
    raise UncommittedReceipt("Receipt has no committed attempt in this Store")


def read_success_object(
    ref: ContentObjectRef,
    read_object: Callable[[ContentObjectRef], bytes],
) -> Success:
    """Read the immutable receipt bytes at an already authorized exact ref."""
    raw = read_object(ref)
    receipt = strict_model_validate_json(Success, raw)
    if raw != canonical_json_v2_bytes(receipt.model_dump(mode="json")):
        raise ValueError("Successful receipt bytes are not canonical")
    return receipt


def read_success_request(
    request: RequestObject,
    read_object: Callable[[ContentObjectRef], bytes],
) -> DecodedRequest:
    documents = {ref.sha256: ref for ref in request.documents}
    used = set()

    def read_document(digest: str) -> bytes:
        if digest not in documents:
            raise ValueError(f"Request document is unavailable: {digest}")
        used.add(digest)
        return read_object(documents[digest])

    decoded = decode_request(read_object(request.object), read_document)
    if decoded.id != request.id or used != documents.keys() or len(used) != len(request.documents):
        raise ValueError("Stored request differs from its authored ID or document closure")
    return decoded


def read_effective_request(
    receipt: Success, read_object: Callable[[ContentObjectRef], bytes]
) -> DecodedRequest:
    decoded = read_success_request(receipt.request, read_object)
    if effective_binding_id(decoded, receipt.inputs, excluded=receipt.excluded) != receipt.effective:
        raise ValueError("Receipt effective identity differs from its recorded bindings")
    return decoded


def select_success_product(reference: ProductRef, receipt: Success) -> ReceiptProduct:
    """Resolve exactly one authored role member from this immutable producer."""
    members = receipt.products.get(reference.role)
    if receipt.request.id != reference.request_id or members is None:
        raise ValueError(f"Receipt does not supply {reference.request_id}/{reference.role}")
    match reference.select:
        case None:
            if len(members) == 1:
                return members[0]
            raise ValueError(f"Product role {reference.role!r} requires a member selector")
        case LastMember():
            return members[-1]
        case NamedMember(member=name):
            for product in members:
                if product.name == name:
                    return product
            raise ValueError(f"Product role {reference.role!r} has no member {name!r}")
        case selector:
            raise ValueError(
                f"Unsupported product selector {selector.kind!r} for {reference.role!r}"
            )


@dataclass(frozen=True)
class LastCheckpoint:
    """A Train result's last checkpoint, as its receipt states it: the occurrence a continuation resumes from, and its
    Model."""

    occurrence: ContinuationOccurrence
    model: ReceiptProduct

    @property
    def update(self) -> int:
        return self.occurrence.clock.completed_updates


def last_checkpoint(receipt: Success) -> LastCheckpoint | None:
    """The last checkpoint ``receipt`` states; None when it states none."""
    if receipt.continuation is None:
        return None
    return LastCheckpoint(receipt.continuation, select_success_product(
        ProductRef(request_id=receipt.request.id, role="checkpoint", select=LastMember()), receipt,
    ))


def select_success_products(
    reference: ProductRef, receipt: Success, items: Collection[str] | None = None,
) -> tuple[ReceiptProduct, ...]:
    """The items a reference reads: of an output whose items its reader names, those of ``items`` in the receipt's
    order (every item when None, for the output's own closure); otherwise its one member."""
    if reference.select is None and joins_items(reference.request_id, reference.role):
        members = receipt.products.get(reference.role)
        if receipt.request.id != reference.request_id or not members:
            raise ValueError(f"Receipt does not supply {reference.request_id}/{reference.role}")
        if items is None:
            return members
        chosen = tuple(member for member in members if member.name in items)
        if missing := set(items) - {member.name for member in chosen}:
            raise ValueError(f"Product role {reference.role!r} has no member {min(missing)!r}")
        return chosen
    if items is not None:
        raise ValueError(f"Product role {reference.role!r} has no items a reader names")
    return (select_success_product(reference, receipt),)


def select_bound_products(
    request: DecodedRequest,
    reference: ProductRef,
    receipt: Success,
    items: Collection[str] | None = None,
) -> tuple[tuple[ReceiptProduct, ...], CheckpointOccurrenceRef | None]:
    """The items a consuming request reads (``items`` of an output whose items its reader names), with the selected
    occurrence projected according to it."""
    products = select_success_products(reference, receipt, items)
    spec = request.spec
    if reference.role != "checkpoint" or not isinstance(spec, DocumentTrainingRequestSpec):
        return products, None
    (product,) = products
    occurrence = receipt.continuation
    if occurrence is None or not isinstance(product, Product) or product.name != "model":
        raise ValueError("Selected Train checkpoint has no authenticated model occurrence")
    if (policy := spec.continuation) is None:
        return products, occurrence.provenance
    if occurrence.clock.completed_updates != policy.source_completed_updates:
        raise ValueError("Selected checkpoint differs from the authored continuation boundary")
    if policy.state == "preserve" and occurrence.state.method_key != spec.method:
        raise ValueError("Carrying training state requires the same method")
    encoding = occurrence.project(SemanticModelEncoding.model_validate(product.descriptor), policy)
    return (product.model_copy(update={"descriptor": encoding.model_dump(mode="json")}),), occurrence.provenance
