"""Resolve exact typed Store roots to the objects they require."""

from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import ValidationError

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.effective_success import (
    BoundMember,
    Product,
    Products,
    Committed,
    Success,
    releasable as is_releasable,
    custody_chain,
    custody_pair,
    newest_form,
    read_committed_success,
    read_effective_request,
    read_success_object,
    select_bound_products,
    select_success_products,
)
from feedbax.contracts.outputs import joins_items
from feedbax.contracts.request_identity import DecodedRequest, retained_request_inputs
from feedbax.contracts.request_refs import ConditionalProduct, ContentRef, ProductRef, by_member
from feedbax.contracts.store_closure import PublicationRoot, ReceiptRoot, StoreClosureRef
from feedbax.contracts.strict_json import StrictJsonError
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.evaluation_subject import evaluation_subject_objects, verify_evaluation_success_evidence
from feedbax.persistence.checkpoint_publication import checkpoint_model_objects, checkpoint_series_objects
from feedbax.persistence.metric_exclusion import exclusion_objects
from feedbax.persistence.receipt_content import ClosureVisitors, continuation_objects, success_content_objects, tree_objects
from feedbax.persistence.evidence import receipt_evidence_objects
from feedbax.persistence.train_job import attempt_parts, publication_parts, publications


@dataclass(frozen=True)
class SuccessClosure:
    receipts: tuple[tuple[ContentObjectRef, Success], ...]
    objects: tuple[ContentObjectRef, ...]


def result_objects(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, receipt: Success, products: Products,
    evidence: Iterable[ContentObjectRef],
) -> tuple[ContentObjectRef, ...]:
    """What the result at ``ref`` owns: the receipt, its request, documents, evidence and continuation, and
    ``products``, its products in their newest form."""
    objects = [ref, receipt.request.object, *receipt.request.documents, *evidence]
    if receipt.evaluation_manifest is not None:
        objects.append(receipt.evaluation_manifest)
    for group in products.values():
        for product in group:
            objects.extend(success_content_objects(store, product))
    if receipt.continuation is not None:
        objects.extend(continuation_objects(receipt.continuation))
    return tuple(objects)


@dataclass(frozen=True)
class SelectionRoots:
    """The roots of a Store closure selection by kind."""

    receipts: tuple[ReceiptRoot, ...]
    objects: tuple[ContentObjectRef, ...]
    trees: tuple[ContentTreeRef, ...]
    publications: tuple[ContentObjectRef, ...]
    """The newest publication of each Train chain the selection holds."""


def selection_roots(selection: StoreClosureRef) -> SelectionRoots:
    roots = selection.roots
    return SelectionRoots(
        tuple(root for root in roots if isinstance(root, ReceiptRoot)),
        tuple(root for root in roots if isinstance(root, ContentObjectRef)),
        tuple(root for root in roots if isinstance(root, ContentTreeRef)),
        tuple(root.publication for root in roots if isinstance(root, PublicationRoot)),
    )


@dataclass(frozen=True)
class Lineage:
    """What a Train publication chain holds: each publication and attempt header with the objects it names, each
    checkpoint's trees, and the producer receipts the attempts' inputs bound."""

    objects: tuple[ContentObjectRef, ...]
    trees: tuple[ContentTreeRef, ...]
    receipts: tuple[ContentObjectRef, ...]


type _Pending = tuple[ReceiptRoot, tuple[DecodedRequest, BoundMember] | None]
type _Ancestry = tuple[tuple[ContentObjectRef, ...], tuple[ContentObjectRef, ...], tuple[_Pending, ...]]
"""What a receipt's inputs need that the receipt owns (exclusion proofs, content inputs), what they need that a
producer holds (checkpoint and evaluation subjects), and the producer selections it reads."""


@dataclass(frozen=True)
class ReceiptParts:
    """What one receipt names, apart from what its producers' receipts name: a function of the receipt's bytes."""

    own: tuple[ContentObjectRef, ...]
    """The receipt, its request and documents, its evidence and continuation, and what its inputs need that only it
    holds."""
    products: tuple[tuple[str, ContentObjectRef], ...]
    """Its products' objects, in the receipt's own form, each with its product's name."""
    inputs: tuple[ContentObjectRef, ...]
    """What its inputs need that a producer's custody holds."""
    producers: tuple[ContentObjectRef, ...]
    """The producer receipts its inputs bound."""
    releasable: tuple[tuple[str, ContentObjectRef], ...]
    """The objects of its products that a release can drop, each with its product's name: kept datasets, in the
    receipt's own form."""


class ReceiptClosure:
    """Walk frozen receipt selections in one locked Store snapshot.

    What a receipt needs apart from its selected products is derived once, however many walks reach the receipt,
    so ``visitors`` see those objects and array anchors in the first walk that reaches it."""

    def __init__(
        self, store: ImmutableArtifactBlobProvider, index: Committed | None = None, *,
        visitors: ClosureVisitors | None = None, custody: Committed | None = None,
    ) -> None:
        self.store = store
        self.index = index
        """What a receipt must be committed by to be read; with none, any receipt is read."""
        self.custody = index if custody is None else custody
        """What states each attempt's newest receipt, which says where its output is; ``index`` when given."""
        self.visitors = visitors
        self._receipts: dict[str, tuple[ContentObjectRef, Success]] = {}
        self._requests: dict[str, DecodedRequest] = {}
        self._owned: dict[str, tuple[ContentObjectRef, ...]] = {}
        self._ancestries: dict[str, _Ancestry] = {}
        self._documents: dict[str, bytes] = {}
        self._chains: dict[str, tuple[ContentObjectRef, ...]] = {}
        self._lineages: dict[str, Lineage] = {}

    def read(self, ref: ContentObjectRef) -> bytes:
        """The bytes of a receipt, request or document, read once per closure."""
        raw = self._documents.get(ref.sha256)
        if raw is None:
            raw = self._documents[ref.sha256] = self.store.get_object(ref)
        return raw

    def stage(self, documents: dict[str, bytes]) -> None:
        """Read ``documents``, by digest, as Store objects: receipts of a generation planned and not yet written."""
        self._documents.update(documents)

    def committed(self, index: Committed) -> "ReceiptClosure":
        """A closure in the same snapshot that reads only receipts ``index`` commits, sharing what this one has
        derived from receipts."""
        closure = ReceiptClosure(self.store, index, visitors=self.visitors)
        closure._requests = self._requests
        closure._owned = self._owned
        closure._ancestries = self._ancestries
        closure._documents = self._documents
        return closure

    def receipt_at(self, ref: ContentObjectRef) -> Success:
        cached = self._receipts.get(ref.sha256)
        if cached is None:
            read = self.read
            receipt = (
                read_success_object(ref, read)
                if self.index is None
                else read_committed_success(self.index, ref, read)
            )
            self._receipts[ref.sha256] = ref, receipt
            return receipt
        if cached[0] != ref:
            raise ValueError(f"Conflicting receipt evidence: {ref.sha256}")
        return cached[1]

    def receipt_for_attempt(self, attempt: str) -> tuple[ContentObjectRef, Success]:
        if self.index is None or (ref := self.index.attempt_ref(attempt)) is None:
            raise ValueError(f"No committed receipt for attempt {attempt!r}")
        receipt = self.receipt_at(ref)
        if receipt.attempt != attempt:
            raise ValueError(f"Receipt differs from the committed attempt {attempt!r}")
        return ref, receipt

    def custody_receipts(self, ref: ContentObjectRef, receipt: Success) -> tuple[ContentObjectRef, ...]:
        """The custody receipts of the attempt of the receipt at ``ref``, newest first, when ``ref`` is one of them: its
        newest committed receipt and each it supersedes as the same result in another product form (`custody_pair`)."""
        custody = self.custody
        if custody is None or (newest := custody.attempt_ref(receipt.attempt)) is None:
            return ()
        chain = self._chains.get(newest.sha256)
        if chain is None:
            chain = self._chains[newest.sha256] = self._custody_chain(newest)
        return chain if ref in chain else ()

    def _custody_chain(self, newest: ContentObjectRef) -> tuple[ContentObjectRef, ...]:
        def read(older: ContentObjectRef) -> Success | None:
            if older.sha256 not in self._documents and not self.store.holds(older):
                return None
            try:
                return read_success_object(older, self.read)
            except (ValidationError, StrictJsonError, OSError):
                return None  # A receipt in a format no custody receipt supersedes.

        found = []
        newer: Success | None = None
        for ref, receipt in custody_chain(newest, self.receipt_at(newest), read):
            if newer is not None and not custody_pair(newer, ref, receipt):
                break
            self._receipts.setdefault(ref.sha256, (ref, receipt))
            found.append(ref)
            newer = receipt
        return tuple(found)

    def held_products(self, receipt: Success) -> Products:
        """``receipt``'s products in the form its attempt's newest receipt states: what the Store holds of them."""
        custody = self.custody
        if custody is None or (newest := custody.attempt_ref(receipt.attempt)) is None:
            return receipt.products
        return newest_form(self.receipt_at(newest), receipt)

    def _request_at(self, ref: ContentObjectRef, receipt: Success) -> DecodedRequest:
        if ref.sha256 not in self._requests:
            self._requests[ref.sha256] = read_effective_request(receipt, self.read)
        return self._requests[ref.sha256]

    def owned_objects(self, ref: ContentObjectRef) -> tuple[ContentObjectRef, ...]:
        """Resolve evidence owned by the result, independent of previously read inputs."""
        receipt = self.receipt_at(ref)
        return result_objects(
            self.store, ref, receipt, self.held_products(receipt), receipt_evidence_objects(self.store, receipt),
        )

    def walk(
        self, closure: StoreClosureRef, *, carried: dict[str, tuple[ContentObjectRef, ...]] | None = None,
    ) -> tuple[ContentObjectRef, ...]:
        """Return the closure, visiting exact objects and array anchors. ``carried`` receives, by attempt, the custody
        receipts of each attempt the walk reaches, newest first (the receipt reached alone when ``custody`` does not
        name its attempt)."""
        return self._walk(closure, carried=carried)

    def for_admission(self, ref: ContentObjectRef) -> SuccessClosure:
        """Resolve whole receipts for the exact attempt and its inputs, with each attempt's earlier custody receipts.
        The result of another attempt that a receipt supersedes is a past result: admission neither reads nor carries
        it."""
        receipts: dict[str, tuple[ContentObjectRef, Success]] = {}
        closure = StoreClosureRef(roots=(ReceiptRoot(receipt=ref),), include_ancestry=True)
        objects = self._walk(closure, admitted=receipts)
        return SuccessClosure(tuple(receipts.values()), objects)

    def _walk(
        self, closure: StoreClosureRef, *, admitted: dict[str, tuple[ContentObjectRef, Success]] | None = None,
        carried: dict[str, tuple[ContentObjectRef, ...]] | None = None,
    ) -> tuple[ContentObjectRef, ...]:
        visitors = self.visitors
        objects: dict[str, ContentObjectRef] = {}
        pending: list[_Pending] = []
        visited: set[tuple[str, str | None, str | None, bytes | None]] = set()

        def add(ref: ContentObjectRef) -> None:
            if ref.sha256 not in objects and visitors is not None:
                visitors.object(ref)
            if objects.setdefault(ref.sha256, ref) != ref:
                raise ValueError(f"Conflicting object evidence: {ref.sha256}")

        named = selection_roots(closure)
        lineages = [self.lineage(tip) for tip in named.publications]
        pending.extend((root, None) for root in named.receipts)
        pending.extend((ReceiptRoot(receipt=ref), None) for lineage in lineages for ref in lineage.receipts)
        for ref in (*named.objects, *(ref for lineage in lineages for ref in lineage.objects)):
            add(ref)
        for tree in (*named.trees, *(tree for lineage in lineages for tree in lineage.trees)):
            for ref in tree_objects(self.store, tree, visitors=visitors):
                add(ref)

        while pending:
            root, consumer = pending.pop()
            add(root.receipt)
            for ref in root.validity_records:
                add(ref)
            receipt = self.receipt_at(root.receipt)
            chain = self.custody_receipts(root.receipt, receipt)
            for ref in chain:
                add(ref)
            if carried is not None:
                carried.setdefault(receipt.attempt, chain or (root.receipt,))
            if admitted is not None and root.receipt.sha256 not in admitted:
                admitted[root.receipt.sha256] = root.receipt, receipt
                if root.product is not None:
                    pending.append((ReceiptRoot(receipt=root.receipt), None))
            if root.product is None:
                key = root.receipt.sha256, None, None, None
                products = tuple(
                    product for group in self.held_products(receipt).values() for product in group
                )
            else:
                if consumer is None:
                    held = receipt.model_copy(update={"products": self.held_products(receipt)})
                    products = select_success_products(root.product, held)
                    projection = None
                    product = products[0] if len(products) == 1 else None
                else:
                    request, binding = consumer
                    named = (
                        (binding.selection.member,) if binding.selection is not None
                        and joins_items(root.product.request_id, root.product.role) else None
                    )
                    (product, *_), occurrence = select_bound_products(request, root.product, receipt, named)
                    if isinstance(root.product, ConditionalProduct):
                        from feedbax.persistence.train_metrics import passes_final_metric_condition

                        if not passes_final_metric_condition(self.store, receipt, root.product):
                            raise ValueError("The retained producer's final metrics do not meet the rule")
                        for needed in success_content_objects(self.store, receipt.products["metrics"][0], visitors=visitors):
                            add(needed)
                    if (
                        binding.selection is None
                        or product.name != binding.selection.member
                        or occurrence != binding.selection.occurrence
                        or product.recorded != binding.content
                        or product.descriptor != binding.descriptor
                        or isinstance(product, Product) != binding.kept
                    ):
                        raise ValueError(f"Receipt input provenance differs for {binding.key!r}")
                    projection = product.model_dump_json().encode()
                    held = self.held_products(receipt)
                    if held != receipt.products:  # The output's form changed since it was bound.
                        product = next(item for item in held[root.product.role] if item.name == product.name)
                    products = (product,)
                key = root.receipt.sha256, root.product.role, product.name if product else None, projection
            if key in visited:
                continue
            visited.add(key)
            for ref in self._own(root.receipt, receipt):
                add(ref)
            if closure.include_ancestry:
                owned, held, inputs = self._ancestry(root.receipt, receipt)
                for ref in (*owned, *held):
                    add(ref)
                pending.extend(inputs)
            for product in products:
                for ref in success_content_objects(self.store, product, visitors=visitors):
                    add(ref)
            if root.product is None and receipt.continuation is not None:
                for ref in continuation_objects(receipt.continuation, visitors=visitors):
                    add(ref)

        return tuple(objects[digest] for digest in sorted(objects))

    def lineage(self, tip: ContentObjectRef) -> Lineage:
        """What the publication chain from ``tip`` holds, read once per closure."""
        if (found := self._lineages.get(tip.sha256)) is not None:
            return found
        jobs = list(publications(self.store, tip))
        objects: list[ContentObjectRef] = []
        trees: list[ContentTreeRef] = []
        receipts: dict[str, ContentObjectRef] = {}
        headers: set[str] = set()
        for job, before in zip(jobs, (*jobs[1:], None), strict=True):
            parts = publication_parts(
                self.store, job.ref, job.publication, before.recovery.metrics_prefix if before is not None else None,
            )
            objects.extend(parts.objects)
            trees.extend(parts.trees)
            if job.publication.attempt.sha256 not in headers:
                headers.add(job.publication.attempt.sha256)
                own, bound = attempt_parts(job.publication.attempt, job.header)
                objects.extend(own)
                receipts.update((ref.sha256, ref) for ref in bound)
        found = self._lineages[tip.sha256] = Lineage(tuple(objects), tuple(trees), tuple(receipts.values()))
        return found

    def _own(self, ref: ContentObjectRef, receipt: Success) -> tuple[ContentObjectRef, ...]:
        """The objects a receipt needs whichever of its products is selected, once its inputs' evidence is
        checked."""
        if (own := self._owned.get(ref.sha256)) is not None:
            return own
        visitors = self.visitors
        needed: list[ContentObjectRef] = [receipt.request.object, *receipt.request.documents]
        needed.extend(receipt_evidence_objects(self.store, receipt))
        decoded = self._request_at(ref, receipt)
        if receipt.evaluation_manifest is not None:
            needed.append(receipt.evaluation_manifest)
            needed.extend(verify_evaluation_success_evidence(self.store, receipt, visitors=visitors))
        for role, members in retained_request_inputs(decoded, receipt.excluded).items():
            for member, items in zip(members, by_member(receipt.inputs[role]).values(), strict=True):
                reference = member.reference
                bound = items[0]
                if bound.checkpoint_bound or bound.evaluation_subject is not None:
                    continue
                if isinstance(reference, ProductRef):
                    if any(item.selection is None for item in items):
                        raise ValueError(f"Missing producer selection for {role}.{bound.key}")
                elif (
                    not isinstance(reference, ContentRef) or len(items) != 1 or bound.content != reference
                    or bound.selection is not None or bound.descriptor is not None
                ):
                    raise ValueError(f"Unexpected producer evidence for {role}.{bound.key}")
        own = self._owned[ref.sha256] = tuple(needed)
        return own

    def _ancestry(self, ref: ContentObjectRef, receipt: Success) -> _Ancestry:
        """The objects a receipt's inputs need, and the producer selections it reads, once ``_own`` has checked
        its inputs' evidence."""
        if (ancestry := self._ancestries.get(ref.sha256)) is not None:
            return ancestry
        visitors = self.visitors
        decoded = self._request_at(ref, receipt)
        needed: list[ContentObjectRef] = []
        held: list[ContentObjectRef] = []
        inputs: list[_Pending] = []
        for role, members in decoded.inputs.items():
            for member in members:
                if (proof := receipt.excluded.get(role, {}).get(member.key)) is not None:
                    assert isinstance(member.reference, ProductRef)
                    needed.extend(exclusion_objects(self.store, proof, member.reference.request_id))
        for role, members in retained_request_inputs(decoded, receipt.excluded).items():
            for member, items in zip(members, by_member(receipt.inputs[role]).values(), strict=True):
                reference = member.reference
                bound = items[0]
                if bound.checkpoint_bound:
                    derive = checkpoint_model_objects if bound.checkpoint_model is not None else checkpoint_series_objects
                    held.extend(derive(self.store, member, bound, visitors=visitors))
                elif bound.evaluation_subject is not None:
                    held.extend(evaluation_subject_objects(self.store, decoded, member, bound, visitors=visitors, read=self.read))
                elif isinstance(reference, ProductRef):
                    for item in items:
                        assert item.selection is not None
                        inputs.append((ReceiptRoot(receipt=item.selection.receipt, product=reference), (decoded, item)))
                else:
                    needed.extend(success_content_objects(self.store, reference, visitors=visitors))
        ancestry = self._ancestries[ref.sha256] = tuple(needed), tuple(held), tuple(inputs)
        return ancestry

    def parts(self, ref: ContentObjectRef) -> ReceiptParts:
        """What the receipt at ``ref`` names, read whether or not it is committed: each part as `ReceiptParts` describes it."""
        receipt = read_success_object(ref, self.read)
        own = [ref, *self._own(ref, receipt)]
        owned, held, inputs = self._ancestry(ref, receipt)
        own.extend(owned)
        if receipt.continuation is not None:
            own.extend(continuation_objects(receipt.continuation))
        products, releasable = [], []
        for group in receipt.products.values():
            for product in group:
                named = [(product.name, item) for item in success_content_objects(self.store, product)]
                products.extend(named)
                if is_releasable(product):
                    releasable.extend(named)
        producers = {root.receipt.sha256: root.receipt for root, _ in inputs}
        return ReceiptParts(tuple(own), tuple(products), held, tuple(producers.values()), tuple(releasable))
