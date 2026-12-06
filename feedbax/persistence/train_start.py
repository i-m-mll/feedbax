"""Start a Train from a predecessor's committed receipt when no job on this Host produced it."""

from feedbax.contracts.effective_success import Success
from feedbax.contracts.request_refs import LastMember, ProductRef
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_train import StoreTrainStart
from feedbax.persistence.checkpoint_publication import model_product
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evaluation_subject import read_terminal_train_subject, terminal_train_subject_at
from feedbax.persistence.method_checkpoint import read_named_checkpoint_content, verify_method_checkpoint_content


def store_train_start(store: ImmutableArtifactBlobProvider, reference: ProductRef) -> StoreTrainStart | None:
    """The authored receipt of ``reference``'s producer and the checkpoint content the Store names for it."""
    if not isinstance(reference.select, LastMember):
        return None
    receipt = SuccessView(store).authored_ref(reference.request_id)
    if receipt is None:
        return None
    success, _ = read_terminal_train_subject(store, terminal_train_subject_at(store, receipt, reference.request_id))
    assert success.continuation is not None
    named = read_named_checkpoint_content(store, success.continuation.provenance.transaction_id)
    if named is None:
        return None
    pointer, content = named
    start = StoreTrainStart(receipt=receipt, pointer=pointer, content=content)
    verify_train_start(store, start, reference)
    return start


def verify_train_start(
    store: ImmutableArtifactBlobProvider, start: StoreTrainStart, reference: ProductRef,
) -> tuple[Success, DocumentTrainingRequestSpec]:
    """Authenticate that ``start``'s content is the terminal checkpoint its receipt certifies."""
    pin = terminal_train_subject_at(store, start.receipt, reference.request_id)
    success, spec = read_terminal_train_subject(store, pin, reference.request_id)
    manifest = verify_method_checkpoint_content(store, start.pointer, start.content)
    occurrence = success.continuation
    assert occurrence is not None
    provenance = occurrence.provenance
    if (
        (start.pointer.run_id, start.pointer.transaction_id, start.pointer.manifest_sha256)
        != (provenance.run_id, provenance.transaction_id, provenance.manifest_sha256)
        or start.pointer.completed_updates != occurrence.clock.completed_updates
        or model_product(manifest) != pin.model
    ):
        raise ValueError("/inputs/checkpoint: the stored checkpoint differs from its Train receipt.")
    return success, spec
