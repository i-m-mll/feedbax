"""Start a Train from its predecessor's last checkpoint, as the predecessor's receipt names it in the Store."""

from feedbax.contracts.effective_success import Success, TerminalTrainSubject
from feedbax.contracts.request_refs import ProductRef, RequestId
from feedbax.contracts.artifact_custody import ContentBinding
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.contracts.job_inputs import StoreTrainStart
from feedbax.persistence.checkpoint_publication import model_product
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evaluation_subject import read_terminal_train_subject, terminal_train_subject_at
from feedbax.persistence.method_checkpoint import read_named_checkpoint_content, verify_method_checkpoint_content


def store_train_start(view: SuccessView, pin: TerminalTrainSubject, reference: ProductRef) -> StoreTrainStart:
    """The start of a Train that continues from ``pin``, the resolved last checkpoint of ``reference``'s producer:
    the receipt, and the checkpoint's content as the Store names it for its transaction or as the entry of the
    attempt that published it holds it."""
    pointer, content = last_checkpoint_content(view, view.read_receipt(pin.receipt), reference.request_id)
    start = StoreTrainStart(receipt=pin.receipt, pointer=pointer, content=content)
    verify_train_start(view.store, start, reference.request_id)
    return start


def last_checkpoint_content(
    view: SuccessView, success: Success, request: RequestId,
) -> tuple[CheckpointLatestPointer, ContentBinding]:
    """The content of the last checkpoint of Train ``request``'s receipt ``success``: as the Store names it for its
    transaction, or as the entry of the attempt that published it holds it."""
    from feedbax.persistence.outputs import train_publications

    occurrence = success.continuation
    if occurrence is None:
        raise ValueError("/inputs/checkpoint: the predecessor's receipt names no last checkpoint.")
    transaction = occurrence.provenance.transaction_id
    named = read_named_checkpoint_content(view.store, transaction)
    if named is not None:
        return named
    published = train_publications(view, request, None, receipt=success).updates.get(occurrence.clock.completed_updates)
    if published is None or published.recovery.pointer.transaction_id != transaction:
        raise ValueError("/inputs/checkpoint: the Store holds no content for the predecessor's last checkpoint.")
    return published.recovery.pointer, published.recovery.content


def verify_train_start(
    store: ImmutableArtifactBlobProvider, start: StoreTrainStart, producer: RequestId,
) -> tuple[Success, DocumentTrainingRequestSpec]:
    """Authenticate that ``start``'s content is the terminal checkpoint its receipt, of ``producer``, certifies."""
    pin = terminal_train_subject_at(store, start.receipt, producer)
    success, spec = read_terminal_train_subject(store, pin, producer)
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
