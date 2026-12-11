"""Validate portable checkpoint inputs for accepted Evaluate successes."""

from collections.abc import Callable

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTree, ContentTreeFile, ContentTreeRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import DatasetDescriptor
from feedbax.contracts.effective_success import (
    EVALUATION_SUBJECT_MEDIA_TYPE, BoundMember, CheckpointPublicationSource,
    EvaluationSubjectValue, Success, TerminalTrainSubject,
    read_effective_request, read_success_object, read_success_request, select_success_product, success_content_ref,
)
from feedbax.contracts.base import ParentRef, Provenance
from feedbax.contracts.manifest import EvaluationRunManifest, TrainingRunManifest, load_manifest_bytes, training_run_manifest_id
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.model_origin import SynthesizedModelOrigin
from feedbax.contracts.request_identity import DecodedRequest, effective_binding_id
from feedbax.contracts.request_refs import (
    BatchMember, BatchSetMember, BestRank, ConditionalProduct, ContentRef, InputMember, LastMember, ProductRef, RequestId, UpdateSeriesMember,
    is_synthesized_model_product,
)
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec, EvaluationRequestSpec
from feedbax.persistence.canonical_train import StoredTrainBinding
from feedbax.contracts.rollout import ROLLOUT_TYPE, ResolvedRolloutMember, RolloutParameters
from feedbax.contracts.jobs import JobReceipt
from feedbax.persistence.canonical_evaluate import (
    EvaluationManifestRead, SynthesizedSubjectBinding, evaluation_manifest_id, read_evaluation_manifest,
    read_resolved_evaluation,
    states_product, states_ref, verified_imported_subject, verify_initial_rollout, verify_rollout_selection,
    verify_rollout_trial_axis, verify_synthesized_rollout,
)
from feedbax.contracts.rollout_request import initial_evaluation_references
from feedbax.persistence.array_container import open_array_container
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint
from feedbax.persistence.method_checkpoint import parse_method_checkpoint_manifest
from feedbax.persistence.receipt_content import ClosureVisitors, success_content_objects, verify_success_content
from feedbax.persistence.best_selection import rank_train_metric
from feedbax.persistence.train_metrics import passes_final_metric_condition


type DecodeSuccess = Callable[[ContentObjectRef], tuple[Success, DecodedRequest]]
"""Decode a committed receipt and its effective request, for a caller that keeps them decoded."""


def _decode_success(read: Callable[[ContentObjectRef], bytes]) -> DecodeSuccess:
    def decode(ref: ContentObjectRef) -> tuple[Success, DecodedRequest]:
        success = read_success_object(ref, read)
        return success, read_effective_request(success, read)

    return decode


def read_terminal_train_subject(
    store: ImmutableArtifactBlobProvider, pin: TerminalTrainSubject, request_id: RequestId | None = None,
    *, read: Callable[[ContentObjectRef], bytes] | None = None, decode: DecodeSuccess | None = None,
) -> tuple[Success, DocumentTrainingRequestSpec]:
    """Authenticate the exact terminal model and its authored Train documents. ``read`` reads the receipt and its
    request, for a caller that shares those reads; ``decode`` decodes them, for one that keeps them decoded."""
    success, decoded = (decode or _decode_success(read or store.get_object))(pin.receipt)
    return success, _checked_terminal(store, pin, success, decoded, request_id or decoded.id)


def _checked_terminal(
    store: ImmutableArtifactBlobProvider, pin: TerminalTrainSubject, success: Success, decoded: DecodedRequest,
    request_id: RequestId,
) -> DocumentTrainingRequestSpec:
    checkpoint = success.continuation
    if (
        decoded.id != request_id or not isinstance(decoded.spec, DocumentTrainingRequestSpec)
        or checkpoint is None or checkpoint.clock.completed_updates != decoded.spec.target_total
        or pin.model != select_success_product(ProductRef(
            request_id=request_id, role="checkpoint", select=LastMember(),
        ), success)
    ):
        raise ValueError("Pinned subject differs from the exact terminal Train model")
    verify_success_content(store, pin.model)
    return decoded.spec


def terminal_train_subject_at(
    store: ImmutableArtifactBlobProvider, receipt: ContentObjectRef, request_id: RequestId,
    *, attempt: str | None = None, selection: ProductRef | None = None, decode: DecodeSuccess | None = None,
) -> TerminalTrainSubject:
    """Pin the exact committed receipt and its selected model product, decoding the receipt and its request once;
    ``decode`` decodes them, for a caller that keeps them decoded."""
    success, decoded = (decode or _decode_success(store.get_object))(receipt)
    if attempt is not None and attempt != success.attempt:
        raise ValueError("Pinned Train receipt names a different attempt")
    model = select_success_product(ProductRef(request_id=request_id, role="checkpoint", select=LastMember()), success)
    if selection is not None and select_success_product(selection, success) != model:
        raise ValueError(f"Train {request_id} checkpoint/model was not imported")
    pin = TerminalTrainSubject(receipt=receipt, model=model)
    _checked_terminal(store, pin, success, decoded, request_id)
    return pin


def terminal_train_provenance(
    pin: TerminalTrainSubject, success: Success,
) -> tuple[list[ParentRef], Provenance]:
    checkpoint = success.continuation
    assert checkpoint is not None
    occurrence = checkpoint.provenance
    return [ParentRef(
        kind="Success", id=success.attempt, role="subject",
        metadata={"manifest_sha256": pin.receipt.sha256, "request_id": success.request.id},
    )], Provenance(parents=[ParentRef(
        kind="TrainingCheckpointTransactionManifest", id=occurrence.transaction_id, role="checkpoint",
        metadata={
            "manifest_sha256": occurrence.manifest_sha256,
            "completed_updates": checkpoint.clock.completed_updates,
            "producer_job_id": occurrence.run_id,
        },
    )])



def verify_train_terminal(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, checkpoint: CheckpointPublicationSource,
    completed_updates: int | None,
) -> TrainingRunManifest:
    receipt = load_manifest_bytes(store.get_object(ref))
    occurrence = checkpoint.occurrence
    if not isinstance(receipt, TrainingRunManifest) or receipt.job_id is None:
        raise ValueError("Evaluate terminal evidence does not name a Train receipt")
    terminal = receipt.terminal_checkpoint
    if (
        receipt.id != training_run_manifest_id(receipt.job_id)
        or receipt.status != "completed" or receipt.stopped or receipt.completed_batches != completed_updates
        or not isinstance(terminal, ParentRef) or terminal.id != occurrence.transaction_id
        or terminal.metadata.get("manifest_sha256") != occurrence.manifest_sha256
        or (receipt.inherited_terminal_checkpoint is None and receipt.job_id != occurrence.run_id)
    ):
        raise ValueError("Evaluate terminal evidence differs from its exact checkpoint")
    return receipt


def subject_tree(
    store: ImmutableArtifactBlobProvider, value: ContentObjectRef, models: tuple[ContentTreeRef, ...],
) -> ContentTree:
    files = [ContentTreeFile(relative_path="binding.json", object=value)]
    directories = {"models"} if models else set()
    for index, model in enumerate(models):
        prefix = f"models/{index:03}"
        tree = store.get_tree(model)
        directories.update((prefix, f"{prefix}/content"))
        directories.update(f"{prefix}/content/{directory}" for directory in tree.directories)
        files.append(ContentTreeFile(relative_path=f"{prefix}/tree.json", object=model.descriptor))
        files.extend(
            ContentTreeFile(relative_path=f"{prefix}/content/{file.relative_path}", object=file.object)
            for file in tree.files
        )
    return ContentTree(directories=tuple(sorted(directories)), files=tuple(sorted(files, key=lambda file: file.relative_path)))


def read_evaluation_product_model(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest, bound: BoundMember, member_index: int,
) -> ModelDocument:
    """Read a producer's Model through the exact product the rollout bound."""
    if (source := bound.evaluation_subject) is None:
        from feedbax.persistence.model_input import model_product_source

        _, documents = model_product_source(bound, artifacts=store)
        return documents.model

    value = EvaluationSubjectValue.model_validate(bound.descriptor)
    retained = success_content_ref(bound.content)
    if (
        value.resolved is None or read_resolved_evaluation(store, manifest) != value.resolved
        or not isinstance(retained, ContentTreeRef) or bound.content.media_type != EVALUATION_SUBJECT_MEDIA_TYPE
        or not 0 <= member_index < min(len(value.resolved.members), len(manifest.provenance.parents))
    ):
        raise ValueError("The retained Evaluate subject differs from its authenticated Model binding.")
    member = value.resolved.members[member_index]
    if not isinstance(member, ResolvedRolloutMember):
        raise ValueError("The retained Evaluate binding does not name a checkpoint.")
    if source.terminal_checkpoint is None:
        if member_index >= len(source.checkpoints):
            raise ValueError("The retained Evaluate is missing its checkpoint publication.")
        publication = source.checkpoints[member_index]
        checkpoint, spec = read_retained_checkpoint(store, publication, source.producer)
        occurrence = publication.occurrence
        coordinate = checkpoint.clock.completed_updates
        product = model_product(checkpoint)
    else:
        if source.terminal_receipt is None:
            raise ValueError("The retained Evaluate is missing its terminal Model receipt.")
        receipt = read_success_object(source.terminal_receipt, store.get_object)
        if receipt.request != source.producer or receipt.continuation is None:
            raise ValueError("The retained Evaluate names a different terminal Model receipt.")
        spec = read_effective_request(receipt, store.get_object).spec
        if not isinstance(spec, DocumentTrainingRequestSpec):
            raise ValueError("The terminal Model has no recorded Train documents.")
        occurrence = receipt.continuation.provenance
        if occurrence != source.terminal_checkpoint:
            raise ValueError("The retained Evaluate names a different terminal checkpoint.")
        coordinate = receipt.continuation.clock.completed_updates
        product = select_success_product(ProductRef(
            request_id=source.producer.id, role="checkpoint", select=LastMember(),
        ), receipt)

    parent = manifest.provenance.parents[member_index]
    files = {file.relative_path: file.object for file in store.get_tree(retained).files}
    model_ref = success_content_ref(product.content)
    if (
        parent.id != occurrence.transaction_id
        or parent.metadata["manifest_sha256"] != occurrence.manifest_sha256
        or parent.metadata["producer_job_id"] != occurrence.run_id
        or (member.coordinate, member.model_tree) != (coordinate, product.content.sha256)
        or not isinstance(model_ref, ContentTreeRef)
        or files.get(f"models/{member_index:03}/tree.json") != model_ref.descriptor
        or (binding := files.get("binding.json")) is None
        or store.get_object(binding) != canonical_json_v2_bytes(value.model_dump(mode="json"))
    ):
        raise ValueError("The retained Evaluate Model differs from its exact producer product.")
    return spec.trial_documents.model


def evaluation_subject_objects(
    store: ImmutableArtifactBlobProvider, request: DecodedRequest, member: InputMember, bound: BoundMember,
    *, visitors: ClosureVisitors | None = None, read: Callable[[ContentObjectRef], bytes] | None = None,
) -> tuple[ContentObjectRef, ...]:
    """Verify a frozen Evaluate projection without selecting a current Train result. ``read`` reads receipts and
    requests, for a caller that shares those reads."""
    read = read or store.get_object
    source, reference = bound.evaluation_subject, member.reference
    if (
        source is None or bound.key != member.key
        or not isinstance(request.spec, EvaluationRequestSpec) or request.spec.evaluation_type != ROLLOUT_TYPE
        or bound.content.media_type != EVALUATION_SUBJECT_MEDIA_TYPE or not bound.content.tree
    ):
        raise ValueError("Malformed managed Evaluate subject")
    objects = [source.producer.object, *source.producer.documents]
    best_key = None
    if isinstance(reference, BestRank):
        scores = []
        for candidate, claim in zip(reference.candidates, source.ranked_candidates, strict=True):
            if claim.producer.id != candidate.reference.request_id:
                raise ValueError("Best receipt lists a different candidate")
            checkpoint = claim.checkpoint
            refs = (
                claim.receipt, checkpoint.transaction, checkpoint.train_binding,
                claim.producer.object, *claim.producer.documents,
            )
            raw = store.get_object(claim.receipt)
            ranked = rank_train_metric(store, raw, JobReceipt(
                manifest_id=training_run_manifest_id(claim.attempt), manifest_sha256=claim.receipt.sha256,
            ), claim.attempt, reference.metric)
            scores.append(ranked.value)
            refs += ranked.references
            if visitors is not None:
                for ref in refs:
                    visitors.object(ref)
            transaction, spec = read_retained_checkpoint(store, checkpoint, claim.producer)
            receipt = verify_train_terminal(store, claim.receipt, checkpoint, spec.target_total)
            if (
                transaction.clock.completed_updates != spec.target_total
                or transaction.metrics_prefix != ranked.references[0]
            ):
                raise ValueError("Best score is detached from its admitted Train execution")
            if receipt.inherited_terminal_checkpoint is not None:
                resume = StoredTrainBinding.model_validate_json(store.get_object(checkpoint.train_binding)).resume
                if (
                    resume is None or resume.completed_updates != spec.target_total
                    or (resume.run_id, resume.transaction_id, resume.manifest_sha256)
                    != (checkpoint.occurrence.run_id, checkpoint.occurrence.transaction_id, checkpoint.occurrence.manifest_sha256)
                ):
                    raise ValueError("Best receipt inherited a different terminal checkpoint")
            objects.extend(refs)
        winner = reference.winner(scores)
        if source.terminal_receipt != source.ranked_candidates[winner].receipt:
            raise ValueError("Evaluate receipt does not retain the ranked producer's terminal receipt")
        best_key = reference.candidates[winner].key
        reference = reference.candidates[winner].reference
    elif source.ranked_candidates:
        raise ValueError("Fixed Evaluate subject contains Best evidence")
    if not isinstance(reference, ProductRef) or reference.role != "checkpoint" or source.producer.id != reference.request_id:
        raise ValueError("Evaluate receipt names a different Train request")
    if isinstance(reference, ConditionalProduct):
        metric_source = source.terminal_receipt if source.terminal_checkpoint is not None else source.metric_producer
        if metric_source is None:
            raise ValueError("Conditional Evaluate has no final Train result evidence")
        metric_producer = read_success_object(metric_source, read)
        if metric_producer.request != source.producer or not passes_final_metric_condition(store, metric_producer, reference):
            raise ValueError("Evaluate subject's final metrics do not meet the rule")
        objects.extend((metric_source, *success_content_objects(store, metric_producer.products["metrics"][0], visitors=visitors)))
    elif source.metric_producer is not None:
        raise ValueError("Unconditional Evaluate has metric condition evidence")
    if visitors is not None:
        for ref in objects:
            visitors.object(ref)
    producer = read_success_request(source.producer, read)
    if not isinstance(producer.spec, DocumentTrainingRequestSpec):
        raise ValueError("Evaluate subject does not name a Train request")
    value = EvaluationSubjectValue.model_validate(bound.descriptor)
    params = RolloutParameters.model_validate(request.spec.params)
    if best_key is not None:
        params = params.for_best_candidate(best_key)
    selector = reference.select
    if isinstance(selector, UpdateSeriesMember):
        requested, axis = selector.updates, "update"
    elif isinstance(selector, BatchSetMember):
        requested, axis = selector.batches, "checkpoint"
    elif isinstance(selector, BatchMember):
        requested, axis = (selector.batch,), "checkpoint"
    elif isinstance(selector, LastMember) and len(value.requested) == 1:
        requested, axis = value.requested, "checkpoint"
    else:
        raise ValueError("Evaluate subject has an unsupported checkpoint selector")
    if (
        (value.requested, value.axis) != (requested, axis) or bool(source.closure) != bool(value.gaps)
        or (source.terminal_receipt is not None) != isinstance(selector, LastMember)
    ):
        raise ValueError("Evaluate coverage differs from the authored selector")
    resolved = value.resolved
    if resolved is not None and (
        resolved.seed != params.seed or resolved.trial_policy != params.trial_policy
    ):
        raise ValueError("Evaluate trial binding differs from its authored parameters")
    verify_rollout_selection(resolved, params, producer.spec.trial_documents.product_documents().task_source)

    if source.closure is not None:
        if visitors is not None:
            for ref in (source.closure.checkpoint.transaction, source.closure.checkpoint.train_binding):
                visitors.object(ref)
            if source.closure.receipt is not None:
                visitors.object(source.closure.receipt)
        closure, spec = read_retained_checkpoint(store, source.closure.checkpoint, source.producer)
        if source.closure.kind == "recovery" and any(
            gap.update > closure.clock.completed_updates for gap in value.gaps
        ):
            raise ValueError("Evaluate gaps extend beyond the recovery checkpoint")
        objects.extend((source.closure.checkpoint.transaction, source.closure.checkpoint.train_binding))
        if source.closure.receipt is not None:
            if closure.clock.completed_updates != spec.target_total:
                raise ValueError("Evaluate coverage completion differs from its authored horizon")
            verify_train_terminal(store, source.closure.receipt, source.closure.checkpoint, closure.clock.completed_updates)
            objects.append(source.closure.receipt)

    models = []
    if source.terminal_checkpoint is not None:
        if (
            not isinstance(selector, LastMember) or source.terminal_receipt is None
            or source.checkpoints or source.ranked_candidates or resolved is None
        ):
            raise ValueError("Malformed terminal Train subject evidence")
        success = read_success_object(source.terminal_receipt, read)
        product = select_success_product(reference, success)
        pin = TerminalTrainSubject(receipt=source.terminal_receipt, model=product)
        success, _ = read_terminal_train_subject(store, pin, reference.request_id, read=read)
        occurrence = success.continuation
        (item,) = resolved.members
        if (
            occurrence is None or occurrence.provenance != source.terminal_checkpoint
            or source.producer != success.request
            or (occurrence.clock.completed_updates, product.content.sha256) != (item.coordinate, item.model_tree)
        ):
            raise ValueError("Evaluate terminal Train evidence differs from the resolved model")
        if visitors is not None:
            visitors.object(pin.receipt)
        models.append(success_content_ref(product.content))
        objects.extend((pin.receipt, *success_content_objects(store, product, visitors=visitors)))
    for checkpoint, item in zip(
        source.checkpoints, resolved.members if resolved and source.terminal_checkpoint is None else (), strict=True,
    ):
        if visitors is not None:
            visitors.object(checkpoint.transaction)
            visitors.object(checkpoint.train_binding)
            if source.terminal_receipt is not None:
                visitors.object(source.terminal_receipt)
        manifest, spec = read_retained_checkpoint(store, checkpoint, source.producer)
        product = model_product(manifest)
        if (manifest.clock.completed_updates, product.content.sha256) != (item.coordinate, item.model_tree):
            raise ValueError("Evaluate checkpoint differs from its resolved model and coordinate")
        if source.terminal_receipt is not None:
            if item.coordinate != spec.target_total:
                raise ValueError("Evaluate terminal checkpoint differs from its authored horizon")
            verify_train_terminal(store, source.terminal_receipt, checkpoint, item.coordinate)
            objects.append(source.terminal_receipt)
        model_objects = success_content_objects(store, product, visitors=visitors)
        models.append(success_content_ref(product.content))
        objects.extend((checkpoint.transaction, checkpoint.train_binding, *model_objects))

    tree_ref = success_content_ref(bound.content)
    if visitors is not None:
        visitors.object(tree_ref.descriptor)
    tree = store.get_tree(tree_ref)
    descriptor = tree.files[0].object
    if visitors is not None:
        visitors.object(descriptor)
    if (
        tree != subject_tree(store, descriptor, tuple(models))
        or store.get_object(descriptor) != canonical_json_v2_bytes(value.model_dump(mode="json"))
    ):
        raise ValueError("Evaluate subject tree differs from the resolved inputs")
    return (tree_ref.descriptor, descriptor, *objects)


def verify_initial_evaluation_states(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest, refs: dict[str, ContentRef],
    params: RolloutParameters,
) -> None:
    from math import isfinite

    member = verify_initial_rollout(store, manifest, refs, params)
    states = states_ref(manifest)
    should_score = "objective" in refs
    with (
        store.open_owned_object(states.object_ref) as path,
        open_array_container(path, expected_descriptor_sha256=states.descriptor_sha256) as reader,
    ):
        descriptor = DatasetDescriptor.from_json_value(reader.descriptor.metadata)
        descriptor.validate_tensor_shapes({name: value.shape for name, value in reader.descriptor.tensors.items()})
        if (
            descriptor.schema_id != params.states_schema
            or set(descriptor.dimensions).intersection(("checkpoint", "update"))
            or (
                descriptor.coords["replicate"].inline_values if "replicate" in descriptor.coords else ()
            ) != (member.replica_ids if len(member.replica_ids) > 1 else ())
            or descriptor.coords["trial"].inline_values != member.trials
            or ("objective/total" in descriptor.variables) != should_score
            or ("objective/total" in manifest.summary_metrics) != should_score
        ):
            raise ValueError("Initial Evaluate states differ from the accepted document rollout")
        if should_score:
            totals = reader.read_tensor("objective/total").ravel()
            total = sum(float(value) for value in totals) / len(totals)
            if not isfinite(total) or manifest.summary_metrics["objective/total"] != total:
                raise ValueError("Initial Evaluate summary differs from the retained objective")


def read_success_evaluation(store: ImmutableArtifactBlobProvider, success: Success) -> EvaluationManifestRead:
    """The manifest, request and resolved binding of an Evaluate success, each decoded once."""
    ref = success.evaluation_manifest
    assert ref is not None
    return read_evaluation_manifest(
        store, store.get_object(ref), ref, success.attempt, success.request.id,
        JobReceipt(manifest_id=evaluation_manifest_id(success.attempt), manifest_sha256=ref.sha256),
    )


def verify_evaluation_success_evidence(
    store: ImmutableArtifactBlobProvider, success: Success, *, visitors: ClosureVisitors | None = None,
    verify_bound_closure: bool = True, read: EvaluationManifestRead | None = None,
    descriptor: DatasetDescriptor | None = None,
) -> tuple[ContentObjectRef, ...]:
    """Check an Evaluate success against its manifest, request and binding: those of ``read`` when the caller has
    decoded them, and the retained states' ``descriptor`` when it has read it."""
    ref = success.evaluation_manifest
    assert ref is not None
    if read is None:
        read = read_success_evaluation(store, success)
    manifest, params, subject = read.manifest, read.params, read.subject
    if success.products != {"states": (states_product(manifest),)} or manifest.request != success.request.object:
        raise ValueError("Accepted Evaluate manifest differs from the typed Store success")
    manifest_objects = (ref,)
    if manifest.resolved_binding is not None:
        manifest_objects += (manifest.resolved_binding,)
        if visitors is not None:
            visitors.object(manifest.resolved_binding)
    if isinstance(subject, ContentRef):
        decoded = read.request
        if success.request.documents or effective_binding_id(
            decoded, success.inputs, excluded=success.excluded,
        ) != success.effective:
            raise ValueError("Receipt effective identity differs from its recorded bindings")
        refs = initial_evaluation_references(decoded.inputs)
        verify_initial_evaluation_states(store, manifest, refs, params)
        _, imported = verified_imported_subject(store, refs["subject"])
        if visitors is not None:
            for item in imported:
                visitors.object(item)
        return (*manifest_objects, *imported)
    (bound,) = success.inputs["subject"]
    if is_synthesized_model_product(subject):
        if (
            bound.selection is None or not isinstance(origin := manifest.model_origin, SynthesizedModelOrigin)
        ):
            raise ValueError("Accepted Synthesize rollout differs from its Store success")
        binding = SynthesizedSubjectBinding(receipt=bound.selection.receipt, key=origin.key)
        verify_synthesized_rollout(store, manifest, subject, binding, params)
        return manifest_objects
    source = bound.evaluation_subject
    assert source is not None
    value = EvaluationSubjectValue.model_validate(bound.descriptor)
    if (
        read.binding != value.resolved
        or len(manifest.provenance.parents) != len(source.checkpoints) + int(source.terminal_checkpoint is not None)
    ):
        raise ValueError("Accepted Evaluate manifest differs from the typed Store success")
    verify_rollout_trial_axis(store, manifest, read.binding, descriptor)
    occurrences = (source.terminal_checkpoint,) if source.terminal_checkpoint is not None else tuple(
        checkpoint.occurrence for checkpoint in source.checkpoints
    )
    for parent, occurrence in zip(manifest.provenance.parents, occurrences, strict=True):
        if (
            parent.kind != "TrainingCheckpointTransactionManifest" or parent.id != occurrence.transaction_id
            or parent.metadata["manifest_sha256"] != occurrence.manifest_sha256
            or parent.metadata["producer_job_id"] != occurrence.run_id
            or (source.terminal_checkpoint is not None and parent.metadata["completed_updates"] != value.requested[0])
        ):
            raise ValueError("Accepted Evaluate manifest names a different checkpoint occurrence")
    coverage = manifest.provenance.metadata.get("checkpoint_selection")
    if coverage is not None and (
        coverage["requested"] != list(value.requested)
        or coverage.get("gaps", []) != [gap.model_dump(mode="json") for gap in value.gaps]
    ):
        raise ValueError("Accepted Evaluate manifest names different checkpoint coverage")
    evidence = list(manifest_objects)
    best = manifest.provenance.metadata.get("best_rank")
    if isinstance(subject, BestRank):
        if (
            not isinstance(best, dict)
            or (best.get("rank"), best.get("key")) != (subject.rank, subject.key)
            or len(source.ranked_candidates) != len(subject.candidates)
        ):
            raise ValueError("Accepted Evaluate manifest lacks its ranked candidate evidence")
        for evidence_item, claim in zip(best["candidates"], source.ranked_candidates, strict=True):
            if (
                evidence_item["attempt"], evidence_item["request_id"],
                evidence_item["receipt_sha256"], evidence_item["binding_sha256"],
            ) != (claim.attempt, claim.producer.id, claim.receipt.sha256, claim.checkpoint.train_binding.sha256):
                raise ValueError("Accepted Evaluate manifest names different ranked candidate evidence")
    elif best is not None or source.ranked_candidates:
        raise ValueError("Fixed Evaluate manifest contains ranked candidate evidence")
    if source.closure is not None and verify_bound_closure:
        evidence.append(source.closure.checkpoint.transaction)
        if visitors is not None:
            visitors.object(source.closure.checkpoint.transaction)
        settled = coverage["closure"]
        publication = source.closure.checkpoint
        transaction = parse_method_checkpoint_manifest(store.get_object(publication.transaction), publication.pointer)
        if (
            settled["kind"] != source.closure.kind
            or settled["checkpoint"] != transaction.state_sha256
            or (source.closure.kind == "recovery" and settled["attempt"] != transaction.run_id)
        ):
            raise ValueError("Accepted Evaluate manifest names different closure evidence")
    terminal = source.terminal_receipt or (source.closure.receipt if source.closure else None)
    if terminal is not None and (
        len(manifest.input_training_runs) != 1
        or manifest.input_training_runs[0].metadata["manifest_sha256"] != terminal.sha256
        or (source.terminal_checkpoint is not None and (
            manifest.input_training_runs[0].kind != "Success"
            or manifest.input_training_runs[0].metadata["request_id"] != source.producer.id
        ))
    ):
        raise ValueError("Accepted Evaluate manifest names a different Train receipt")
    return tuple(evidence)
