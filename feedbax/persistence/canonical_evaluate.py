"""Request custody and dataset reads for saved Evaluate."""

from __future__ import annotations

from functools import lru_cache
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from feedbax.checkpoint_coordinates import finite_coordinates
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import ParentRef, Provenance, StrictModel, validation_failures
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE as STATES_MEDIA_TYPE, REPLICATE_DIM, DatasetProductRef
from feedbax.contracts.effective_success import HeldTrainSubject, TerminalTrainSubject
from feedbax.contracts.jobs import (
    JobReceipt, ReplayAggregate, ReplayMean, ReplaySelection, ReplayTrial,
    StudioEvaluationCheckpoint, StudioEvaluationCheckpointGap,
    StudioEvaluationObjectivePoint, StudioEvaluationObjectiveSeries, StudioEvaluationObjectiveTerm,
)
from feedbax.contracts.live_evaluate import BoundLiveEvaluationPoint
from feedbax.contracts.loaded_model import (
    IMPORTED_MODEL_MEDIA_TYPE, ImportedModelProvenance, ImportedModelSource, decode_imported_model_document,
)
from feedbax.contracts.manifest import (
    EvaluationRunManifest,
    load_manifest_bytes,
)
from feedbax.contracts.model_input import (
    INITIAL_MODEL_MEDIA_TYPE, OBJECTIVE_INPUT_MEDIA_TYPE, TASK_INPUT_MEDIA_TYPE, InitialModelSource,
    document_input_object, read_document_input,
)
from feedbax.contracts.model_origin import ModelProductKey, SynthesizedModelOrigin
from feedbax.contracts.objective_document import ObjectiveDocument, objective_term_labels
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_identity import DecodedRequest, decode_request
from feedbax.contracts.request_refs import (
    BatchMember, BatchSetMember, BestRank, ConditionalProduct, ContentRef, LastMember, ProductRef, UpdateSeriesMember,
    is_synthesized_model_product,
)
from feedbax.contracts.request_specs import EvaluationRequestSpec
from feedbax.contracts.rollout import (
    RAW_STATES_SCHEMA as RAW_STATES_SCHEMA,
    CannotRun,
    ResolvedInitialRollout,
    ResolvedSynthesizedRollout,
    ResolvedRolloutBinding,
    ROLLOUT_TYPE as ROLLOUT_TYPE,
    STATES_SCHEMA as STATES_SCHEMA,
    RolloutParameters as RolloutParameters,
    authored_variation,
    resolve_trial_ids,
    rollout_objective_sha256,
)
from feedbax.contracts.semantic_values import retained_model_address, semantic_key
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.contracts.trial_clock import TrialMeanSelection
from feedbax.contracts.trial_record import StudioTrialReplayResponse, TrialReplayMean
from feedbax.contracts.task_document import PythonTaskSelection, TaskDocument
from feedbax.persistence.evaluation_trial_records import read_linear_state_track, read_trial_layout, read_trial_record
from feedbax.persistence.checkpoint_selection import selected_coordinates
from feedbax.persistence.best_selection import completion_score
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.project_subject import imported_model_provenance, read_imported_model

if TYPE_CHECKING:
    from feedbax.execution.trial_record import SetChoice
    from feedbax.compiler.linear_state_geometry import LinearStatePoint
    from feedbax.component_registry import ComponentRegistry
    from feedbax.contracts.effective_success import BoundMember
    from feedbax.contracts.model_document import ModelDocument
    from feedbax.dataset import Dataset


ROLLOUT_JAX_BACKEND = "cpu"
_LIVE_POINTS = TypeAdapter(tuple[BoundLiveEvaluationPoint, ...])
ROLLOUT_JAX_ENABLE_X64 = False
type EvaluationSubject = ProductRef | BestRank | ContentRef


class EvaluationRequestBinding(StrictModel):
    request: ContentObjectRef
    checkpoint: ConditionalProduct | ProductRef | BestRank | None = Field(default=None, exclude_if=lambda value: value is None)
    initial_model: ContentRef | None = Field(default=None, exclude_if=lambda value: value is None)
    model: ProductRef | None = Field(default=None, exclude_if=lambda value: value is None)
    terminal: TerminalTrainSubject | None = Field(default=None, exclude_if=lambda value: value is None)
    held: HeldTrainSubject | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _one_model_source(self) -> EvaluationRequestBinding:
        if sum(source is not None for source in (self.initial_model, self.checkpoint, self.model)) != 1:
            raise ValueError("Evaluate requires exactly one model subject")
        if (self.terminal is not None or self.held is not None) and self.checkpoint is None:
            raise ValueError("A pinned Train subject requires its checkpoint selection")
        if self.terminal is not None and self.held is not None:
            raise ValueError("Evaluate pins one Train subject")
        if self.held is not None and (
            not isinstance(self.checkpoint, ProductRef) or self.held.producer.id != self.checkpoint.request_id
            or tuple(item.pointer.completed_updates for item in self.held.checkpoints)
            != evaluation_checkpoint_coordinates(self.checkpoint)
        ):
            raise ValueError("Held Train checkpoints differ from the selected updates")
        if self.model is not None and not is_synthesized_model_product(self.model):
            raise ValueError("Synthesize supplies one model without a selector")
        if self.initial_model is not None and (
            self.initial_model.media_type not in {INITIAL_MODEL_MEDIA_TYPE, IMPORTED_MODEL_MEDIA_TYPE} or self.initial_model.tree
        ):
            raise ValueError("Initial Evaluate requires one immutable Model input")
        return self

    @property
    def subject(self) -> EvaluationSubject:
        if self.initial_model is not None:
            return self.initial_model
        if self.model is not None:
            return self.model
        assert self.checkpoint is not None
        return self.checkpoint


class BoundEvaluationJobInput(StrictModel):
    project_id: str
    request_id: str
    manifest_root: Path
    canonical_request: EvaluationRequestBinding


class SynthesizedSubjectBinding(StrictModel):
    receipt: ContentObjectRef
    key: ModelProductKey

    def provenance(self, origin: SynthesizedModelOrigin) -> Provenance:
        return Provenance(parents=[ParentRef(
            kind="Success", id=origin.job_id, role="subject",
            metadata={"manifest_sha256": self.receipt.sha256, "request_id": origin.request_id},
        )])


def _unexpected_document(digest: str) -> bytes:
    raise CannotRun("/params", f"this candidate does not support a factored document {digest}")


def evaluation_checkpoint_coordinates(subject: EvaluationSubject) -> tuple[int, ...] | None:
    if not isinstance(subject, ProductRef):
        return None
    if isinstance(subject.select, BatchMember):
        return finite_coordinates((subject.select.batch,))
    if isinstance(subject.select, UpdateSeriesMember):
        return subject.select.updates
    if isinstance(subject.select, BatchSetMember):
        return subject.select.batches
    return None


@lru_cache(maxsize=64)
def decode_evaluation_request(raw: bytes) -> DecodedRequest:
    return decode_request(raw, _unexpected_document)


@lru_cache(maxsize=64)
def decode_rollout_request(
    request_id: str, raw: bytes,
) -> tuple[EvaluationRequestSpec, RolloutParameters, EvaluationSubject]:
    decoded = decode_evaluation_request(raw)
    spec = decoded.spec
    if decoded.id != request_id or not isinstance(spec, EvaluationRequestSpec):
        raise ValueError("Launch differs from the canonical Evaluate request.")
    if spec.evaluation_type != ROLLOUT_TYPE:
        raise CannotRun("/evaluation_type", "requires the built-in rollout evaluation")
    if spec.numerical_settings.model_dump(exclude_none=True):
        raise CannotRun("/numerical_settings", "numerical overrides are unavailable")
    members = decoded.inputs.get("subject", ())
    if len(members) != 1:
        raise CannotRun("/inputs/subject", "requires one Model subject")
    subject = members[0].reference
    if isinstance(subject, ContentRef):
        initial_evaluation_references(decoded)
    elif decoded.inputs.keys() - {"subject", "objective"}:
        raise CannotRun("/inputs", "a model product rollout takes its subject and an optional Objective")
    elif not is_synthesized_model_product(subject) and not isinstance(subject, BestRank) and (
        not isinstance(subject, ProductRef)
        or subject.role != "checkpoint"
        or not subject.request_id.startswith("train:")
        or not isinstance(subject.select, (LastMember, BatchMember, BatchSetMember, UpdateSeriesMember))
    ):
        raise CannotRun(
            "/inputs/subject/checkpoint",
            "requires a Train checkpoint selected by last, an exact batch, a batch set, or an update series",
        )
    evaluation_objective_reference(decoded)
    try:
        evaluation_checkpoint_coordinates(subject)
    except ValueError as error:
        raise CannotRun("/inputs/subject/checkpoint", str(error)) from error
    try:
        params = RolloutParameters.model_validate(spec.params)
    except ValidationError as error:
        failure = validation_failures(error, "params")[0]
        path = pointer(tuple(map(str, failure.loc)))
        raise CannotRun(path, failure.message) from error
    if params.best_variant_tasks and (
        not isinstance(subject, BestRank)
        or params.best_variant_tasks.keys() - {candidate.key for candidate in subject.candidates}
    ):
        raise CannotRun("/params/best_variant_tasks", "Task variants must name candidates of the ranked subject")
    for path, patch in authored_variation(params.variation):
        if "op" not in patch.model_fields_set:
            raise CannotRun(f"{path}/op", "declare the override operation explicitly")
    return spec, params, subject


def initial_evaluation_references(decoded: DecodedRequest) -> dict[str, ContentRef]:
    required = {
        "subject": {INITIAL_MODEL_MEDIA_TYPE, IMPORTED_MODEL_MEDIA_TYPE},
        "task": {TASK_INPUT_MEDIA_TYPE},
    }
    if "objective" in decoded.inputs:
        required["objective"] = {OBJECTIVE_INPUT_MEDIA_TYPE}
    if decoded.inputs.keys() != required.keys():
        raise CannotRun("/inputs", "initial Evaluate requires a Model and Task, with an optional Objective")
    return {role: _evaluation_document_reference(decoded, role, media_types) for role, media_types in required.items()}


def _evaluation_document_reference(decoded: DecodedRequest, role: str, media_types: set[str]) -> ContentRef:
    members = decoded.inputs[role]
    if len(members) == 1 and isinstance(content := members[0].reference, ContentRef):
        if not content.tree and content.media_type in media_types:
            return content
    raise CannotRun(f"/inputs/{role}", "requires one immutable document of the declared kind")


def evaluation_objective_reference(decoded: DecodedRequest) -> ContentRef | None:
    if "objective" in decoded.inputs:
        return _evaluation_document_reference(decoded, "objective", {OBJECTIVE_INPUT_MEDIA_TYPE})
    return None


def read_evaluation_objective(decoded: DecodedRequest, store: ImmutableArtifactBlobProvider) -> ObjectiveDocument | None:
    if (ref := evaluation_objective_reference(decoded)) is None:
        return None
    objective = read_document_input(ref, store)
    assert isinstance(objective, ObjectiveDocument)
    return objective


def initial_evaluation_provenance(refs: dict[str, ContentRef]) -> Provenance:
    kinds = {
        "subject": "LoadedModel" if refs["subject"].media_type == IMPORTED_MODEL_MEDIA_TYPE else "ModelDocument",
        "task": "TaskDocument", "objective": "ObjectiveDocument",
    }
    return Provenance(parents=[
        ParentRef(kind=kinds[role], id=ref.sha256, role=role, metadata={"sha256": ref.sha256, "size_bytes": ref.size})
        for role, ref in refs.items()
    ])


def recorded_rollout_trials(binding: ResolvedRolloutBinding | None) -> tuple[str, ...]:
    """Return the ordered trials shared by the observed members of a verified rollout."""
    if binding is None:
        return ()
    trials = binding.members[0].trials
    if not trials or any(not trial.strip() for trial in trials) or len(set(trials)) != len(trials):
        raise ValueError("Evaluate record must name distinct nonempty trial IDs.")
    if any(member.trials != trials for member in binding.members[1:]):
        raise ValueError("Evaluate members record different trial selections.")
    return trials


def verify_rollout_selection(
    binding: ResolvedRolloutBinding | None, params: RolloutParameters, source_task: TaskDocument | PythonTaskSelection,
) -> None:
    """Authenticate the record's selection against the exact request Task, without loading a plugin."""
    from feedbax.training.evaluation_variant import resolve_evaluation_task

    if binding is None:
        return
    task = resolve_evaluation_task(source_task, params.variation)
    expected = resolve_trial_ids(params.trial_set, task)
    recorded = recorded_rollout_trials(binding)
    if isinstance(expected, tuple) and recorded != expected:
        raise ValueError("Evaluate trial binding differs from its authored selection.")


def verify_rollout_trial_axis(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest, binding: ResolvedRolloutBinding | None,
) -> None:
    from feedbax.persistence.dataset import open_stored_dataset

    trials = recorded_rollout_trials(binding)
    with open_stored_dataset(store, states_ref(manifest)) as dataset:
        descriptor = dataset.descriptor
        if trials:
            coordinate = descriptor.coords.get("trial")
            if coordinate is None or coordinate.inline_values != trials:
                raise ValueError("Evaluate dataset differs from its recorded trials.")
        elif "trial" in descriptor.dimensions:
            raise ValueError("Evaluate has a trial axis without an observed rollout.")


def verify_initial_rollout(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest, refs: dict[str, ContentRef],
    params: RolloutParameters,
) -> ResolvedInitialRollout:
    binding = read_resolved_evaluation(store, manifest)
    if binding is None:
        raise ValueError("Initial rollout manifest lacks its resolved inputs")
    (member,) = binding.members
    objective = refs.get("objective")
    loaded, _ = verified_imported_subject(store, refs["subject"])
    if (
        not isinstance(member, ResolvedInitialRollout) or member.initial_model != refs["subject"].sha256
        or manifest.input_training_runs or manifest.provenance != initial_evaluation_provenance(refs)
        or "placement" in manifest.metadata
        or binding.objective != (objective.sha256 if objective is not None else None)
        or manifest.loaded_model != loaded or member.replica_ids != (loaded.replicas if loaded else ())
        or (binding.seed, binding.trial_policy) != (params.seed, params.trial_policy)
    ):
        raise ValueError("Initial rollout manifest differs from its exact document subject")
    task = read_document_input(refs["task"], store)
    assert isinstance(task, (TaskDocument, PythonTaskSelection))
    verify_rollout_selection(binding, params, task)
    return member


def verified_imported_subject(
    store: ImmutableArtifactBlobProvider, subject: ContentRef, *, verify_bytes: bool = False,
) -> tuple[ImportedModelProvenance | None, tuple[ContentObjectRef, ...]]:
    if subject.media_type != IMPORTED_MODEL_MEDIA_TYPE:
        return None, ()
    source = read_document_input(subject, store)
    assert isinstance(source, ImportedModelSource)
    _, tree = read_imported_model(store, source, verify_bytes=verify_bytes)
    return imported_model_provenance(source, tree), (
        source.model, source.weights.descriptor, *tree.members.values(),
    )


def verify_synthesized_rollout(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest, subject: ProductRef,
    binding: SynthesizedSubjectBinding, params: RolloutParameters,
) -> None:
    from feedbax.persistence.model_input import read_synthesized_model

    source, spec, success = read_synthesized_model(store, binding.receipt, subject)
    origin = SynthesizedModelOrigin(kind="synthesized", key=binding.key, job_id=success.attempt, request_id=subject.request_id)
    effective = read_resolved_evaluation(store, manifest)
    if effective is None:
        raise ValueError("Synthesize rollout manifest lacks its resolved inputs")
    (member,) = effective.members
    explicit = evaluation_objective_reference(decode_evaluation_request(store.get_object(manifest.request)))
    objective = rollout_objective_sha256(spec.trial_documents.objective) if explicit is None else explicit.sha256
    if (
        not isinstance(member, ResolvedSynthesizedRollout) or member.model_tree != source.tree.descriptor.sha256
        or manifest.model_origin != origin or manifest.provenance != binding.provenance(origin)
        or manifest.input_training_runs or "placement" in manifest.metadata
        or effective.objective != objective
        or (effective.seed, effective.trial_policy) != (params.seed, params.trial_policy)
    ):
        raise ValueError("Evaluate receipt differs from its exact Synthesize model subject")
    verify_rollout_selection(effective, params, spec.trial_documents.product_documents().task_source)
    verify_rollout_trial_axis(store, manifest, effective)


def best_bound_rank(subject: BestRank, binding: dict, *, root: Path | None = None) -> int:
    evidence = binding["best_rank"]
    if (evidence["key"], evidence["rank"]) != (subject.key, subject.rank):
        raise ValueError("Best binding differs from the requested rank.")
    candidates = evidence["candidates"]
    scores = []
    for candidate, claim in zip(subject.candidates, candidates, strict=True):
        completion = claim["completion"]
        score = claim["score"]
        if (
            completion["request_id"] != candidate.reference.request_id
            or type(score) not in (int, float)
            or (root is not None and completion_score(root, completion, subject.metric) != score)
        ):
            raise ValueError("Best binding differs from its authenticated candidate result.")
        scores.append(score)
    winner = subject.winner(scores)
    if binding["completion"] != candidates[winner]["completion"]:
        raise ValueError("Evaluate completion differs from the ranked Train subject.")
    return winner


def exact_evaluation_subject(
    subject: ProductRef | BestRank, binding: dict, *, root: Path | None = None,
) -> ProductRef:
    if isinstance(subject, ProductRef):
        if "best_rank" in binding:
            raise ValueError("Fixed Evaluate subject received Best evidence.")
        return subject
    return subject.candidates[best_bound_rank(subject, binding, root=root)].reference


def state_key(owner: str, symbol: str) -> str:
    """Project a declared state symbol of a root occurrence into a dataset key."""
    return semantic_key("model", "state", (owner,), symbol)


def evaluation_manifest_id(job_id: str) -> str:
    return f"feedbax-evaluate-attempt:{job_id}"


def evaluation_subject_provenance(binding: dict) -> tuple[list[ParentRef], Provenance]:
    """Project the exact Host edge into an Evaluate receipt without reselection."""
    if selection := binding.get("checkpoint_selection"):
        members = selection["members"]
        metadata = {
            "checkpoint_selection": {
                "anchor": binding["dependency_job_id"],
                **{key: selection[key] for key in ("requested", "selector_sha256", "lineage", "lineage_tip")},
            },
        }
        if "live_evaluation_points" in binding:
            _LIVE_POINTS.validate_python(binding["live_evaluation_points"])
            metadata["live_evaluation_points"] = binding["live_evaluation_points"]
        train = []
        if "gaps" in selection:
            closure = selection["closure"]
            product = closure["product"]
            metadata["checkpoint_selection"]["gaps"] = selection["gaps"]
            metadata["checkpoint_selection"]["closure"] = {
                "kind": closure["kind"],
                "attempt": product["producer_job_id"],
                "checkpoint": product["checkpoint"]["transaction_root_sha256"],
            }
            if closure["kind"] == "completion":
                receipt = JobReceipt.model_validate(product["receipt"])
                train.append(ParentRef(
                    kind="TrainingRunManifest", id=receipt.manifest_id, role="coverage_closure",
                    metadata={"manifest_sha256": receipt.manifest_sha256},
                ))
    else:
        completion = binding["completion"]
        members = [completion]
        metadata = {}
        receipt = JobReceipt.model_validate(completion["receipt"])
        train = [ParentRef(
            kind="TrainingRunManifest", id=receipt.manifest_id, role="subject",
            metadata={"manifest_sha256": receipt.manifest_sha256},
        )]
        if best := binding.get("best_rank"):
            metadata["best_rank"] = {
                "rank": best["rank"], "key": best["key"],
                "candidates": [
                    {
                        "attempt": claim["completion"]["producer_job_id"],
                        "request_id": claim["completion"]["request_id"],
                        "receipt_sha256": claim["completion"]["receipt"]["manifest_sha256"],
                        "binding_sha256": claim["completion"]["binding_sha256"],
                        "score": claim["score"],
                    }
                    for claim in best["candidates"]
                ],
            }
    parents = []
    for member in members:
        point = member["checkpoint"]
        attributes = {
            "manifest_sha256": point["manifest_sha256"],
            "completed_updates": point["completed_updates"],
            "producer_job_id": point["run_id"],
        }
        if selection:
            attributes.update({
                "publication_cursor": member["publication_cursor"],
                "binding_sha256": member["binding_sha256"],
                "producer_request_id": member["request_id"],
                "transaction_root_sha256": point["transaction_root_sha256"],
            })
        parents.append(ParentRef(
            kind="TrainingCheckpointTransactionManifest", id=point["transaction_id"],
            role="checkpoint", metadata=attributes,
        ))
    return train, Provenance(parents=parents, metadata=metadata)


def held_train_provenance(pin: HeldTrainSubject) -> tuple[list[ParentRef], Provenance]:
    """Project pinned held Train checkpoints into an Evaluate receipt."""
    return [], Provenance(
        parents=[
            ParentRef(
                kind="TrainingCheckpointTransactionManifest", id=source.pointer.transaction_id, role="checkpoint",
                metadata={
                    "manifest_sha256": source.pointer.manifest_sha256,
                    "completed_updates": source.pointer.completed_updates,
                    "producer_job_id": source.pointer.run_id,
                    "producer_request_id": pin.producer.id,
                    "binding_sha256": source.train_binding.sha256,
                },
            )
            for source in pin.checkpoints
        ],
        metadata={"checkpoint_selection": {
            "requested": [source.pointer.completed_updates for source in pin.checkpoints],
        }},
    )


def decode_evaluation_manifest(
    store: ImmutableArtifactBlobProvider, raw: bytes, ref: ContentObjectRef,
    job_id: str, request_id: str, receipt: JobReceipt,
) -> tuple[EvaluationRunManifest, RolloutParameters, EvaluationSubject]:
    if receipt.manifest_id != evaluation_manifest_id(job_id):
        raise ValueError("Evaluation receipt names a different attempt.")
    if ref.sha256 != receipt.manifest_sha256:
        raise ValueError("Evaluation manifest does not match the Host receipt.")
    manifest = load_manifest_bytes(raw)
    if (
        not isinstance(manifest, EvaluationRunManifest)
        or manifest.id != receipt.manifest_id
        or manifest.status != "completed"
    ):
        raise ValueError("Evaluation manifest does not certify this completed request attempt.")
    if "live_evaluation_points" in manifest.provenance.metadata:
        _LIVE_POINTS.validate_python(manifest.provenance.metadata["live_evaluation_points"])
    raw_request = store.get_object(manifest.request)
    _, params, subject = decode_rollout_request(request_id, raw_request)
    if (manifest.loaded_model is not None) != (
        isinstance(subject, ContentRef) and subject.media_type == IMPORTED_MODEL_MEDIA_TYPE
    ):
        raise ValueError("Evaluate result differs from its canonical request and declared inputs.")
    if (objective := evaluation_objective_reference(decode_evaluation_request(raw_request))) is not None:
        store.verify_object(document_input_object(objective))
        if (effective := read_resolved_evaluation(store, manifest)) is not None and effective.objective != objective.sha256:
            raise ValueError("Evaluate result used a different Objective than the request.")
    return manifest, params, subject


def read_resolved_evaluation(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest,
) -> ResolvedRolloutBinding | None:
    ref = manifest.resolved_binding
    if ref is None:
        return None
    binding = strict_model_validate_json(ResolvedRolloutBinding, store.get_object(ref))
    if binding.digest() != ref.sha256:
        raise ValueError("Evaluate resolved inputs are not canonical")
    return binding


def verify_evaluation_receipt(
    root: Path, *, attempt: str, request_id: str, receipt: JobReceipt, binding: dict,
    manifest_object: ContentObjectRef,
) -> tuple[EvaluationRunManifest, RolloutParameters, EvaluationSubject]:
    """Authenticate the worker receipt against the exact Host dependency."""
    store = ImmutableArtifactBlobProvider(root)
    result = decode_evaluation_manifest(
        store, store.get_object(manifest_object), manifest_object, attempt, request_id, receipt,
    )
    manifest, params, subject = result
    if isinstance(subject, ContentRef):
        if binding:
            raise ValueError("Initial Evaluate cannot have a Train binding")
        refs = initial_evaluation_references(decode_request(store.get_object(manifest.request), _unexpected_document))
        for content in refs.values():
            store.verify_object(document_input_object(content))
        verify_initial_rollout(store, manifest, refs, params)
        return result
    if is_synthesized_model_product(subject):
        verify_synthesized_rollout(store, manifest, subject, SynthesizedSubjectBinding.model_validate(binding["model_subject"]), params)
        return result
    if "terminal" in binding:
        from feedbax.persistence.evaluation_subject import read_terminal_train_subject, terminal_train_provenance

        if not isinstance(subject, ProductRef) or not isinstance(subject.select, LastMember):
            raise ValueError("Store terminal subject requires an authored last checkpoint")
        pin = TerminalTrainSubject.model_validate(binding["terminal"])
        success, _ = read_terminal_train_subject(store, pin, subject.request_id)
        train, provenance = terminal_train_provenance(pin, success)
        if manifest.input_training_runs != train or manifest.provenance != provenance or "placement" in manifest.metadata:
            raise ValueError("Evaluate receipt differs from its exact Store subject provenance")
        return result
    if "held" in binding:
        from feedbax.persistence.checkpoint_publication import read_retained_checkpoint

        pin = HeldTrainSubject.model_validate(binding["held"])
        if (
            not isinstance(subject, ProductRef) or pin.producer.id != subject.request_id
            or tuple(item.pointer.completed_updates for item in pin.checkpoints)
            != evaluation_checkpoint_coordinates(subject)
        ):
            raise ValueError("Held Train checkpoints differ from the authored Evaluate subject")
        for source in pin.checkpoints:
            read_retained_checkpoint(store, source, pin.producer)
        train, provenance = held_train_provenance(pin)
        if (
            manifest.input_training_runs != train or manifest.provenance != provenance
            or manifest.metadata.get("placement", "ordinary") != "ordinary"
        ):
            raise ValueError("Evaluate receipt differs from its exact held Train provenance")
        return result
    selected_subject = exact_evaluation_subject(subject, binding)
    if (coordinates := evaluation_checkpoint_coordinates(selected_subject)) is not None:
        selection = binding["checkpoint_selection"]
        members = selection["members"]
        if (
            list(coordinates) != selection["requested"]
            or ("gaps" in selection and not isinstance(subject.select, UpdateSeriesMember))
            or selected_coordinates(selection) != tuple(
                member["checkpoint"]["completed_updates"] for member in members
            )
        ):
            raise ValueError("Evaluate checkpoint selection differs from its authored coordinates.")
        if "gaps" in selection:
            members = [*members, selection["closure"]["product"]]
    else:
        members = [binding["completion"]]
    if any(
        member["request_id"] != selected_subject.request_id
        for member in members
    ):
        raise ValueError("Evaluate checkpoint evidence differs from its admitted Train subject.")
    train, provenance = evaluation_subject_provenance(binding)
    if (
        ("live_evaluation_points" in binding) != (manifest.metadata.get("placement") == "live")
        or manifest.input_training_runs != train
        or manifest.provenance.parents != provenance.parents
        or manifest.provenance.metadata != provenance.metadata
    ):
        raise ValueError("Evaluate receipt differs from its accepted checkpoint provenance.")
    return result


def states_ref(manifest: EvaluationRunManifest) -> DatasetProductRef:
    (artifact,) = (item for item in manifest.artifacts if item.role == "states")
    if artifact.media_type != STATES_MEDIA_TYPE or artifact.storage_backend != "feedbax-cas":
        raise ValueError("Evaluation states do not name a safetensors object in custody.")
    return DatasetProductRef(
        content=ContentRef(sha256=artifact.sha256, size=artifact.size_bytes),
        descriptor_sha256=artifact.metadata["descriptor_sha256"],
    )


def states_product(manifest: EvaluationRunManifest):
    """Project the manifest's exact dataset to the shared typed Store product."""
    from feedbax.contracts.effective_success import Product

    states = states_ref(manifest)
    return Product(
        name="states", content=states.content.model_copy(update={"media_type": STATES_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": states.descriptor_sha256},
    )


def _evaluation_model_document(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest, subject: EvaluationSubject,
    bound: BoundMember | None, member_index: int,
) -> ModelDocument:
    """Read the Model document named by the exact evaluated subject."""
    if isinstance(subject, ContentRef):
        source = read_document_input(subject, store)
        if isinstance(source, ImportedModelSource):
            return decode_imported_model_document(store.get_object(source.model))
        assert isinstance(source, InitialModelSource)
        return source.document

    from feedbax.persistence.evaluation_subject import read_evaluation_product_model

    if bound is None:
        raise ValueError("The retained Evaluate has no authenticated Model product binding.")
    return read_evaluation_product_model(store, manifest, bound, member_index)


def _scene_points(
    store: ImmutableArtifactBlobProvider, manifest: EvaluationRunManifest, subject: EvaluationSubject,
    bound: BoundMember | None, member_index: int, params: RolloutParameters,
    components: ComponentRegistry, variables: Collection[str],
) -> tuple[tuple[str, LinearStatePoint], ...]:
    """Project authored position spans without resolving or realizing a graph."""
    from feedbax.compiler.linear_state_geometry import linear_state_points

    model = _evaluation_model_document(store, manifest, subject, bound, member_index)
    overrides = {edit.path: edit.value for _, edit in authored_variation(params.variation)}
    return tuple(
        (point.address.to_text(), point) for point in linear_state_points(model, components, overrides)
        if point.vector in variables
    )


class EvaluationResult:
    """Open the dataset through the exact receipt of one successful Jobs attempt.

    Jobs supplies a manifest object only after authenticating the typed Store success
    and its exact states product.
    """

    def __init__(
        self, root: Path, job_id: str, request_id: str, receipt: JobReceipt,
        *, manifest_object: ContentObjectRef, subject_input: BoundMember | None = None,
    ):
        self._root = root
        self._job_id = job_id
        self._request_id = request_id
        self.receipt = receipt
        self._manifest_object = manifest_object
        self._subject_input = subject_input

    def _verified_manifest(self, store: ImmutableArtifactBlobProvider) -> tuple[EvaluationRunManifest, RolloutParameters, EvaluationSubject]:
        return decode_evaluation_manifest(
            store, store.get_object(self._manifest_object), self._manifest_object,
            self._job_id, self._request_id, self.receipt,
        )

    def _manifest_params(self) -> RolloutParameters:
        return self._verified_manifest(ImmutableArtifactBlobProvider(self._root))[1]

    def _manifest(self) -> EvaluationRunManifest:
        return self._verified_manifest(ImmutableArtifactBlobProvider(self._root))[0]

    @property
    def size_bytes(self) -> int:
        return states_ref(self._manifest()).content.size

    @contextmanager
    def open_states(self, *, verify: bool = False) -> Iterator[Dataset]:
        """Read Store-owned slices, or authenticate selected tensors on request."""
        from feedbax.persistence.dataset import open_stored_dataset

        store = ImmutableArtifactBlobProvider(self._root)
        manifest, params, _ = self._verified_manifest(store)
        ref = states_ref(manifest)
        with open_stored_dataset(store, ref, verify=verify) as dataset:
            if dataset.descriptor.schema_id != params.states_schema:
                raise ValueError("Evaluation receipt names an incompatible states schema.")
            yield dataset

    def _recorded_scene_points(
        self, variables: Collection[str], member_index: int, components: ComponentRegistry,
    ) -> tuple[tuple[str, LinearStatePoint], ...]:
        if not any(name.startswith("/v1/model/state/") and name.endswith("/vector") for name in variables):
            return ()
        store = ImmutableArtifactBlobProvider(self._root)
        manifest, params, subject = self._verified_manifest(store)
        return _scene_points(store, manifest, subject, self._subject_input, member_index, params, components, variables)

    def recorded_pose_addresses(self, components: ComponentRegistry) -> frozenset[str]:
        """Identify the retained state samples and their derived planar point addresses."""
        with self.open_states() as dataset:
            variables = dataset.descriptor.variables
            return frozenset(
                retained_model_address(name).to_text()
                for name, field in variables.items()
                if name.startswith(("/v1/model/state/", "/v1/model/output/")) and "state_time" in field.dims
            ) | frozenset(name for name, _ in self._recorded_scene_points(variables, 0, components))

    def replay(
        self, show: ReplaySelection, *, checkpoint: int | None = None, replicate: int | None = None,
        components: ComponentRegistry | None = None, set_choices: Sequence[SetChoice] | None = None,
    ) -> StudioTrialReplayResponse:
        """Read trial records for one retained replicate and checkpoint, each naming the Set entries it got."""
        from feedbax.dataset_replicates import select_replicate
        from feedbax.execution.trial_clock import mean_trial_paths
        from feedbax.execution.trial_record import aggregate_trials, shared_trial_records

        trial = show.id if isinstance(show, ReplayTrial) else None
        with self.open_states() as dataset:
            replicates = dataset.descriptor.dimensions.get(REPLICATE_DIM)
            if replicates is not None:
                if replicate is None:
                    raise CannotRun("/replicate", "choose a retained replicate for replay")
                if not 0 <= replicate < replicates:
                    raise CannotRun("/replicate", "the chosen replicate is absent from the retained set")
                dataset = select_replicate(dataset, replicate)
            elif replicate is not None:
                raise CannotRun("/replicate", "the retained result has no replicate dimension")
            descriptor = dataset.descriptor
            update_axis = next((axis for axis in ("update", "checkpoint") if axis in descriptor.dimensions), None)
            selected = ()
            if update_axis is not None:
                checkpoints = dataset.data(update_axis).tolist()
                if checkpoint is None and len(checkpoints) != 1:
                    raise CannotRun("/checkpoint", "choose a retained checkpoint for replay")
                if checkpoint is not None and checkpoint not in checkpoints:
                    raise CannotRun("/checkpoint", "the chosen checkpoint is absent from the retained set")
                selected = (0 if checkpoint is None else checkpoints.index(checkpoint),)
            elif checkpoint is not None:
                raise CannotRun("/checkpoint", "an initial model rollout has no checkpoint")
            trials = dataset.data("trial").tolist()
            if trial is not None and trial not in trials:
                raise CannotRun("/trial", "the selected trial is absent from the retained result")
            indices = range(len(trials)) if trial is None else (trials.index(trial),)
            if descriptor.dimensions["condition"] != 1:
                raise ValueError("The retained trial has more than one condition.")
            state_time = dataset.data("state_time")
            n_steps = len(state_time) - 1
            selection = (*selected, 0)
            layout = read_trial_layout(descriptor)
            position = retained_model_address(layout.positions[0]).to_text() if layout.positions else None
            points = (
                self._recorded_scene_points(descriptor.variables, selected[0] if selected else 0, components)
                if components is not None else ()
            )
            records = []
            for index in indices:
                address = (*selection, index)
                record = read_trial_record(dataset, trials[index], address, layout, set_choices)
                for name, point in points:
                    record.states[name] = read_linear_state_track(dataset, point.vector, point.span, address)
                records.append(record)
            if position is None and points:
                position = points[0][0]
            if position is None and self._manifest_params().kept_fields is not None:
                raise CannotRun("/params/retention", "This Evaluate keeps no position to replay.")
            mean_options = layout.mean_options()
            if isinstance(show, ReplayMean):
                mean_selection = TrialMeanSelection(by=show.by, align=show.align)
                drawn = TrialReplayMean(
                    kind="mean", mean=mean_trial_paths(records, state_time, mean_options, mean_selection),
                )
            elif isinstance(show, ReplayAggregate):
                drawn = aggregate_trials(records, n_steps)
            else:
                drawn = shared_trial_records(records)
            return StudioTrialReplayResponse(
                n_steps=n_steps,
                state_time=state_time.tolist(),
                position=position,
                receipt=self.receipt,
                drawn=drawn,
                mean_options=mean_options,
            )

    def objective_series(self, requested: list[int], *, objective: ObjectiveDocument) -> StudioEvaluationObjectiveSeries:
        """Read held-out values and their exact checkpoint publications."""
        store = ImmutableArtifactBlobProvider(self._root)
        manifest, params, _ = self._verified_manifest(store)
        selection = manifest.provenance.metadata.get("checkpoint_selection")
        if not isinstance(selection, dict) or selection["requested"] != requested:
            raise ValueError("The result does not cover the saved checkpoint rule.")
        objective_hash = rollout_objective_sha256(objective)
        lineage = selection["lineage"]
        if not lineage or len(set(lineage)) != len(lineage) or (
            lineage[0] != selection["anchor"] or lineage[-1] != selection["lineage_tip"]
        ):
            raise ValueError("Invalid Evaluate checkpoint lineage.")
        checkpoints = [_objective_checkpoint(parent) for parent in manifest.provenance.parents]
        gaps = [StudioEvaluationCheckpointGap.model_validate(gap) for gap in selection.get("gaps", ())]
        updates = [checkpoint.completed_updates for checkpoint in checkpoints]
        if (
            any(checkpoint.job_id not in lineage for checkpoint in checkpoints)
            or len(updates) + len(gaps) != len(requested)
            or set(updates) | {gap.update for gap in gaps} != set(requested)
        ):
            raise ValueError("Evaluate checkpoint publications and gaps do not cover the saved rule.")
        condition = None
        trials = ()
        with self.open_states() as dataset:
            if dataset.data("update").tolist() != updates:
                raise ValueError("Evaluate dataset updates differ from its checkpoint publications.")
            points = []
            if updates:
                (condition,) = dataset.data("condition").tolist()
                effective = read_resolved_evaluation(store, manifest)
                trials = recorded_rollout_trials(effective)
                if (
                    effective is None or condition != params.condition_id()
                    or effective.objective != objective_hash
                    or effective.seed != params.seed or effective.trial_policy != params.trial_policy
                    or dataset.data("trial").tolist() != list(trials)
                    or [member.coordinate for member in effective.members] != updates
                ):
                    raise ValueError("Evaluate dataset differs from its resolved scientific inputs.")
                points = _objective_points(dataset, checkpoints, objective, len(trials))
        return StudioEvaluationObjectiveSeries(
            job_id=self._job_id, request_id=self._request_id, receipt=self.receipt,
            lineage=lineage, condition=condition, trials=list(trials), seed=params.seed,
            objective=objective_hash, requested=requested, points=points, gaps=gaps,
        )


def _objective_checkpoint(parent: ParentRef) -> StudioEvaluationCheckpoint:
    if parent.kind != "TrainingCheckpointTransactionManifest" or parent.role != "checkpoint":
        raise ValueError("Evaluate provenance has an unexpected checkpoint parent.")
    meta = parent.metadata
    return StudioEvaluationCheckpoint(
        job_id=meta["producer_job_id"], request_id=meta["producer_request_id"],
        completed_updates=meta["completed_updates"],
        transaction=JobReceipt(manifest_id=parent.id, manifest_sha256=meta["manifest_sha256"]),
        transaction_root_sha256=meta["transaction_root_sha256"],
        binding_sha256=meta["binding_sha256"], publication_cursor=meta["publication_cursor"],
    )


def _objective_points(
    dataset: Dataset, checkpoints: list[StudioEvaluationCheckpoint], objective: ObjectiveDocument, trials: int,
) -> list[StudioEvaluationObjectivePoint]:
    def values(name: str):
        if dataset.descriptor.variables[name].dims != ("update", "condition"):
            raise ValueError(f"Unexpected axes for {name}.")
        return dataset.data(name, (slice(None), 0)).tolist()

    totals = values("objective/total")
    term_prefix = "objective/terms"
    coverage_prefix = "objective/coverage"
    paths = {key.removeprefix(term_prefix) for key in dataset.descriptor.variables if key.startswith(term_prefix + "/")}
    coverage_paths = {
        key.removeprefix(coverage_prefix) for key in dataset.descriptor.variables if key.startswith(coverage_prefix + "/")
    }
    labels = {pointer((key,)): label for key, label in objective_term_labels(objective).items()}
    if paths != coverage_paths or paths != labels.keys():
        raise ValueError("Evaluate objective terms and coverage differ from the authored Objective.")
    terms: list[list[StudioEvaluationObjectiveTerm]] = [[] for _ in checkpoints]
    for path in sorted(paths):
        for row, value, coverage in zip(terms, values(term_prefix + path), values(coverage_prefix + path), strict=True):
            if coverage > trials:
                raise ValueError("Evaluate term coverage exceeds the authored trial count.")
            row.append(StudioEvaluationObjectiveTerm(
                path=path, name=labels[path], value=value, coverage=coverage,
            ))
    return [
        StudioEvaluationObjectivePoint(checkpoint=checkpoint, total=total, terms=row)
        for checkpoint, total, row in zip(checkpoints, totals, terms, strict=True)
    ]
