"""Request custody and dataset reads for saved Evaluate."""

from __future__ import annotations

from functools import cache, lru_cache
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field, TypeAdapter, model_validator

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import ArtifactRef, ParentRef, Provenance, StrictModel
from feedbax.contracts.dataset import (
    DATASET_MEDIA_TYPE as STATES_MEDIA_TYPE, REPLICATE_DIM, DatasetDescriptor, DatasetProductRef, OutputNotKept,
)
from feedbax.contracts.effective_success import CheckpointPublicationSource, HeldTrainSubject, TerminalTrainSubject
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
    INITIAL_MODEL_MEDIA_TYPE, InitialModelSource,
    document_input_object, read_document_input,
)
from feedbax.contracts.model_origin import ModelProductKey, SynthesizedModelOrigin
from feedbax.contracts.objective_document import ObjectiveDocument, objective_term_labels
from feedbax.contracts.outputs import SUMMARY
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.refusal import Refused
from feedbax.contracts.request_identity import DecodedRequest, decode_request
from feedbax.contracts.request_refs import (
    BestRank, ConditionalProduct, ContentRef, LastMember, ProductRef, UpdateSeriesMember, is_synthesized_model_product,
)
from feedbax.contracts.request_specs import EvaluationRequestSpec
from feedbax.contracts.rollout_request import (
    EvaluationSubject, check_rollout_request, evaluation_checkpoint_coordinates, evaluation_objective_reference,
    initial_evaluation_references,
)
from feedbax.contracts.rollout import (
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
from feedbax.contracts.rollout_dataset import EPOCH_FIELDS
from feedbax.contracts.semantic_values import retained_model_address, semantic_key
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.contracts.trial_clock import TrialMeanSelection
from feedbax.contracts.trial_record import StudioTrialReplayResponse, TrialReplayMean
from feedbax.contracts.task_document import TaskSource, PythonTaskSelection, TaskDocument
from feedbax.persistence.evaluation_trial_records import (
    RecordedTrialLayout, clock_fields, read_linear_state_track, read_trial_layout, read_trial_record,
)
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.project_subject import imported_model_provenance, read_imported_model

if TYPE_CHECKING:
    from feedbax.execution.trial_record import SetChoices
    from feedbax.compiler.linear_state_geometry import LinearStatePoint
    from feedbax.component_registry import ComponentRegistry
    from feedbax.contracts.effective_success import BoundMember
    from feedbax.contracts.model_document import ModelDocument
    from feedbax.dataset import Dataset


ROLLOUT_JAX_BACKEND = "cpu"
_LIVE_POINTS = TypeAdapter(tuple[BoundLiveEvaluationPoint, ...])
ROLLOUT_JAX_ENABLE_X64 = False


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
        if self.held is not None and not held_selects(self.held, self.checkpoint):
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
    produces: dict[str, bool | None]
    """The outputs the run makes and whether the Store keeps each (`feedbax.contracts.outputs.Produces`), by name, or
    by a name prefix ending in ``/`` where the Model's state is known only once realized."""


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
    params, subject = check_rollout_request(spec, decoded.inputs)
    return spec, params, subject


def read_evaluation_objective(decoded: DecodedRequest, store: ImmutableArtifactBlobProvider) -> ObjectiveDocument | None:
    if (ref := evaluation_objective_reference(decoded.inputs)) is None:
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
    binding: ResolvedRolloutBinding | None, params: RolloutParameters, source_task: TaskSource,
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
    descriptor: DatasetDescriptor | None = None,
) -> None:
    """Check the retained states' trial axis against the recorded trials: of ``descriptor`` when the caller has read
    it, else of the descriptor read from the Store."""
    from feedbax.persistence.dataset import open_stored_dataset

    if descriptor is None:
        with open_stored_dataset(store, summary_ref(manifest)) as dataset:
            descriptor = dataset.descriptor
    trials = recorded_rollout_trials(binding)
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
    explicit = evaluation_objective_reference(decode_evaluation_request(store.get_object(manifest.request)).inputs)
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


def best_bound_rank(subject: BestRank, binding: dict, *, store: ImmutableArtifactBlobProvider | None = None) -> int:
    """The position of a ranked Evaluate's winner in its binding, which binds the winner's terminal Model; with
    ``store``, each candidate's score is read again from its Train receipt."""
    from feedbax.contracts.effective_success import read_success_object
    from feedbax.persistence.train_metrics import final_metric_score

    evidence = binding["best_rank"]
    if (evidence["key"], evidence["rank"]) != (subject.key, subject.rank):
        raise ValueError("Best binding differs from the requested rank.")
    candidates = evidence["candidates"]
    scores = []
    for candidate, claim in zip(subject.candidates, candidates, strict=True):
        score = claim["score"]
        if type(score) not in (int, float):
            raise ValueError("Best binding differs from its authenticated candidate result.")
        if store is not None:
            pin = TerminalTrainSubject.model_validate(claim["terminal"])
            success = read_success_object(pin.receipt, store.get_object)
            request = candidate.reference.request_id
            if success.request.id != request or final_metric_score(store, success, request, subject.metric) != score:
                raise ValueError("Best binding differs from its authenticated candidate result.")
        scores.append(score)
    winner = subject.winner(scores)
    if binding["terminal"] != candidates[winner]["terminal"]:
        raise ValueError("Evaluate subject differs from the ranked Train subject.")
    return winner


def best_rank_metadata(subject: BestRank, binding: dict) -> dict:
    """What a ranked Evaluate's manifest records of its ranking."""
    evidence = binding["best_rank"]
    return {
        "rank": evidence["rank"], "key": evidence["key"],
        "candidates": [
            {
                "request_id": candidate.reference.request_id,
                "receipt_sha256": TerminalTrainSubject.model_validate(claim["terminal"]).receipt.sha256,
                "score": claim["score"],
            }
            for candidate, claim in zip(subject.candidates, evidence["candidates"], strict=True)
        ],
    }


def exact_evaluation_subject(
    subject: ProductRef | BestRank, binding: dict, *, store: ImmutableArtifactBlobProvider | None = None,
) -> ProductRef:
    if isinstance(subject, ProductRef):
        if "best_rank" in binding:
            raise ValueError("Fixed Evaluate subject received Best evidence.")
        return subject
    return subject.candidates[best_bound_rank(subject, binding, store=store)].reference


def state_key(owner: str, symbol: str) -> str:
    """Project a declared state symbol of a root occurrence into a dataset key."""
    return semantic_key("model", "state", (owner,), symbol)


def evaluation_manifest_id(job_id: str) -> str:
    """The id of an Evaluate attempt's manifest."""
    return f"feedbax-evaluate-attempt:{job_id}"


def live_points_metadata(binding: dict) -> list:
    """The points a live Evaluate scored while its Train ran, as its manifest records them beside its checkpoints."""
    _LIVE_POINTS.validate_python(binding["live_evaluation_points"])
    return binding["live_evaluation_points"]


def held_selects(pin: HeldTrainSubject, reference: object) -> bool:
    """Whether held checkpoints are what a Train checkpoint ``reference`` selects: its requested updates, in order,
    less the gaps, where a gap is allowed only for a series selector and only with the closure that accounts for it."""
    if not isinstance(reference, ProductRef) or pin.producer.id != reference.request_id:
        return False
    requested = evaluation_checkpoint_coordinates(reference) or ()
    held = tuple(item.pointer.completed_updates for item in pin.checkpoints)
    if held == requested:
        return True
    return (
        isinstance(reference.select, UpdateSeriesMember) and pin.closure is not None
        and held == tuple(update for update in requested if update in set(held))
    )


def verify_held_closure(store: ImmutableArtifactBlobProvider, pin: HeldTrainSubject) -> None:
    """Check the closure held checkpoints carry: its checkpoint is a retained publication of the producer, and a
    completion's receipt is the Train's terminal at that checkpoint."""
    from feedbax.persistence.checkpoint_publication import read_retained_checkpoint
    from feedbax.persistence.evaluation_subject import verify_train_terminal

    if (closure := pin.closure) is None:
        return
    read_retained_checkpoint(store, closure.checkpoint, pin.producer)
    if closure.receipt is not None:
        verify_train_terminal(store, closure.receipt, closure.checkpoint, closure.checkpoint.pointer.completed_updates)


def held_train_provenance(
    pin: HeldTrainSubject, requested: tuple[int, ...], store: ImmutableArtifactBlobProvider,
) -> tuple[list[ParentRef], Provenance]:
    """Project pinned held Train checkpoints into an Evaluate receipt: the publications it read, the updates it
    requested, and, when some were not saved, those gaps and the closure that accounts for them."""
    held = {source.pointer.completed_updates for source in pin.checkpoints}
    selection: dict = {"requested": list(requested)}
    train = []
    if (closure := pin.closure) is not None:
        selection["gaps"] = [
            {"update": update, "reason": "checkpoint_unavailable"} for update in requested if update not in held
        ]
        selection["closure"] = {
            "kind": closure.kind, "attempt": closure.checkpoint.pointer.run_id,
            "checkpoint": closure.checkpoint.pointer.transaction_root_sha256,
        }
        if closure.receipt is not None:
            from feedbax.contracts.manifest import load_manifest_bytes

            train.append(ParentRef(
                kind="TrainingRunManifest", id=load_manifest_bytes(store.get_object(closure.receipt)).id,
                role="coverage_closure", metadata={"manifest_sha256": closure.receipt.sha256},
            ))
    return train, Provenance(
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
        metadata={"checkpoint_selection": selection},
    )


@dataclass(frozen=True)
class EvaluationManifestRead:
    """One Evaluate attempt's manifest, its request and its resolved binding, each decoded once."""

    manifest: EvaluationRunManifest
    request: DecodedRequest
    params: RolloutParameters
    subject: EvaluationSubject
    binding: ResolvedRolloutBinding | None


def read_evaluation_manifest(
    store: ImmutableArtifactBlobProvider, raw: bytes, ref: ContentObjectRef,
    job_id: str, request_id: str, receipt: JobReceipt, *, resolved: bool = True,
) -> EvaluationManifestRead:
    """Check an Evaluate attempt's manifest against its receipt and request. Its resolved binding is read when
    ``resolved`` or when the request's Objective must be checked against it."""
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
    decoded = decode_evaluation_request(raw_request)
    if (manifest.loaded_model is not None) != (
        isinstance(subject, ContentRef) and subject.media_type == IMPORTED_MODEL_MEDIA_TYPE
    ):
        raise ValueError("Evaluate result differs from its canonical request and declared inputs.")
    objective = evaluation_objective_reference(decoded.inputs)
    binding = read_resolved_evaluation(store, manifest) if resolved or objective is not None else None
    if objective is not None:
        store.verify_object(document_input_object(objective))
        if binding is not None and binding.objective != objective.sha256:
            raise ValueError("Evaluate result used a different Objective than the request.")
    return EvaluationManifestRead(manifest, decoded, params, subject, binding)


def decode_evaluation_manifest(
    store: ImmutableArtifactBlobProvider, raw: bytes, ref: ContentObjectRef,
    job_id: str, request_id: str, receipt: JobReceipt,
) -> tuple[EvaluationRunManifest, RolloutParameters, EvaluationSubject]:
    read = read_evaluation_manifest(store, raw, ref, job_id, request_id, receipt, resolved=False)
    return read.manifest, read.params, read.subject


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
        refs = initial_evaluation_references(decode_request(store.get_object(manifest.request), _unexpected_document).inputs)
        for content in refs.values():
            store.verify_object(document_input_object(content))
        verify_initial_rollout(store, manifest, refs, params)
        return result
    if is_synthesized_model_product(subject):
        verify_synthesized_rollout(store, manifest, subject, SynthesizedSubjectBinding.model_validate(binding["model_subject"]), params)
        return result
    if "terminal" in binding:
        from feedbax.persistence.evaluation_subject import read_terminal_train_subject, terminal_train_provenance

        selected = exact_evaluation_subject(subject, binding, store=store)
        if not isinstance(selected.select, LastMember):
            raise ValueError("Store terminal subject requires an authored last checkpoint")
        pin = TerminalTrainSubject.model_validate(binding["terminal"])
        success, _ = read_terminal_train_subject(store, pin, selected.request_id)
        train, provenance = terminal_train_provenance(pin, success)
        if isinstance(subject, BestRank):
            provenance.metadata["best_rank"] = best_rank_metadata(subject, binding)
        if manifest.input_training_runs != train or manifest.provenance != provenance or "placement" in manifest.metadata:
            raise ValueError("Evaluate receipt differs from its exact Store subject provenance")
        return result
    if "held" in binding:
        from feedbax.persistence.checkpoint_publication import read_retained_checkpoint

        pin = HeldTrainSubject.model_validate(binding["held"])
        if not held_selects(pin, subject):
            raise ValueError("Held Train checkpoints differ from the authored Evaluate subject")
        for source in pin.checkpoints:
            read_retained_checkpoint(store, source, pin.producer)
        verify_held_closure(store, pin)
        train, provenance = held_train_provenance(pin, evaluation_checkpoint_coordinates(subject), store)
        live = "live_evaluation_points" in binding
        if live:
            provenance.metadata["live_evaluation_points"] = live_points_metadata(binding)
        if (
            manifest.input_training_runs != train or manifest.provenance != provenance
            or manifest.metadata.get("placement", "ordinary") != ("live" if live else "ordinary")
        ):
            raise ValueError("Evaluate receipt differs from its exact held Train provenance")
        return result
    raise ValueError("Evaluate binding names no Train subject")


HELD_BACKEND = "feedbax-host-held"
"""The storage of an output the Store does not keep: the Host holds its bytes, and the Store its descriptor object."""


def states_artifact(name: str, ref: DatasetProductRef, descriptor: ContentObjectRef | None = None) -> ArtifactRef:
    """The manifest's record of output ``name``: kept in the Store, or held by the Host with ``descriptor``, its
    descriptor object in the Store."""
    return ArtifactRef(
        role="states", logical_name=name, sha256=ref.content.sha256, size_bytes=ref.content.size,
        media_type=STATES_MEDIA_TYPE, storage_backend="feedbax-cas" if descriptor is None else HELD_BACKEND,
        metadata={"descriptor_sha256": ref.descriptor_sha256} | (
            {} if descriptor is None else {"descriptor_size": descriptor.size_bytes}
        ),
    )


def _states(manifest: EvaluationRunManifest) -> dict[str, tuple[DatasetProductRef, ContentObjectRef | None]]:
    """The run's outputs by name, ``summary`` first, each with its descriptor object when the Host holds it."""
    found: dict[str, tuple[DatasetProductRef, ContentObjectRef | None]] = {}
    for artifact in manifest.artifacts:
        if artifact.role != "states":
            continue
        if artifact.media_type != STATES_MEDIA_TYPE or artifact.storage_backend not in ("feedbax-cas", HELD_BACKEND):
            raise ValueError("Evaluation states do not name a safetensors object in custody.")
        digest = artifact.metadata["descriptor_sha256"]
        ref = DatasetProductRef(content=ContentRef(sha256=artifact.sha256, size=artifact.size_bytes), descriptor_sha256=digest)
        held = (
            ContentObjectRef((digest, artifact.metadata["descriptor_size"]))
            if artifact.storage_backend == HELD_BACKEND else None
        )
        if found.setdefault(artifact.logical_name, (ref, held))[0].content.sha256 != artifact.sha256:
            raise ValueError("Evaluation states name an output twice.")
    if next(iter(found), None) != SUMMARY or found[SUMMARY][1] is not None:
        raise ValueError("Evaluation states do not begin with their summary, kept.")
    return found


def states_refs(manifest: EvaluationRunManifest) -> dict[str, DatasetProductRef]:
    """The run's outputs by name: ``summary`` first, then one per recorded field."""
    return {name: ref for name, (ref, _) in _states(manifest).items()}


def summary_ref(manifest: EvaluationRunManifest) -> DatasetProductRef:
    """The run's totals, index coordinates and attributes."""
    return states_refs(manifest)[SUMMARY]


def states_products(manifest: EvaluationRunManifest):
    """Project the manifest's outputs to the shared typed Store products, held ones as not kept."""
    from feedbax.contracts.effective_success import NotKeptProduct, Product

    return tuple(
        Product(
            name=name, content=ref.content.model_copy(update={"media_type": STATES_MEDIA_TYPE}),
            descriptor={"descriptor_sha256": ref.descriptor_sha256},
        ) if held is None else NotKeptProduct(
            name=name, content=ref.content.model_copy(update={"media_type": STATES_MEDIA_TYPE}),
            descriptor={"descriptor_sha256": ref.descriptor_sha256}, descriptor_object=held, kept=False,
        )
        for name, (ref, held) in _states(manifest).items()
    )


@contextmanager
def open_states(
    store: ImmutableArtifactBlobProvider, refs: Mapping[str, DatasetProductRef], *, verify: bool = False,
) -> Iterator[Dataset]:
    """The named outputs of one run, joined into one dataset whose fields are read lazily."""
    from feedbax.dataset import Dataset
    from feedbax.persistence.dataset import open_stored_dataset

    with ExitStack() as stack:
        yield Dataset.join([stack.enter_context(open_stored_dataset(store, ref, verify=verify)) for ref in refs.values()])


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


@dataclass(frozen=True)
class HeldObjects:
    """What the Host holds of one result's outputs for its Store: the Host's held objects, and the digests of the
    outputs it holds."""

    provider: ImmutableArtifactBlobProvider
    digests: frozenset[str]


class EvaluationResult:
    """Open the dataset through the exact receipt of one successful Jobs attempt.

    Jobs supplies a manifest object only after authenticating the typed Store success
    and its exact states product.
    """

    def __init__(
        self, root: Path, job_id: str, request_id: str, receipt: JobReceipt,
        *, manifest_object: ContentObjectRef, subject_input: BoundMember | None = None,
        earlier: Callable[[], Mapping[str, tuple[DatasetProductRef, bool]]] = lambda: MappingProxyType({}),
        held: Callable[[], HeldObjects | None] = lambda: None,
    ):
        self._root = root
        self._job_id = job_id
        self._request_id = request_id
        self.receipt = receipt
        self._manifest_object = manifest_object
        self._subject_input = subject_input
        self._earlier = cache(earlier)
        """The outputs that earlier attempts of this result made and this attempt did not, each with whether the Store
        keeps it, read when asked."""
        self._held = cache(held)
        """What the Host holds for this result's Store, asked only when an output the Store does not keep is opened;
        None with no Host running."""

    def _verified_manifest(self, store: ImmutableArtifactBlobProvider) -> tuple[EvaluationRunManifest, RolloutParameters, EvaluationSubject]:
        return decode_evaluation_manifest(
            store, store.get_object(self._manifest_object), self._manifest_object,
            self._job_id, self._request_id, self.receipt,
        )

    def _manifest(self) -> EvaluationRunManifest:
        return self._verified_manifest(ImmutableArtifactBlobProvider(self._root))[0]

    @property
    def size_bytes(self) -> int:
        return sum(ref.content.size for ref in states_refs(self._manifest()).values())

    def _refs(
        self, manifest: EvaluationRunManifest, names: Collection[str] | None = None,
    ) -> dict[str, tuple[DatasetProductRef, bool]]:
        """This attempt's outputs, each with whether the Store keeps it, and those of earlier attempts when ``names``
        asks for one this attempt lacks or is None."""
        refs = {name: (ref, held is None) for name, (ref, held) in _states(manifest).items()}
        if names is not None and set(names) <= refs.keys():
            return refs
        return refs | {name: item for name, item in self._earlier().items() if name not in refs}

    def _not_kept(self, refs: Mapping[str, tuple[DatasetProductRef, bool]]) -> list[str]:
        """The outputs of ``refs`` the Store does not keep and the Host does not hold for it."""
        held = self._held() if any(not kept for _, kept in refs.values()) else None
        return [
            name for name, (ref, kept) in refs.items()
            if not kept and (held is None or ref.content.sha256 not in held.digests)
        ]

    def _refused(self, names: Iterable[str]) -> Refused:
        return Refused(OutputNotKept(producer=self._request_id, outputs=tuple(f"states/{name}" for name in names)))

    @property
    def outputs(self) -> tuple[str, ...]:
        """The result's outputs by name, ``summary`` first, as this attempt's receipt lists them and then those of
        earlier attempts; reading them opens no dataset."""
        return tuple(self._refs(self._manifest()))

    def readable(self, names: Collection[str]) -> list[str]:
        """Those of ``names`` that the result has and can open now: the Store keeps it, or the Host holds it."""
        refs = self._refs(self._manifest(), names)
        found = {name: refs[name] for name in names if name in refs}
        return [name for name in found if name not in self._not_kept(found)]

    @contextmanager
    def open(self, names: Collection[str] = (), *, verify: bool = False) -> Iterator[Dataset]:
        """``summary`` and the outputs ``names`` names, joined into one dataset: from the Store, or from the Host for an
        output the Store does not keep. Reads Store-owned slices, or authenticates selected tensors on request. Refused
        as `output_not_kept` when the Host does not hold an output the Store does not keep."""
        with self._open(names, verify=verify) as (dataset, _):
            yield dataset

    @contextmanager
    def _open(self, names: Collection[str], *, verify: bool = False) -> Iterator[tuple[Dataset, bool]]:
        """`open`, and whether it read an output the Host holds."""
        from feedbax.dataset import Dataset
        from feedbax.persistence.dataset import open_stored_dataset

        store = ImmutableArtifactBlobProvider(self._root)
        manifest, _, _ = self._verified_manifest(store)
        refs = self._refs(manifest, names)
        if missing := set(names) - refs.keys():
            raise ValueError(f"This Evaluate records no field {min(missing)!r}.")
        refs = {name: item for name, item in refs.items() if name == SUMMARY or name in names}
        if not_kept := self._not_kept(refs):
            raise self._refused(not_kept)
        held = self._held()
        with ExitStack() as stack:
            parts = []
            for name, (ref, kept) in refs.items():
                try:
                    parts.append(stack.enter_context(
                        open_stored_dataset(store if kept or held is None else held.provider, ref, verify=verify),
                    ))
                except FileNotFoundError as error:
                    if kept:
                        raise
                    raise self._refused((name,)) from error
            dataset = Dataset.join(parts)
            if dataset.descriptor.schema_id != STATES_SCHEMA:
                raise ValueError("Evaluation receipt names an incompatible states schema.")
            yield dataset, not all(kept for _, kept in refs.values())

    def _layout(self) -> RecordedTrialLayout:
        with self.open() as summary:
            return read_trial_layout(summary.descriptor)

    def viewed(self) -> frozenset[str]:
        """The outputs Scene and trial replay cannot draw without that this result's trial layout, which ``summary``
        holds, names: the epoch boundaries, and the positions and configurations it recorded."""
        return _viewed(self._layout())

    def _recorded_scene_points(
        self, variables: Collection[str], member_index: int, components: ComponentRegistry,
    ) -> tuple[tuple[str, LinearStatePoint], ...]:
        if not any(map(_state_vector, variables)):
            return ()
        store = ImmutableArtifactBlobProvider(self._root)
        manifest, params, subject = self._verified_manifest(store)
        return _scene_points(store, manifest, subject, self._subject_input, member_index, params, components, variables)

    def recorded_pose_addresses(self, components: ComponentRegistry) -> frozenset[str]:
        """Identify the retained state samples and their derived planar point addresses, opening only the outputs of
        the Model's states and outputs."""
        model = [name for name in self.outputs if name.startswith(("/v1/model/state/", "/v1/model/output/"))]
        with self.open(self.readable(model)) as dataset:
            variables = dataset.descriptor.variables
            return frozenset(
                retained_model_address(name).to_text()
                for name, field in variables.items()
                if name.startswith(("/v1/model/state/", "/v1/model/output/")) and "state_time" in field.dims
            ) | frozenset(name for name, _ in self._recorded_scene_points(variables, 0, components))

    def replay(
        self, show: ReplaySelection, *, checkpoint: int | None = None, replicate: int | None = None,
        components: ComponentRegistry | None = None, set_choices: Sequence[SetChoices] | None = None,
        viewed: Collection[str] = (),
    ) -> StudioTrialReplayResponse:
        """Read trial records for one retained replicate and checkpoint, each naming the Set entries it got. Refused as
        `output_not_kept` when an output the replay cannot draw without is neither kept nor held: one ``viewed`` names
        (those its run's Plan declares) or one this result's trial layout names."""
        from feedbax.dataset_replicates import select_replicate
        from feedbax.execution.trial_clock import mean_trial_paths
        from feedbax.execution.trial_record import aggregate_trials, shared_trial_records

        trial = show.id if isinstance(show, ReplayTrial) else None
        outputs = self.outputs
        layout = self._layout()
        if unmade := (viewed := _viewed(layout) | set(viewed)) - set(outputs):
            raise self._refused(sorted(unmade))
        clock = set(clock_fields(layout))
        with self._open([
            *(name for name in outputs if name in viewed), *self.readable([
                name for name in outputs if name not in viewed and (
                    name in clock or name.startswith(("/v1/task/", "objective/"))
                    or components is not None and _state_vector(name)
                )
            ]),
        ]) as (dataset, held):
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
                held=held,
            )

    def objective_series(self, requested: list[int], *, objective: ObjectiveDocument) -> StudioEvaluationObjectiveSeries:
        """Read held-out values and their exact checkpoint publications."""
        store = ImmutableArtifactBlobProvider(self._root)
        manifest, params, _ = self._verified_manifest(store)
        selection = manifest.provenance.metadata.get("checkpoint_selection")
        if not isinstance(selection, dict) or selection["requested"] != requested:
            raise ValueError("The result does not cover the saved checkpoint rule.")
        objective_hash = rollout_objective_sha256(objective)
        source = self._subject_input.evaluation_subject if self._subject_input is not None else None
        if source is None:
            raise ValueError("Evaluate result names no checkpoint lineage.")
        cursors = {
            (point.checkpoint.run_id, point.checkpoint.transaction_id): point.publication_cursor
            for point in _LIVE_POINTS.validate_python(manifest.provenance.metadata.get("live_evaluation_points", ()))
        }
        checkpoints = [
            _held_objective_checkpoint(source.producer.id, item).model_copy(update={
                "publication_cursor": cursors.get((item.pointer.run_id, item.pointer.transaction_id)),
            })
            for item in source.checkpoints
        ]
        closing = (source.closure.checkpoint.pointer.run_id,) if source.closure is not None else ()
        lineage = list(dict.fromkeys((*(checkpoint.job_id for checkpoint in checkpoints), *closing)))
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
        with self.open() as dataset:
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


def _held_objective_checkpoint(producer: str, source: CheckpointPublicationSource) -> StudioEvaluationCheckpoint:
    pointer = source.pointer
    return StudioEvaluationCheckpoint(
        job_id=pointer.run_id, request_id=producer, completed_updates=pointer.completed_updates,
        transaction=JobReceipt(manifest_id=pointer.transaction_id, manifest_sha256=pointer.manifest_sha256),
        transaction_root_sha256=pointer.transaction_root_sha256, binding_sha256=source.train_binding.sha256,
    )


_TERM_PREFIXES = ("objective/terms", "objective/coverage")
"""Where a run's ``summary`` holds each authored term's value and coverage, by the term's pointer."""


def _viewed(layout: RecordedTrialLayout) -> frozenset[str]:
    return frozenset((*EPOCH_FIELDS, *layout.positions, *layout.configurations))


def _state_vector(name: str) -> bool:
    """Whether ``name`` is a Model state's vector, from which a scene derives its points."""
    return name.startswith("/v1/model/state/") and name.endswith("/vector")


def _objective_points(
    dataset: Dataset, checkpoints: list[StudioEvaluationCheckpoint], objective: ObjectiveDocument, trials: int,
) -> list[StudioEvaluationObjectivePoint]:
    def values(name: str):
        if dataset.descriptor.variables[name].dims != ("update", "condition"):
            raise ValueError(f"Unexpected axes for {name}.")
        return dataset.data(name, (slice(None), 0)).tolist()

    labels = {pointer((key,)): label for key, label in objective_term_labels(objective).items()}
    variables = dataset.descriptor.variables
    if any(f"{prefix}{path}" not in variables for path in labels for prefix in _TERM_PREFIXES):
        raise ValueError("Evaluate objective terms and coverage differ from the authored Objective.")
    totals = values("objective/total")
    terms: list[list[StudioEvaluationObjectiveTerm]] = [[] for _ in checkpoints]
    for path in sorted(labels):
        for row, value, coverage in zip(
            terms, *(values(f"{prefix}{path}") for prefix in _TERM_PREFIXES), strict=True,
        ):
            if coverage > trials:
                raise ValueError("Evaluate term coverage exceeds the authored trial count.")
            row.append(StudioEvaluationObjectiveTerm(
                path=path, name=labels[path], value=value, coverage=coverage,
            ))
    return [
        StudioEvaluationObjectivePoint(checkpoint=checkpoint, total=total, terms=row)
        for checkpoint, total, row in zip(checkpoints, totals, terms, strict=True)
    ]
