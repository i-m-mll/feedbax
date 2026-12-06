"""Authenticate the canonical Train request and resolve its numerical declaration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING

from pydantic import Field, field_validator, model_validator

from feedbax.checkpoint_coordinates import finite_coordinates
from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError, ContentObjectRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import RequestObject
from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE, ImportedModelSource
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.model_input import document_input_object, read_document_input
from feedbax.contracts.model_values import model_owner_problem
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import ConditionalProduct, ContentRef, LastMember, ProductRef, is_synthesized_model_product
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec, TrialDocuments
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.contracts.train_settings import normalize_train_method
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.project_subject import read_imported_model

if TYPE_CHECKING:
    from contextlib import ExitStack

    from feedbax.contracts.operation import DatasetPort
    from feedbax.contracts.request_identity import DecodedRequest
    from feedbax.dataset import Dataset
    from feedbax.execution.trial_resolution import ResolvedTrialExecution
    from feedbax.persistence.train_job import TrainJobEntry
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.contracts.trial_bindings import InputDriver
    from feedbax.training.methods import RegisteredTrainingMethod
    from pydantic import BaseModel


class CanonicalTrainRequestBinding(StrictModel):
    request: ContentObjectRef
    documents: tuple[ContentObjectRef, ...]
    checkpoint: ConditionalProduct | ProductRef | None = None
    imported_model: ContentRef | None = Field(default=None, exclude_if=lambda value: value is None)
    model: ProductRef | None = Field(default=None, exclude_if=lambda value: value is None)
    model_receipt: ContentObjectRef | None = Field(default=None, exclude_if=lambda value: value is None)
    datasets: dict[str, ProductRef] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The product each Dataset role the method declares reads, by role."""

    @model_validator(mode="after")
    def _one_predecessor(self) -> CanonicalTrainRequestBinding:
        if sum(source is not None for source in (self.checkpoint, self.imported_model, self.model)) > 1:
            raise ValueError("Train accepts one initial model source.")
        if (self.model is None) != (self.model_receipt is None):
            raise ValueError("A synthesized start requires its exact retained receipt.")
        return self


class _PinnedTrainProducer(StrictModel):
    producer_job_id: str
    receipt: dict[str, str]


class PinnedTrainCheckpoint(_PinnedTrainProducer):
    checkpoint: PublishedTrainingCheckpoint


class _StoredTrainPredecessor(_PinnedTrainProducer):
    checkpoint: CheckpointLatestPointer


class _TrainBinding(StrictModel):
    request_id: str
    canonical_request: CanonicalTrainRequestBinding
    checkpoint_catalog: tuple[int, ...] = Field(default=(), exclude_if=lambda value: not value)
    collected_resume: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$")
    dataset_inputs: dict[str, ContentObjectRef] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The receipt of each upstream product the method reads, by producer request, as the Host delivered it."""

    @field_validator("checkpoint_catalog", mode="before")
    @classmethod
    def _validate_catalog(cls, value):
        return finite_coordinates(value) if value else ()

    @property
    def request(self) -> RequestObject:
        return RequestObject(
            id=self.request_id, object=self.canonical_request.request, documents=self.canonical_request.documents,
        )


class ResolvedTrainBinding(_TrainBinding):
    """A Train's request and checkpoint inputs resolved in the current Store."""

    spec: DocumentTrainingRequestSpec
    manifest_root: Path
    resume: PublishedTrainingCheckpoint | None = None
    checkpoint_input: PinnedTrainCheckpoint | None = None

    @model_validator(mode="after")
    def _one_resume_authority(self) -> ResolvedTrainBinding:
        if self.collected_resume is not None and (self.resume is not None or self.checkpoint_input is not None):
            raise ValueError("Collected Train Resume requires the Store job entry as its recovery authority.")
        return self


class BoundStudioTrainingJobInput(ResolvedTrainBinding):
    """A Train's admitted Host delivery in its execution environment."""

    project_id: str


class StoredTrainBinding(_TrainBinding):
    """The attempt sidecar authenticates its request and portable checkpoint coordinates."""

    resume: CheckpointLatestPointer | None = None
    checkpoint_input: _StoredTrainPredecessor | None = None

    @classmethod
    def from_launch(cls, launch: ResolvedTrainBinding) -> StoredTrainBinding:
        def pointer(source: PublishedTrainingCheckpoint) -> CheckpointLatestPointer:
            pointer = source.pointer
            if (
                source.checkpoint_root != train_attempt_path(launch.manifest_root, pointer.run_id)
                or source.completed_updates != pointer.completed_updates
            ):
                raise ValueError("Train checkpoint coordinates differ from their Store custody.")
            return pointer

        checkpoint_input = launch.checkpoint_input
        return cls(
            request_id=launch.request_id, canonical_request=launch.canonical_request,
            checkpoint_catalog=launch.checkpoint_catalog, collected_resume=launch.collected_resume,
            dataset_inputs=launch.dataset_inputs,
            resume=pointer(launch.resume) if launch.resume is not None else None,
            checkpoint_input=_StoredTrainPredecessor(
                producer_job_id=checkpoint_input.producer_job_id, receipt=checkpoint_input.receipt,
                checkpoint=pointer(checkpoint_input.checkpoint),
            ) if checkpoint_input is not None else None,
        )

    def launch(self, store: ImmutableArtifactBlobProvider) -> ResolvedTrainBinding:
        spec = _verify_train_request(self.canonical_request, self.request_id, store)

        def published(pointer: CheckpointLatestPointer) -> PublishedTrainingCheckpoint:
            return PublishedTrainingCheckpoint(
                checkpoint_root=train_attempt_path(store.root, pointer.run_id),
                completed_updates=pointer.completed_updates, pointer=pointer,
            )

        checkpoint_input = self.checkpoint_input
        return ResolvedTrainBinding(
            request_id=self.request_id, canonical_request=self.canonical_request,
            checkpoint_catalog=self.checkpoint_catalog, collected_resume=self.collected_resume,
            dataset_inputs=self.dataset_inputs, spec=spec, manifest_root=store.root, resume=published(self.resume) if self.resume is not None else None,
            checkpoint_input=PinnedTrainCheckpoint(
                producer_job_id=checkpoint_input.producer_job_id, receipt=checkpoint_input.receipt,
                checkpoint=published(checkpoint_input.checkpoint),
            ) if checkpoint_input is not None else None,
        )


def train_attempt_path(root: Path, run_id: str) -> Path:
    if re.fullmatch(r"[A-Za-z0-9_-]+", run_id) is None:
        raise ValueError("job id must be a single identifier")
    return root / "checkpoints" / run_id


def bind_train_datasets(
    launch: ResolvedTrainBinding, views: ExitStack, *, ports: Mapping[str, DatasetPort],
) -> dict[str, Dataset]:
    """Open the Dataset each declared role reads, from the producer receipts the Host delivered."""
    from feedbax.analysis.operation_inputs import verify_dataset
    from feedbax.host.light_jobs import dataset_member
    from feedbax.persistence.dataset import open_stored_dataset
    from feedbax.persistence.effective_success import SuccessView

    references = launch.canonical_request.datasets
    if launch.dataset_inputs.keys() != {reference.request_id for reference in references.values()}:
        raise ValueError("Train delivery does not bind exactly the producers of its dataset inputs.")
    store = ImmutableArtifactBlobProvider(launch.manifest_root)
    view = SuccessView(store)
    decoded = view.read_request(launch.request)
    datasets = {}
    for role, reference in references.items():
        (member,) = decoded.inputs[role]
        bound = view.resolve(decoded, member, launch.dataset_inputs[reference.request_id])
        dataset = views.enter_context(open_stored_dataset(store, dataset_member(bound)))
        try:
            verify_dataset(dataset, ports[role], check_dtypes=True)
        except ValueError as error:
            raise ValueError(f"/inputs/{role}: {error}") from error
        datasets[role] = dataset
    return datasets


def read_collected_train_job(launch: ResolvedTrainBinding) -> TrainJobEntry:
    """Resolve the authenticated recovery entry for this canonical Train launch."""
    from feedbax.persistence.train_job import read_train_job

    if launch.collected_resume is None:
        raise ValueError("Train launch does not name a collected attempt.")
    entry = read_train_job(ImmutableArtifactBlobProvider(launch.manifest_root), launch.collected_resume)
    if entry.request != launch.request:
        raise ValueError("Collected Train request differs from its original binding.")
    return entry


def _decode_train(
    request_id: str, data: bytes, read_document: Callable[[str], bytes]
) -> tuple[DocumentTrainingRequestSpec, ProductRef | None, ContentRef | None, ProductRef | None]:
    decoded = decode_request(data, read_document)
    if decoded.id != request_id or not isinstance(
        decoded.spec, DocumentTrainingRequestSpec
    ):
        raise ValueError("Training launch does not match its canonical Train request.")
    checkpoint = None
    imported_model = None
    model = None
    if "checkpoint" in decoded.inputs:
        members = decoded.inputs["checkpoint"]
        if len(members) != 1:
            raise ValueError("/inputs/checkpoint: expected one predecessor checkpoint")
        reference = members[0].reference
        if isinstance(reference, ContentRef) and not reference.tree and reference.media_type == IMPORTED_MODEL_MEDIA_TYPE:
            if decoded.spec.checkpoint_initialization != "initialize_from":
                raise ValueError("/inputs/checkpoint: a Loaded Model supports only initialize_from.")
            imported_model = reference
        elif is_synthesized_model_product(reference):
            if decoded.spec.checkpoint_initialization != "initialize_from":
                raise ValueError("/inputs/checkpoint: a Synthesize model supports only initialize_from.")
            model = reference
        elif (
            isinstance(reference, ProductRef) and reference.role == "checkpoint"
            and reference.request_id.startswith("train:") and isinstance(reference.select, LastMember)
        ):
            checkpoint = reference
        else:
            raise ValueError("/inputs/checkpoint: expected a model product or Loaded Model")
    if (checkpoint is None and imported_model is None and model is None) != (decoded.spec.checkpoint_initialization is None):
        raise ValueError("/inputs/checkpoint: a predecessor and a checkpoint initialization policy must be declared together")
    return decoded.spec, checkpoint, imported_model, model


def train_dataset_inputs(decoded: DecodedRequest) -> dict[str, ProductRef]:
    """The product each Dataset role of a Train request reads: every role but ``checkpoint``, one product each."""
    datasets = {}
    for role, members in decoded.inputs.items():
        if role == "checkpoint":
            continue
        if len(members) != 1 or not isinstance(reference := members[0].reference, ProductRef):
            raise ValueError(f"/inputs/{role}: expected one upstream dataset product")
        datasets[role] = reference
    return datasets


def _resolve_trial(
    documents: TrialDocuments, registries: ApplicationRegistryBundle, *, input_driver: InputDriver | None = None,
) -> ResolvedTrialExecution:
    from feedbax.execution.trial_resolution import resolve_trial_execution

    paired = resolve_trial_execution(
        documents.model, documents.task_source,
        registries.components, registries.expression_functions,
        python_tasks=registries.python_tasks, objective=documents.objective,
        input_bindings=documents.input_bindings, input_driver=input_driver,
    )
    if isinstance(paired, tuple):
        problem = paired[0]
        path = problem.path if problem.path[:1] == ("method",) else ("trial_documents", *problem.path)
        raise ValueError(f"{pointer(path)}: {problem.reason}")
    if problem := model_owner_problem(paired.graph.graph, "checkpoint", registries.components):
        address = paired.lowered.source_address(pointer(problem.path))
        path = ("trial_documents", "model", *address.stored_path()) if address is not None else problem.path
        raise ValueError(f"{pointer(path)}: {problem.reason}")
    return paired


def _method_binding(spec: DocumentTrainingRequestSpec) -> tuple[str, int | None, bytes]:
    # The canonical request encodes integral floats as JSON integers. The installed method restores their types.
    return spec.method, spec.seed, canonical_json_v2_bytes(spec.settings)


def train_input_driver(
    spec: DocumentTrainingRequestSpec, registries: ApplicationRegistryBundle,
) -> InputDriver | None:
    _, method, settings = normalize_train_method(spec, registries.training_methods)
    return method.input_driver(settings)


def bind_canonical_train(
    request_id: str,
    data: bytes,
    documents: Mapping[str, bytes],
    store: ImmutableArtifactBlobProvider,
    *, registries: ApplicationRegistryBundle,
) -> tuple[DocumentTrainingRequestSpec, CanonicalTrainRequestBinding]:
    """Validate a compiler request and retain its exact factored objects in the project store."""
    closure: dict[str, bytes] = {}

    def read_document(digest: str) -> bytes:
        raw = documents[digest]
        closure[digest] = raw
        return raw

    request, checkpoint, imported_model, model = _decode_train(request_id, data, read_document)
    spec, method, settings = normalize_train_method(request, registries.training_methods)
    if _method_binding(spec) != _method_binding(request):
        raise ValueError("Train request must carry the resolved method key and normalized settings.")
    datasets = train_dataset_inputs(decode_request(data, read_document))
    if datasets.keys() != method.inputs.keys():
        raise ValueError(f"/inputs: the method reads {sorted(method.inputs)}, the request binds {sorted(datasets)}")
    _resolve_trial(spec.trial_documents, registries, input_driver=method.input_driver(settings))
    model_receipt = None
    if model is not None:
        from feedbax.persistence.effective_success import SuccessView
        from feedbax.persistence.model_input import read_synthesized_model

        model_receipt = SuccessView(store).authored_ref(model.request_id)
        if model_receipt is None:
            raise ValueError("/inputs/checkpoint: run the selected Synthesize first.")
        read_synthesized_model(store, model_receipt, model)
    if imported_model is not None:
        ref = document_input_object(imported_model)
        if ref.sha256 in documents:
            from feedbax.persistence.effective_success import store_document_inputs

            decoded = decode_request(data, read_document)
            store_document_inputs(store, decoded.inputs, documents.__getitem__)
        source = read_document_input(imported_model, store)
        assert isinstance(source, ImportedModelSource)
        read_imported_model(store, source, verify_bytes=True)
    refs = tuple(
        store.store_rooted_object(raw, namespace="studio-train-document")
        for _, raw in sorted(closure.items())
    )
    return spec, CanonicalTrainRequestBinding(
        request=store.store_rooted_object(data, namespace="studio-train-request"),
        documents=refs,
        checkpoint=checkpoint,
        imported_model=imported_model,
        model=model, model_receipt=model_receipt, datasets=datasets,
    )


@dataclass(frozen=True)
class VerifiedTrainBinding:
    files: tuple[tuple[Path, ContentObjectRef], ...]
    trial: ResolvedTrialExecution
    method: RegisteredTrainingMethod
    settings: BaseModel
    input_driver: InputDriver | None


def _verify_train_request(
    binding: CanonicalTrainRequestBinding, request_id: str, store: ImmutableArtifactBlobProvider,
) -> DocumentTrainingRequestSpec:
    documents = {ref.sha256: ref for ref in binding.documents}
    if len(documents) != len(binding.documents):
        raise ValueError("Canonical Train binding repeats a document object.")
    used: set[str] = set()

    def read_object(ref: ContentObjectRef) -> bytes:
        try:
            return store.get_object(ref)
        except (ArtifactBlobCustodyError, OSError) as error:
            raise ValueError(
                f"Cannot authenticate canonical Train object {ref.object_id}: {error}"
            ) from error

    def read_document(digest: str) -> bytes:
        if digest not in documents:
            raise ValueError(f"Canonical Train binding is missing document object {digest}.")
        used.add(digest)
        return read_object(documents[digest])

    data = read_object(binding.request)
    request, checkpoint, imported_model, model = _decode_train(request_id, data, read_document)
    if (checkpoint, imported_model, model) != (binding.checkpoint, binding.imported_model, binding.model):
        raise ValueError("Canonical Train binding does not match its checkpoint input.")
    if train_dataset_inputs(decode_request(data, read_document)) != binding.datasets:
        raise ValueError("Canonical Train binding does not match its dataset inputs.")
    if used != documents.keys():
        raise ValueError("Canonical Train binding does not name its exact document closure.")
    return request


def verify_training_request_binding(
    launch: ResolvedTrainBinding,
) -> tuple[tuple[Path, ContentObjectRef], ...]:
    """Verify the exact request and document closure independently of numerical code."""
    binding = launch.canonical_request
    store = ImmutableArtifactBlobProvider(launch.manifest_root)
    request = _verify_train_request(binding, launch.request_id, store)
    if request != launch.spec or _method_binding(request) != _method_binding(launch.spec):
        raise ValueError("Canonical Train request does not match its admitted execution settings.")
    imported_model, model = binding.imported_model, binding.model
    inputs = () if imported_model is None else (document_input_object(imported_model),)
    if model is not None:
        from feedbax.persistence.model_input import read_synthesized_model
        from feedbax.persistence.model_tree import read_model_tree

        assert binding.model_receipt is not None
        source, _, _ = read_synthesized_model(store, binding.model_receipt, model)
        tree = read_model_tree(store, source.tree, source.encoding)
        inputs = (binding.model_receipt, source.tree.descriptor, *tree.members.values())
    if imported_model is not None:
        source = read_document_input(imported_model, store)
        assert isinstance(source, ImportedModelSource)
        _, tree = read_imported_model(store, source, verify_bytes=True)
        inputs = (*inputs, source.model, source.weights.descriptor, *tree.members.values())
    return tuple((store.object_path(ref), ref) for ref in (binding.request, *binding.documents, *inputs))


def resolve_training_request_binding(
    launch: ResolvedTrainBinding, *, registries: ApplicationRegistryBundle,
) -> VerifiedTrainBinding:
    files = verify_training_request_binding(launch)
    expected, method, settings = normalize_train_method(launch.spec, registries.training_methods)
    if _method_binding(expected) != _method_binding(launch.spec):
        raise ValueError("Installed Train method key or settings differ from the bound request.")
    driver = method.input_driver(settings)
    trial = _resolve_trial(expected.trial_documents, registries, input_driver=driver)
    return VerifiedTrainBinding(files, trial, method, settings, driver)
