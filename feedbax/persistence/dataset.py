"""Persistence for labelled datasets through the shared array container."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import numpy as np

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetDescriptor, DatasetProductRef
from feedbax.contracts.effective_success import BoundMember, ReceiptProduct
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.request_refs import ContentRef
from feedbax.dataset import Dataset, Index, TensorLoader
from feedbax.persistence.array_container import (
    ArrayContainerDescriptor,
    ArrayContainerReader,
    EncodedArrayContainer,
    TensorDigestError,
    encode_array_container,
    open_array_container,
)
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_damage import ObjectVerificationError, observe_failure, occurrence, require_sound


def encode_dataset(dataset: Dataset) -> EncodedArrayContainer:
    """Encode the semantic descriptor and all numerical fields as one array object."""
    descriptor = dataset.descriptor
    return encode_array_container(
        {name: np.asarray(dataset.data(name)) for name in descriptor.tensor_names},
        metadata=descriptor.json_value(),
    )


def dataset_member(member: BoundMember | ReceiptProduct) -> DatasetProductRef:
    """Read the shared retained Dataset product encoding used by Evaluate and Analyze."""
    descriptor = member.descriptor
    content = member.content if isinstance(member, BoundMember) else member.recorded
    if (
        content.media_type != DATASET_MEDIA_TYPE
        or not isinstance(descriptor, dict)
        or descriptor.keys() != {"descriptor_sha256"}
    ):
        raise ValueError(
            "Dataset input or output requires typed content and an array descriptor digest"
        )
    return DatasetProductRef.model_validate({"content": content, **descriptor})


def read_descriptor_object(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> DatasetDescriptor:
    """The dataset descriptor in a Store's descriptor object, which names the shape of an output the Store does not
    keep."""
    payload = strict_json_loads(store.get_object(ref))
    if not isinstance(payload, dict) or "metadata" not in payload:
        raise ValueError("A descriptor object holds an array descriptor.")
    return DatasetDescriptor.from_json_value(payload["metadata"])


def publish_dataset(store: ImmutableArtifactBlobProvider, dataset: Dataset) -> DatasetProductRef:
    """Encode a dataset locally and publish its exact bytes in immutable custody."""
    return publish_encoded(store, encode_dataset(dataset))


def publish_encoded(store: ImmutableArtifactBlobProvider, encoded: EncodedArrayContainer) -> DatasetProductRef:
    """Publish an encoded dataset's exact bytes in immutable custody. The bytes are this process's own encoding, so
    they are hashed once for the object and not read back."""
    stored = store.store_object(encoded.chunks)
    return DatasetProductRef(
        content=ContentRef(sha256=stored.sha256, size=stored.size_bytes),
        descriptor_sha256=encoded.descriptor_sha256,
    )


def hold_dataset(
    store: ImmutableArtifactBlobProvider, scratch: ImmutableArtifactBlobProvider, dataset: Dataset, scope: str,
) -> tuple[DatasetProductRef, ContentObjectRef]:
    """Write a dataset the Store does not keep to the job's `scratch`, without the Store's lock, and to the Store only
    its descriptor object, staged for the job `scope`; its reference and the descriptor object."""
    from feedbax.persistence.evidence import stage_outputs

    encoded = encode_dataset(dataset)
    ref = publish_encoded(scratch, encoded)
    with store._exclusive_lock():
        descriptor = store.store_object(encoded.descriptor)
        stage_outputs(store, scope, descriptor)
    return ref, descriptor


def _tensor_shapes(container: ArrayContainerDescriptor) -> dict[str, tuple[int, ...]]:
    return {name: tensor.shape for name, tensor in container.tensors.items()}


def import_dataset(
    store: ImmutableArtifactBlobProvider,
    data: bytes,
    expected: DatasetProductRef,
) -> DatasetProductRef:
    """Validate an incoming dataset against its owning binding before publication."""
    store.store_object(
        data,
        expected=expected.object_ref,
        validate=partial(_verify_dataset_file, descriptor_sha256=expected.descriptor_sha256),
    )
    return expected


def _verify_dataset_file(path: Path, *, descriptor_sha256: str) -> None:
    with open_array_container(path, expected_descriptor_sha256=descriptor_sha256) as reader:
        descriptor = DatasetDescriptor.from_json_value(reader.descriptor.metadata)
        descriptor.validate_tensor_shapes(_tensor_shapes(reader.descriptor))
        reader.verify_tensors()


def _bind_dataset(container: ArrayContainerDescriptor, load: TensorLoader) -> Dataset:
    return Dataset.bind(
        container.metadata,
        tensor_shapes=_tensor_shapes(container),
        load_tensor=load,
    )


@contextmanager
def open_dataset(path: str | Path, *, expected_descriptor_sha256: str) -> Iterator[Dataset]:
    """Authenticate each selected tensor from a file before applying any slice."""
    with open_array_container(path, expected_descriptor_sha256=expected_descriptor_sha256) as reader:
        yield _bind_dataset(reader.descriptor, partial(_read_verified_slice, reader))


def _read_verified_slice(reader: ArrayContainerReader, name: str, index: Index) -> np.ndarray:
    array = reader.read_tensor(name)
    return np.asarray(array[index]) if index else array


@contextmanager
def open_stored_dataset(
    store: ImmutableArtifactBlobProvider,
    ref: DatasetProductRef,
    *,
    verify: bool = False,
) -> Iterator[Dataset]:
    """Open a dataset bound by authenticated owning metadata in immutable custody.

    Header and semantic shape checks happen on open. Numeric reads use the
    pinned object and the codec's slice path. With verify=True, authenticate
    each selected whole tensor before slicing. Use the store's verify_object
    method with ref.object_ref to scrub the entire object.
    """
    object_ref = ref.object_ref
    before = occurrence(store, object_ref) if verify else None
    with ExitStack() as stack:
        try:
            path = stack.enter_context(store.open_owned_object(object_ref, allow_damaged=verify))
        except (FileNotFoundError, ObjectVerificationError):
            if verify:
                store.verify_object(object_ref, verifier="dataset read")
            raise
        reader = stack.enter_context(open_array_container(
            path, expected_descriptor_sha256=ref.descriptor_sha256,
        ))

        def load(name: str, index: Index) -> np.ndarray:
            if not verify:
                require_sound(store, object_ref)
                return np.asarray(reader.read_unverified_slice(name, index))
            try:
                return _read_verified_slice(reader, name, index)
            except TensorDigestError as error:
                observe_failure(
                    store, object_ref, before, error, verifier="dataset read",
                    descriptor_sha256=ref.descriptor_sha256,
                )
                raise

        yield _bind_dataset(reader.descriptor, load)
