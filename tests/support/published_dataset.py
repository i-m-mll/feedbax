"""Publish a result whose one output is a small dataset, kept or not kept."""

from hashlib import sha256

import numpy as np

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import NotKeptProduct, Product
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import encode_dataset, publish_dataset
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView, store_request
from scripts.proofs.effective_binding_witness import report_request


def gain_dataset(gain: float) -> Dataset:
    return Dataset.from_arrays({"gain": Variable(np.full((2, 3), gain), ("trial", "state"))})


def published_dataset(store: ImmutableArtifactBlobProvider, title: str, attempt: str, gain: float = 1.0) -> PublishedSuccess:
    ref = publish_dataset(store, gain_dataset(gain))
    product = Product(
        name="output", content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}), descriptor={"descriptor_sha256": ref.descriptor_sha256},
    )
    request = store_request(store, encode_request(report_request(title), {}))
    return SuccessView(store).publish(request, attempt=attempt, products={"output": (product,)})


def not_kept_dataset(store: ImmutableArtifactBlobProvider, title: str, attempt: str) -> PublishedSuccess:
    encoded = encode_dataset(gain_dataset(3.0))
    product = NotKeptProduct(
        name="output", content=ContentRef(sha256=sha256(encoded.data).hexdigest(), size=len(encoded.data), media_type=DATASET_MEDIA_TYPE),
        descriptor={"descriptor_sha256": encoded.descriptor_sha256},
        descriptor_object=store.store_object(encoded.descriptor), kept=False,
    )
    request = store_request(store, encode_request(report_request(title), {}))
    return SuccessView(store).publish(request, attempt=attempt, products={"output": (product,)})
