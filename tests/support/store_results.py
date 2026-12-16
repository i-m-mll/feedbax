"""Results written to a Store as a light job publishes one: a dataset output of a report request."""

import numpy as np

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import Product
from feedbax.contracts.request_identity import encode_request
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView, store_request
from scripts.proofs.effective_binding_witness import report_request


def publish_result(store: ImmutableArtifactBlobProvider, title: str, attempt: str, gain: float) -> None:
    """Publish in ``store`` the result ``attempt`` of the report request ``title``: one dataset filled with ``gain``."""
    ref = publish_dataset(store, Dataset.from_arrays({"gain": Variable(np.full((2, 3), gain), ("trial", "state"))}))
    product = Product(
        name="output", content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": ref.descriptor_sha256},
    )
    request = store_request(store, encode_request(report_request(title), {}))
    SuccessView(store).publish(request, attempt=attempt, products={"output": (product,)})
