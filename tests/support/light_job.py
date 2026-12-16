"""Run one request through the light job executor, in process."""

import numpy as np

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetDescriptor
from feedbax.contracts.effective_success import Bindings, BoundMember, Products
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import ALONE_KEY, InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec
from feedbax.dataset import Dataset
from feedbax.host import light_worker
from feedbax.host.light_jobs import LightDeclaration
from feedbax.host.light_worker import Failed, JobStep, Made, run_job
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import dataset_member, open_stored_dataset, publish_dataset

STATES = ProductRef(request_id=f"evaluate:{'0' * 64}", role="states")
"""A stand-in source for an analysis whose input is handed to the job at its edge."""


def no_scratch() -> ImmutableArtifactBlobProvider:
    raise AssertionError("Every output of this job is kept.")


def published_member(store: ImmutableArtifactBlobProvider, dataset: Dataset) -> BoundMember:
    stored = publish_dataset(store, dataset)
    return BoundMember(
        key=ALONE_KEY, content=stored.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": stored.descriptor_sha256},
    )


def analysis_request(request: str, key: str, source: ProductRef, settings: dict) -> DecodedRequest:
    """A request of the operation ``key`` under ``settings``, reading ``source`` as its dataset."""
    model = light_worker.operation_application().operations.resolve(key).value.parameter_model
    return DecodedRequest("analyze", AnalysisRequestSpec(
        analysis_type=key, params=model.model_validate(settings).model_dump(mode="json"),
    ), {"dataset": (InputMember(reference=source),)}, request)


def made_output(store: ImmutableArtifactBlobProvider, outcome) -> tuple[DatasetDescriptor, dict[str, np.ndarray]]:
    """The descriptor and arrays of the one output an outcome made, read back from the Store."""
    assert isinstance(outcome, Made), outcome
    (product,) = outcome.products[next(iter(outcome.products))]
    member = BoundMember(key=ALONE_KEY, content=product.content, descriptor=product.descriptor)
    with open_stored_dataset(store, dataset_member(member)) as dataset:
        descriptor = dataset.descriptor
        return descriptor, {name: np.asarray(dataset.data(name)) for name in (*descriptor.variables, *descriptor.coords)}


def computed(
    store: ImmutableArtifactBlobProvider, request: DecodedRequest, bindings: Bindings, attempt: str,
    outputs: tuple[str, ...], operation: LightDeclaration | None,
) -> Products:
    """The products of a job of ``request`` alone, every output kept; a failure is the test's."""
    (outcome,) = run_job(
        store, (JobStep(request, operation, bindings, dict.fromkeys(outputs, True)),), attempt, scratch=no_scratch,
    ).values()
    assert not isinstance(outcome, Failed), outcome.error
    return outcome.products
