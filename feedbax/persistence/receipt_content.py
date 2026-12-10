"""Resolve and verify the canonical Store objects behind receipt content."""

from collections.abc import Callable
from dataclasses import dataclass

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.checkpoint_projection import ContinuationEncoding, ContinuationOccurrence
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetProductRef
from feedbax.contracts.effective_success import NotKeptProduct, Product, success_content_ref
from feedbax.contracts.method_checkpoint import TRAIN_METRIC_HISTORY_MEDIA_TYPE
from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE, ImportedModelSource
from feedbax.contracts.model_input import read_document_input
from feedbax.contracts.model_checkpoint import (
    MODEL_TREE_GRAPH_PATH,
    MODEL_TREE_MANIFEST_PATH,
    MODEL_TREE_MEDIA_TYPE,
    SemanticModelEncoding,
)
from feedbax.contracts.request_refs import ContentRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_damage import require_sound


@dataclass(frozen=True)
class ClosureVisitors:
    object: Callable[[ContentObjectRef], None]
    array: Callable[[ContentObjectRef, str], None]


def tree_objects(
    store: ImmutableArtifactBlobProvider,
    ref: ContentTreeRef,
    *,
    model_encoding: SemanticModelEncoding | None = None,
    visitors: ClosureVisitors | None = None,
) -> tuple[ContentObjectRef, ...]:
    if visitors is not None:
        visitors.object(ref.descriptor)
    if model_encoding is not None:
        from feedbax.persistence.array_container import open_array_container
        from feedbax.persistence.model_tree import read_model_tree

        tree = read_model_tree(store, ref, model_encoding)
        if visitors is not None:
            visitors.object(tree.members[MODEL_TREE_GRAPH_PATH])
            visitors.object(tree.members[MODEL_TREE_MANIFEST_PATH])
        for replica in tree.replicas:
            digest = replica.descriptor.array_descriptor_sha256
            if visitors is not None:
                visitors.array(replica.arrays, digest)
            else:
                with (
                    store.open_owned_object(replica.arrays) as path,
                    open_array_container(path, expected_descriptor_sha256=digest),
                ):
                    pass
        return (ref.descriptor, *tree.members.values())
    tree = store.get_tree(ref)
    return (ref.descriptor, *(file.object for file in tree.files))


def success_content_objects(
    store: ImmutableArtifactBlobProvider, value: ContentRef | Product | NotKeptProduct, *,
    visitors: ClosureVisitors | None = None,
) -> tuple[ContentObjectRef, ...]:
    """The Store objects behind content. A product not kept has only its descriptor object in the Store."""
    if isinstance(value, NotKeptProduct):
        return (value.descriptor_object,)
    content = value.content if isinstance(value, Product) else value
    ref = success_content_ref(content)
    if isinstance(ref, ContentObjectRef):
        if content.media_type == TRAIN_METRIC_HISTORY_MEDIA_TYPE:
            from feedbax.persistence.train_metrics import metric_product_prefix, read_metric_prefix

            if not isinstance(value, Product):
                raise ValueError("Train metric history requires a receipt product")
            history = read_metric_prefix(store, metric_product_prefix(value))
            if visitors is not None:
                for _, node in history.chunks:
                    visitors.array(node.container, node.descriptor_sha256)
            return history.references
        if content.media_type == IMPORTED_MODEL_MEDIA_TYPE:
            source = read_document_input(content, store)
            assert isinstance(source, ImportedModelSource)
            if visitors is not None:
                visitors.object(source.model)
            return (ref, source.model, *tree_objects(
                store, source.weights, model_encoding=source.encoding, visitors=visitors,
            ))
        if visitors is not None and content.media_type == DATASET_MEDIA_TYPE and isinstance(value, Product):
            descriptor = value.descriptor
            if not isinstance(descriptor, dict) or descriptor.keys() != {"descriptor_sha256"}:
                raise ValueError(f"Invalid dataset binding for {ref.object_id}")
            binding = DatasetProductRef.model_validate({"content": content, **descriptor})
            visitors.array(ref, binding.descriptor_sha256)
        return (ref,)
    encoding = None
    extra: tuple[ContentObjectRef, ...] = ()
    if content.media_type == MODEL_TREE_MEDIA_TYPE:
        if not isinstance(value, Product):
            raise ValueError("A semantic model binding requires a product array descriptor")
        descriptor = value.descriptor
        if isinstance(descriptor, dict) and "schema_version" in descriptor:
            projection = ContinuationEncoding.model_validate(descriptor)
            encoding = projection.model
            if (state := projection.state) is not None:
                extra = (state.extra.object,)
                if visitors is not None:
                    visitors.array(state.extra.object, state.extra.descriptor_sha256)
        else:
            encoding = SemanticModelEncoding.model_validate(descriptor)
    return (*tree_objects(store, ref, model_encoding=encoding, visitors=visitors), *extra)


def continuation_objects(
    occurrence: ContinuationOccurrence, *, visitors: ClosureVisitors | None = None,
) -> tuple[ContentObjectRef, ...]:
    extra = occurrence.state.extra
    if visitors is not None:
        visitors.array(extra.object, extra.descriptor_sha256)
    return (extra.object,)


def verify_success_content(
    store: ImmutableArtifactBlobProvider, value: ContentRef | Product | NotKeptProduct
) -> None:
    for ref in success_content_objects(store, value):
        require_sound(store, ref)
        store.verify_object(ref)
