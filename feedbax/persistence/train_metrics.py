"""Checkpoint-owned arrays of exact method-authored Train metrics."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isfinite
from typing import Any, cast

import numpy as np

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import ArtifactRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import Product, Success, last_checkpoint, read_effective_request, success_content_ref
from feedbax.contracts.manifest import TrainingRunManifest
from feedbax.contracts.method_checkpoint import (
    TRAIN_METRIC_HISTORY_MEDIA_TYPE, TRAIN_METRIC_HISTORY_NAME, TrainMetricPrefix,
)
from feedbax.contracts.request_refs import ConditionalProduct, ContentRef, RequestId
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.contracts.run_rule import metric_condition_holds
from feedbax.persistence.array_container import decode_array_container, encode_array_container
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.training.methods import MetricDescription

MetricPath = tuple[str, ...]
MetricArrays = dict[MetricPath, np.ndarray]


@dataclass(frozen=True)
class MetricHistory:
    chunks: tuple[tuple[ContentObjectRef, TrainMetricPrefix], ...] = ()

    @property
    def references(self) -> tuple[ContentObjectRef, ...]:
        return tuple(item for ref, node in self.chunks for item in (ref, node.container))


def _read_node(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, completed: int | None) -> TrainMetricPrefix:
    raw = store.get_object(ref)
    node = TrainMetricPrefix.model_validate_json(raw)
    if (
        (completed is not None and node.end_inclusive != completed)
        or raw != canonical_json_v2_bytes(node.model_dump(mode="json"))
    ):
        raise ValueError("Train metric prefix differs from its exact checkpoint coordinate")
    return node


def read_metric_prefix(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef | None, *,
    completed: int | None = None, origin: int | None = None, until: ContentObjectRef | None = None,
) -> MetricHistory:
    """The chunks of the prefix at ``ref``, oldest first, after ``until`` when given."""
    reverse = []
    while ref is not None and ref != until:
        node = _read_node(store, ref, completed)
        reverse.append((ref, node))
        completed, ref = node.start_exclusive, node.previous
    if ref != until:
        raise ValueError("Train metric prefix does not extend its held prefix")
    if origin is not None and origin != completed:
        raise ValueError("Train metric prefix does not cover its request's initial clock")
    return MetricHistory(tuple(reversed(reverse)))


def _metric_layout(arrays: MetricArrays) -> dict[MetricPath, tuple[np.dtype, tuple[int, ...]]]:
    return {path: (array.dtype, array.shape[1:]) for path, array in arrays.items()}


def _read_segment(store: ImmutableArtifactBlobProvider, node: TrainMetricPrefix) -> MetricArrays:
    return _read_described_segment(store, node)[0]


def _read_described_segment(
    store: ImmutableArtifactBlobProvider, node: TrainMetricPrefix,
) -> tuple[MetricArrays, dict[MetricPath, MetricDescription]]:
    decoded = decode_array_container(
        store.get_object(node.container), expected_descriptor_sha256=node.descriptor_sha256,
    )
    paths, descriptions = segment_paths(decoded.descriptor.metadata)
    names = [str(index) for index in range(len(paths))]
    if decoded.tensors.keys() != set(names):
        raise ValueError("Train metric paths differ from the array container")
    arrays = {path: decoded.tensors[name] for path, name in zip(paths, names, strict=True)}
    count = node.end_inclusive - node.start_exclusive
    if any(not array.ndim or len(array) != count or array.dtype.kind not in "biuf" for array in arrays.values()):
        raise ValueError("Train metric arrays differ from their checkpoint coordinates or have a non-real dtype")
    if any(arrays[path].ndim - len(description.dims) not in (1, 2) for path, description in descriptions.items()):
        raise ValueError("Train metric arrays differ from their declared dimensions")
    return arrays, descriptions


def segment_paths(metadata: object) -> tuple[list[MetricPath], dict[MetricPath, MetricDescription]]:
    """The metric paths of one stored segment, in tensor order, and what it states about the described ones."""
    if not isinstance(metadata, list):
        raise ValueError("Invalid Train metric paths")
    paths = []
    descriptions = {}
    for entry in metadata:
        if isinstance(entry, dict):
            try:
                description = MetricDescription.from_record(entry)
            except (KeyError, TypeError, AttributeError) as error:
                raise ValueError("Invalid Train metric description") from error
            descriptions[description.path] = description
            entry = entry["path"]
        if not isinstance(entry, list) or not entry or any(not isinstance(key, str) for key in entry):
            raise ValueError("Invalid Train metric path")
        paths.append(tuple(cast(list[str], entry)))
    if paths != sorted(set(paths)) or any(
        previous == following[:len(previous)] for previous, following in zip(paths, paths[1:])
    ):
        raise ValueError("Train metric paths must name distinct, ordered leaves")
    return paths, descriptions


def metric_descriptions(store: ImmutableArtifactBlobProvider, history: MetricHistory) -> dict[MetricPath, MetricDescription]:
    """What the history states about each metric it describes, from its latest segment.

    A stored array's axes are the update, then the replica when the Train has more than one, then the declared dims.
    """
    if not history.chunks:
        return {}
    return _read_described_segment(store, history.chunks[-1][1])[1]


def metric_segments(store: ImmutableArtifactBlobProvider, history: MetricHistory) -> Iterator[MetricArrays]:
    layout = None
    for _, node in history.chunks:
        arrays = _read_segment(store, node)
        segment_layout = _metric_layout(arrays)
        if layout is not None and layout != segment_layout:
            raise ValueError("Train metric paths, dtypes or shapes changed between checkpoints")
        layout = segment_layout
        yield arrays


def metric_tree(values: Mapping[MetricPath, Any]) -> dict[str, Any]:
    tree: dict[str, Any] = {}
    for path, value in values.items():
        branch = tree
        for key in path[:-1]:
            branch = branch.setdefault(key, {})
        branch[path[-1]] = value
    return tree


def _json_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    return None if type(value) is float and not isfinite(value) else value


def summary_metrics(arrays: MetricArrays) -> dict[str, Any]:
    return metric_tree({path: _json_value(array[-1].tolist()) for path, array in arrays.items()})


def read_last_train_metrics(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, *, completed: int,
) -> tuple[dict[str, Any], tuple[ContentObjectRef, ContentObjectRef]]:
    node = _read_node(store, ref, completed)
    arrays, descriptions = _read_described_segment(store, node)
    shown = {path: array for path, array in arrays.items() if path not in descriptions or not descriptions[path].dims}
    return summary_metrics(shown), (ref, node.container)


def train_metric_artifact(ref: ContentObjectRef, replicas: tuple[str, ...]) -> ArtifactRef:
    return ArtifactRef(
        role="training_metrics", logical_name=TRAIN_METRIC_HISTORY_NAME,
        media_type=TRAIN_METRIC_HISTORY_MEDIA_TYPE, storage_backend="feedbax-cas",
        sha256=ref.sha256, size_bytes=ref.size_bytes, metadata={"replicas": replicas},
    )


def manifest_metric_history(manifest: TrainingRunManifest) -> tuple[ContentObjectRef, int] | None:
    records = [artifact for artifact in manifest.artifacts if artifact.role == "training_metrics"]
    if not records:
        return None
    (artifact,) = records
    replicas = artifact.metadata.get("replicas")
    if (
        artifact.media_type != TRAIN_METRIC_HISTORY_MEDIA_TYPE or artifact.logical_name != TRAIN_METRIC_HISTORY_NAME
        or artifact.storage_backend != "feedbax-cas" or artifact.uri is not None
        or artifact.sha256 is None or artifact.size_bytes is None
        or not isinstance(replicas, (list, tuple)) or not replicas
        or any(not isinstance(replica, str) or not replica for replica in replicas)
    ):
        raise ValueError("Train receipt has no supported metric history in the Store")
    return ContentObjectRef((artifact.sha256, artifact.size_bytes)), len(replicas)


def train_metric_product(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> Product:
    """The receipt's metrics output for the history whose last segment is ``ref``, stating its values' head."""
    return Product(name=TRAIN_METRIC_HISTORY_NAME, content=ContentRef(
        sha256=ref.sha256, size=ref.size_bytes, media_type=TRAIN_METRIC_HISTORY_MEDIA_TYPE,
    ), values_sha256=_read_node(store, ref, None).values_sha256)


def metric_product_prefix(product: Product) -> ContentObjectRef:
    if product.name != TRAIN_METRIC_HISTORY_NAME or product.descriptor is not None:
        raise ValueError("The exact Train receipt has no supported metric history")
    return metric_prefix(product.content)


def metric_prefix(content: ContentRef) -> ContentObjectRef:
    """The last segment of a saved metric history."""
    if content.media_type != TRAIN_METRIC_HISTORY_MEDIA_TYPE or content.tree:
        raise ValueError("The exact Train receipt has no supported metric history")
    ref = success_content_ref(content)
    assert isinstance(ref, ContentObjectRef)
    return ref


def train_metrics_ref(success: Success) -> ContentObjectRef:
    (product,) = success.products.get("metrics", ())
    return metric_product_prefix(product)


def finite_final_metric(value: Any, replicas: int, name: str) -> float:
    """Read one scalar per replica and reduce the run's measure to their mean."""
    values = (value,) if replicas == 1 else value
    if isinstance(values, (tuple, list)) and len(values) == replicas:
        try:
            if all(type(item) in (float, int) and isfinite(item) for item in values):
                return fsum(float(item) / replicas for item in values)
        except OverflowError:
            pass
    raise ValueError(f"The Train result has no finite scalar {name!r} for each replica.")


@dataclass(frozen=True)
class FinalMetrics:
    """The metrics of a Train's final update: called with a name, that metric's finite mean over the replicates."""

    metrics: Mapping[str, Any]
    replicates: int

    def __call__(self, name: str) -> float:
        return finite_final_metric(self.metrics.get(name), self.replicates, name)


def read_final_train_metrics(
    store: ImmutableArtifactBlobProvider, success: Success, request: RequestId,
) -> FinalMetrics:
    """Read finite metric scalars from the exact Train request's committed final update."""
    last = last_checkpoint(success)
    if success.request.id != request or last is None:
        raise ValueError("Metric condition requires the exact Train request and final checkpoint")
    metrics, _ = read_last_train_metrics(
        store, train_metrics_ref(success), completed=last.update,
    )
    decoded = read_effective_request(success, store.get_object)
    if not isinstance(decoded.spec, DocumentTrainingRequestSpec):
        raise ValueError("Metric condition requires a document Train request.")
    return FinalMetrics(metrics, decoded.spec.training_config.replicates)


class MetricUnavailable(ValueError):
    """A Train result has no finite value of the measure asked for."""


def final_metric_score(store: ImmutableArtifactBlobProvider, success: Success, request: RequestId, metric: str) -> float:
    """A Train result's final value of ``metric``, read from its receipt."""
    try:
        return read_final_train_metrics(store, success, request)(metric)
    except ValueError as error:
        raise MetricUnavailable(f"Train {request}: {error}") from error


def passes_final_metric_condition(
    store: ImmutableArtifactBlobProvider, success: Success, reference: ConditionalProduct,
) -> bool:
    return metric_condition_holds(reference.conditions, read_final_train_metrics(store, success, reference.request_id))


def _metric_arrays(metrics: Mapping[str, Any], replicas: int, path: MetricPath = ()) -> Iterator[tuple[MetricPath, np.ndarray]]:
    for key in sorted(metrics):
        value = metrics[key]
        branch = (*path, key)
        if isinstance(value, Mapping):
            yield from _metric_arrays(value, replicas, branch)
        else:
            array = np.asarray(value)
            if array.ndim < 2 or array.shape[1] != replicas:
                raise ValueError(f"Train metric {branch!r} lacks the declared replica axis")
            yield branch, array[:, 0] if replicas == 1 else array


NO_METRIC_VALUES = bytes(32).hex()
"""The head of a metric history before its first update."""


def chain_metric_values(head: str, arrays: MetricArrays) -> str:
    """``head`` continued over each update of ``arrays``, in order: ``h(n) = sha256(h(n-1) + record(n))``, where an
    update's record is the layout of the metrics (paths, dtypes, per-update shapes) and its values in path order. Two
    histories with equal values have equal heads wherever they were cut."""
    paths = sorted(arrays)
    layout = sha256(canonical_json_v2_bytes(
        [[list(path), arrays[path].dtype.str, list(arrays[path].shape[1:])] for path in paths],
    )).digest()
    rows = [np.ascontiguousarray(arrays[path]) for path in paths]
    digest = bytes.fromhex(head)
    for index in range(len(rows[0]) if rows else 0):
        update = sha256(digest)
        update.update(layout)
        for row in rows:
            update.update(row[index].tobytes())
        digest = update.digest()
    return digest.hex()


class MetricDelta:
    def __init__(
        self, *, start: int, previous: ContentObjectRef | None, inherited: MetricArrays,
        head: str | None, descriptions: tuple[MetricDescription, ...] = (),
    ) -> None:
        """``head`` is the values head of ``previous`` (``NO_METRIC_VALUES`` when there is none), or ``None`` when
        ``previous`` states no head: then no segment states one."""
        self.descriptions = {description.path: description for description in descriptions}
        self.previous = previous
        self.head = head
        self.start = self.completed = start
        self._layout = _metric_layout(inherited) if previous is not None else None
        self._blocks: list[MetricArrays] = []

    def write(self, start: int, end: int, metrics: Mapping[str, Any], *, replicas: int) -> MetricArrays:
        arrays = dict(_metric_arrays(metrics, replicas))
        if start != self.completed or end < start or any(len(array) != end - start for array in arrays.values()):
            raise ValueError("Train metric block differs from its committed update coordinates")
        if end > start:
            layout = _metric_layout(arrays)
            if self._layout is not None and self._layout != layout:
                raise ValueError("Train metric paths, dtypes or shapes changed between blocks")
            if not self._blocks:
                self._check_dimensions(arrays, leading=1 if replicas == 1 else 2)
            self._layout = layout
            self._blocks.append(arrays)
            self.completed = end
        return arrays

    def _check_dimensions(self, arrays: MetricArrays, *, leading: int) -> None:
        for path, array in arrays.items():
            description = self.descriptions.get(path)
            if description is None or not description.dims:
                continue
            shape = array.shape[leading:]
            if len(shape) != len(description.dims):
                raise ValueError(
                    f"{description.label} has {len(shape)} axes on each update but declares {len(description.dims)} "
                    f"dimensions ({', '.join(description.dims)})."
                )
            for dim, size in zip(description.dims, shape, strict=True):
                if dim in description.coords and len(description.coords[dim]) != size:
                    raise ValueError(
                        f"{description.label} has {size} values along {dim} but declares "
                        f"{len(description.coords[dim])} coordinates."
                    )

    def checkpoint(
        self, store: ImmutableArtifactBlobProvider, completed: int,
    ) -> tuple[ContentObjectRef | None, tuple[ContentObjectRef, ...]]:
        if self.completed != completed:
            raise ValueError("Train checkpoint clock differs from its recorded metric arrays")
        if self.completed == self.start:
            return self.previous, ()
        arrays = {path: np.concatenate([block[path] for block in self._blocks]) for path in self._blocks[0]}
        if self.head is not None:
            self.head = chain_metric_values(self.head, arrays)
        encoded = encode_array_container(
            {str(index): array for index, array in enumerate(arrays.values())},
            metadata=[
                self.descriptions[path].record() if path in self.descriptions else list(path) for path in self._blocks[0]
            ],
        )
        container = store.store_object(encoded.chunks)
        node = TrainMetricPrefix(
            start_exclusive=self.start, end_inclusive=completed, container=container,
            descriptor_sha256=encoded.descriptor_sha256, previous=self.previous, values_sha256=self.head,
        )
        ref = store.store_object(canonical_json_v2_bytes(node.model_dump(mode="json")))
        self.previous = ref
        self.start = completed
        self._blocks.clear()
        return ref, (ref, container)
