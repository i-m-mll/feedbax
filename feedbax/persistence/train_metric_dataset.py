"""Read a Train's saved metrics as a dataset, one metric and one range of updates at a time."""

from __future__ import annotations

from collections.abc import Iterator
from bisect import bisect_right
from contextlib import ExitStack, contextmanager

import numpy as np

from feedbax.contracts.dataset import REPLICATE_DIM, DatasetDescriptor
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.rollout_dataset import UPDATE
from feedbax.dataset import Dataset, semantic_dtype
from feedbax.persistence.array_container import ArrayContainerReader, open_array_container
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.train_metrics import metric_prefix, read_metric_prefix, segment_paths
from feedbax.training.methods import TRAIN_METRICS_SCHEMA, metric_dataset_port, metric_variable


@contextmanager
def open_metric_dataset(store: ImmutableArtifactBlobProvider, content: ContentRef) -> Iterator[Dataset]:
    """The described metrics of a Train's saved metric history, read lazily from its chained segments.

    Opening reads each segment's descriptor; reading a variable reads that metric's tensor from only the segments that
    hold the selected updates. Metrics the method did not describe are left out.
    """
    history = read_metric_prefix(store, metric_prefix(content))
    if not history.chunks:
        raise ValueError("The Train saved no metrics")
    with ExitStack() as stack:
        segments: list[tuple[int, int, ArrayContainerReader]] = []
        for _, node in history.chunks:
            path = stack.enter_context(store.open_owned_object(node.container))
            reader = stack.enter_context(
                open_array_container(path, expected_descriptor_sha256=node.descriptor_sha256),
            )
            segments.append((node.start_exclusive, node.end_inclusive, reader))
        paths, descriptions = segment_paths(segments[-1][2].descriptor.metadata)
        tensors = {metric_variable(path): str(index) for index, path in enumerate(paths) if path in descriptions}
        for _, _, reader in segments:
            if segment_paths(reader.descriptor.metadata)[0] != paths:
                raise ValueError("Train metric paths changed between checkpoints")
        last = segments[-1][2].descriptor.tensors
        described = [descriptions[path] for path in paths if path in descriptions]
        replicated = {
            metric_variable(item.path): len(last[tensors[metric_variable(item.path)]].shape) - len(item.dims) == 2
            for item in described
        }
        replicas = next(
            (last[tensors[name]].shape[1] for name, has in replicated.items() if has), 1,
        )
        port = metric_dataset_port(described, tuple(map(str, range(replicas))))
        sizes = {UPDATE: segments[-1][1] - segments[0][0], REPLICATE_DIM: replicas}
        variables = {}
        for item in described:
            name = metric_variable(item.path)
            record = last[tensors[name]]
            sizes.update(zip(item.dims, record.shape[-len(item.dims):] if item.dims else (), strict=True))
            variables[name] = port.variables[name].model_copy(
                update={"dtype": semantic_dtype(np.dtype(record.dtype))},
            )
        descriptor = DatasetDescriptor(
            dimensions=sizes, variables=variables, coords=port.coordinates, schema_id=TRAIN_METRICS_SCHEMA,
        )
        starts = [start - segments[0][0] for start, _, _ in segments]
        coordinates = {UPDATE: np.arange(segments[0][0] + 1, segments[-1][1] + 1, dtype=np.int64)}
        for item in described:
            for dim in item.dims:
                if port.coordinates[dim].inline_values is None:
                    values = item.coords.get(dim)
                    coordinates[dim] = np.arange(sizes[dim]) if values is None else np.asarray(values, dtype=np.float64)

        def segment_tensor(name: str, segment: int) -> np.ndarray:
            array = segments[segment][2].read_tensor(tensors[name])
            return array if replicated[name] else array[:, np.newaxis]

        def load(name: str, index: tuple) -> np.ndarray:
            if name in coordinates:
                return np.asarray(coordinates[name][index])
            positions = range(sizes[UPDATE])[index[0] if index else slice(None)]
            chosen = [positions] if isinstance(positions, int) else list(positions)
            owners = [bisect_right(starts, position) - 1 for position in chosen]
            arrays = {segment: segment_tensor(name, segment) for segment in set(owners)}
            rest = tuple(index[1:])
            if isinstance(positions, int):
                return np.asarray(arrays[owners[0]][positions - starts[owners[0]]][rest])
            record = last[tensors[name]]
            rows = [arrays[owner][position - starts[owner]] for position, owner in zip(chosen, owners, strict=True)]
            stacked = np.stack(rows) if rows else np.empty(
                (0, *descriptor.shape(name)[1:]), dtype=np.dtype(record.dtype),
            )
            return stacked[(slice(None), *rest)]

        yield Dataset.bind(
            descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
            load_tensor=load,
        )
