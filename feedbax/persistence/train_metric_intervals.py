"""Reduce one persisted Train metric segment at a time for the Studio chart."""

from __future__ import annotations

from typing import TypedDict

import numpy as np

from feedbax.contracts.jobs import MAX_TRAIN_METRIC_INTERVALS
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.train_metrics import MetricHistory, MetricPath, metric_segments
from feedbax.training.methods import MetricLabels, labelled_metrics


class TrainMetricIntervalSeries(TypedDict):
    path: MetricPath
    label: str
    mean: np.ndarray
    min: np.ndarray
    max: np.ndarray
    final: np.ndarray | np.generic


class TrainMetricIntervalHistory(TypedDict):
    job_id: str
    attempt_start: int
    start_exclusive: int
    ends: list[int]
    metrics: list[TrainMetricIntervalSeries]


def _mean(values: np.ndarray, starts: np.ndarray, count: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = np.add.reduceat(values, starts, axis=0, dtype=np.float64) / count
    # The mathematical mean is finite even when the float64 sum overflows.
    for interval, *element in np.argwhere(~np.isfinite(mean) & (count != 0)):
        end = starts[interval + 1] if interval + 1 < starts.size else len(values)
        data = values[(slice(starts[interval], end), *element)]
        scale = np.max(np.abs(data))
        coordinate = (interval, *element)
        mean[coordinate] = np.clip(np.sum(data / scale) / count[coordinate], -1, 1) * scale
    return mean


def _reduce(array: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if array.dtype.kind == "f":
        valid = np.isfinite(array)
        count = np.add.reduceat(valid, starts, axis=0, dtype=np.intp)
        mean = _mean(np.where(valid, array, 0), starts, count).astype(array.dtype)
        low = np.minimum.reduceat(np.where(valid, array, np.inf), starts, axis=0)
        high = np.maximum.reduceat(np.where(valid, array, -np.inf), starts, axis=0)
        return mean, np.where(count, low, np.nan), np.where(count, high, np.nan)
    count = lengths.reshape((-1,) + (1,) * (array.ndim - 1))
    return (
        _mean(array, starts, np.broadcast_to(count, (len(starts), *array.shape[1:]))),
        np.minimum.reduceat(array, starts, axis=0),
        np.maximum.reduceat(array, starts, axis=0),
    )


def metric_interval_history(
    store: ImmutableArtifactBlobProvider, history: MetricHistory, *,
    job_id: str, attempt_start: int, intervals: int, labels: MetricLabels,
) -> TrainMetricIntervalHistory:
    """The declared metrics of ``history`` in ``intervals`` intervals, labelled and in the order Studio shows them, for
    the attempt ``job_id``, which started from update ``attempt_start``."""
    if not 1 <= intervals <= MAX_TRAIN_METRIC_INTERVALS:
        raise ValueError("Train metric interval resolution is out of range")
    if not history.chunks:
        raise ValueError("Train metric history has no completed updates")
    origin = history.chunks[0][1].start_exclusive
    total = history.chunks[-1][1].end_inclusive - origin
    width = (total + intervals - 1) // intervals
    shown = {path for path, _ in labels}
    ends = []
    series: dict[MetricPath, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    final: dict[MetricPath, np.ndarray | np.generic] = {}
    for (_, node), arrays in zip(history.chunks, metric_segments(store, history), strict=True):
        count = node.end_inclusive - node.start_exclusive
        n_intervals = max(1, count // width)
        length, extra = divmod(count, n_intervals)
        lengths = length + (np.arange(n_intervals) < extra)
        cuts = np.cumsum(lengths)
        starts = cuts - lengths
        ends.extend((node.start_exclusive + cuts).tolist())
        for path, array in arrays.items():
            if path not in shown:
                continue
            # Boolean diagnostics are stored exactly. Their plotted magnitudes are 0 and 1.
            if array.dtype.kind == "b":
                array = array.astype(np.uint8)
            series.setdefault(path, []).append(_reduce(array, starts, lengths))
            final[path] = array[-1]
    metrics: list[TrainMetricIntervalSeries] = []
    for path, label, reductions in labelled_metrics(labels, series):
        mean, low, high = (np.concatenate(values) for values in zip(*reductions, strict=True))
        metrics.append({"path": path, "label": label, "mean": mean, "min": low, "max": high, "final": final[path]})
    return {"job_id": job_id, "attempt_start": attempt_start, "start_exclusive": origin, "ends": ends, "metrics": metrics}
