"""A Train's saved metrics read as a dataset: one metric and one range of updates at a time."""

import numpy as np

from feedbax.persistence.array_container import ArrayContainerReader
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.train_metric_dataset import open_metric_dataset
from feedbax.persistence.train_metrics import NO_METRIC_VALUES, MetricDelta, train_metric_product
from feedbax.training.methods import MetricDescription

_SEGMENTS = 20
_PER_SEGMENT = 5
_REPLICAS = 2
_DESCRIPTIONS = (
    MetricDescription(("energy",), "Energy", units="J", dims=("band",), coords={"band": ("low", "high")}),
    MetricDescription(("grad_norm",), "Gradient norm"),
    MetricDescription(("train_loss",), "Train loss"),
)


def _history(store, replicas):
    """Each metric's value at update u, replica r is u + r/10 (energy: times its band's 1, 2)."""
    delta = MetricDelta(start=0, previous=None, inherited={}, head=NO_METRIC_VALUES, descriptions=_DESCRIPTIONS)
    ref = None
    for segment in range(_SEGMENTS):
        start, end = segment * _PER_SEGMENT, (segment + 1) * _PER_SEGMENT
        value = np.arange(start + 1, end + 1)[:, None] + np.arange(replicas)[None, :] / 10
        delta.write(start, end, {
            "energy": value[..., None] * np.asarray([1.0, 2.0]),
            "grad_norm": value, "train_loss": value, "unrecorded": value,
        }, replicas=replicas)
        ref, _ = delta.checkpoint(store, end)
    return train_metric_product(store, ref).content


def test_reading_one_metric_of_a_long_run_reads_only_that_metric_and_only_the_updates_asked_for(tmp_path, monkeypatch):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    product = _history(store, _REPLICAS)
    reads = []
    original = ArrayContainerReader.read_tensor
    monkeypatch.setattr(ArrayContainerReader, "read_tensor", lambda self, name: reads.append(name) or original(self, name))
    with open_metric_dataset(store, product) as data:
        assert set(data.descriptor.variables) == {"energy", "grad_norm", "train_loss"}
        assert data.descriptor.variables["energy"].dims == ("update", "replicate", "band")
        assert data.descriptor.variables["energy"].units == "J"
        assert not reads

        loss = data.data("train_loss")
        assert loss.shape == (_SEGMENTS * _PER_SEGMENT, _REPLICAS)
        assert np.allclose(loss[:, 1], np.arange(1, _SEGMENTS * _PER_SEGMENT + 1) + 0.1)
        assert np.array_equal(data.data("update"), np.arange(1, _SEGMENTS * _PER_SEGMENT + 1))
        assert len(reads) == _SEGMENTS and len(set(reads)) == 1

        reads.clear()
        tail = data.data("energy", (slice(-3, None),))
        assert np.allclose(tail[:, 0, 1], 2 * np.arange(_SEGMENTS * _PER_SEGMENT - 2, _SEGMENTS * _PER_SEGMENT + 1))
        assert len(reads) == 1
        reads.clear()
        assert np.isclose(float(data.data("grad_norm", (7, 0))), 8.0)
        assert len(reads) == 1


def test_a_single_replica_run_still_has_a_replicate_dimension(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    with open_metric_dataset(store, _history(store, 1)) as data:
        assert data.data("train_loss").shape == (_SEGMENTS * _PER_SEGMENT, 1)
        assert data.data("energy", (0,)).shape == (1, 2)
