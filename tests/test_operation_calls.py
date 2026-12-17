"""Analyze operations on a Model with replicates: the count of an operation that returns a Dataset, and the mapped
call of one that returns a call."""

import json
from typing import Annotated

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import BaseModel

from feedbax.analysis.operations import DatasetCall, DatasetOutput, OperationDeclaration
from feedbax.contracts.effective_success import BoundMember
from feedbax.contracts.model_input import document_input_object, encode_document_input
from feedbax.contracts.operation import DatasetPort, JaxOperation, ModelPort
from feedbax.dataset import Dataset, Variable
from feedbax.host import memory
from feedbax.host import progress as host_progress
from feedbax.host.delivery import Delivery, delivering
from feedbax.host.model_archive import stage_model_archive
from feedbax.host.operation_runtime import run_operation
from feedbax.mapped_call import Admission, Along, MappedCall
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.plugins.declarations import DistributionSource
from feedbax.progress import track
from feedbax.runtime.graph import Graph
from tests.support.model_archive import delay_archive

_PORT = DatasetPort(schema_ids=("test.rows.v1",))
_SPREAD = 128
"""How many times a column is tiled in the call's temporary outer product, so that blocking frees memory."""


class _Settings(BaseModel):
    pass


def _weight(model: Graph):
    return np.asarray(model.nodes["readout"].layer.weight)


def _rows(kernel) -> Dataset:
    return Dataset.from_arrays({"kernel": Variable(np.asarray(kernel), ("output", "hidden"))}, schema_id="test.rows.v1")


def _each_row(
    model: Annotated[Graph, ModelPort(kind="model", label="Model")], params: _Settings,
) -> Annotated[Dataset, DatasetOutput("rows", _PORT, label="Rows")]:
    return _rows(np.stack([column * 2 for column in track(_weight(model).T)], axis=1))


def _doubled(element):
    row = element["row"]
    spread = jnp.tile(row, _SPREAD)
    return {"kernel": row * 2, "peak": jnp.max(jnp.sin(jnp.outer(spread, spread)))}


def _mapped_rows(
    model: Annotated[Graph, ModelPort(kind="model", label="Model")], params: _Settings,
) -> Annotated[DatasetCall, DatasetOutput("rows", _PORT, label="Rows")]:
    call = MappedCall(
        fn=_doubled, inputs={"row": Along(_weight(model).T, ("hidden",))}, dimensions=("hidden",), blocking=("hidden",),
    )
    return DatasetCall(call, lambda outputs, _: _rows(outputs["kernel"].T))


def _closing_rows(
    model: Annotated[Graph, ModelPort(kind="model", label="Model")], params: _Settings,
) -> Annotated[DatasetCall, DatasetOutput("rows", _PORT, label="Rows")]:
    weight = jnp.asarray(_weight(model))
    call = MappedCall(
        fn=lambda element: {"kernel": weight[element["index"]] * 2},
        inputs={"index": Along(np.arange(len(weight)), ("output",))}, dimensions=("output",),
    )
    return DatasetCall(call, lambda outputs, _: _rows(outputs["kernel"]))


@pytest.fixture(scope="module")
def replicated(tmp_path_factory):
    model, registry, first, second, raw, _ = delay_archive(tmp_path_factory.mktemp("rows-archive"), x64=True)
    for function, key in ((_each_row, "each"), (_mapped_rows, "mapped"), (_closing_rows, "closing")):
        registry.operations.register_declaration(
            function, OperationDeclaration(
                settings_model=_Settings, numerical=JaxOperation(backend="cpu", floating_point_bits=64),
            ), key=f"test.{key}", source=DistributionSource("test", "test", "1"),
        )
    store = ImmutableArtifactBlobProvider(tmp_path_factory.mktemp("rows-store"))
    with jax.enable_x64(True), stage_model_archive(raw, model, store, components=registry.components) as imported:
        content, reference = encode_document_input(imported)
        store.store_object(reference, expected=document_input_object(content))
    return registry, store, {"model": (BoundMember(key="model", content=content),)}, (_weight(first), _weight(second))


def _run(replicated, key, admission=None):
    registry, store, bindings, _ = replicated
    with jax.enable_x64(True):
        return next(iter(run_operation(
            registry.operations.resolve(f"test.{key}"), _Settings(), bindings, {}, registry=registry, artifacts=store,
            admission=admission,
        ).values()))


@pytest.fixture
def delivery(tmp_path):
    log = tmp_path / "events"
    log.touch()
    found = Delivery(
        job_id="job", input=tmp_path / "input", event_log=log, stop_file=tmp_path / "stop", scratch=tmp_path,
        log=tmp_path / "log", frame=tmp_path / "frame.json",
    )
    with delivering(found):
        yield found


def _events(delivery, kind):
    return [event["data"] for line in delivery.event_log.read_text().splitlines()
            if (event := json.loads(line))["kind"] == kind]


@pytest.fixture
def blocks(monkeypatch):
    """The elements per block of each call an Admission runs."""
    seen = []
    original = Admission.run

    def run(self, prepared, **options):
        ran = original(self, prepared, **options)
        seen.append(dict(ran.block))
        return ran

    monkeypatch.setattr(Admission, "run", run)
    return seen


def test_an_operation_returning_a_dataset_counts_its_replicates_and_the_loop_it_tracks(replicated, delivery, monkeypatch):
    monkeypatch.setattr(host_progress, "INTERVAL", 0.0)
    result = _run(replicated, "each")
    rows = replicated[3][0].shape[1]
    np.testing.assert_array_equal(result.data("kernel"), np.stack(replicated[3]) * 2)
    reports = _events(delivery, "progress")
    assert {(report["total"], report["completed"]) for report in reports} == {(2, 0), (2, 1), (2, 2)}
    assert {round(report["fraction"] * 2 * rows) for report in reports} == set(range(2 * rows + 1))


def test_an_operation_returning_a_call_runs_every_replicate_in_one_call_and_equals_its_per_replicate_form(
    replicated, delivery, blocks, monkeypatch,
):
    monkeypatch.setattr(memory, "claim", lambda need, least, **_: memory.Grant(need))
    columns = replicated[3][0].shape[1]
    mapped = _run(replicated, "mapped", Admission())
    assert blocks == [{"replicate": 2, "hidden": columns}]
    assert mapped.data("kernel").tobytes() == _run(replicated, "each").data("kernel").tobytes()
    (used,) = _events(delivery, "memory_use")
    assert used["predicted"] > 0


def test_an_operation_returning_a_call_is_blocked_under_a_small_grant(replicated, blocks, monkeypatch):
    monkeypatch.setattr(memory, "claim", lambda need, least, **_: memory.Grant(least))
    columns = replicated[3][0].shape[1]
    blocked = _run(replicated, "mapped", Admission())
    assert blocks[-1] == {"replicate": 2, "hidden": 2} and columns > 2
    assert blocked.data("kernel").tobytes() == _run(replicated, "each").data("kernel").tobytes()


def test_a_call_that_closes_over_its_replicates_model_is_refused(replicated):
    with pytest.raises(ValueError, match="closes over its arrays"):
        _run(replicated, "closing")
