"""A training method and an operation that drive a Model input their Task leaves alone, as an adversary drives a push,
and an operation that drives nothing."""

from typing import Annotated

import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel

from feedbax.analysis.operation_inputs import SampledTask
from feedbax.builtins.training import StandardTrainingSettings, _init_supervised, supervised_gradient
from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort, JaxOperation, ModelPort, TaskPort
from feedbax.dataset import Dataset, Variable
from feedbax.execution.trial_resolution import PreparedTrialExecution
from feedbax.runtime.graph import Graph
from feedbax.training.methods import Metric, training_method

_DIMS = ("trial", "step", "axis")
POSITIONS = DatasetPort(
    schema_ids=("test.driven-positions.v1",),
    variables={
        "driven": FieldDescriptor(dims=_DIMS, dtype="float", label="Driven"),
        "defaulted": FieldDescriptor(dims=_DIMS, dtype="float", label="Defaulted"),
    },
)


PLAIN_POSITIONS = DatasetPort(
    schema_ids=("test.plain-positions.v1",),
    variables={"positions": FieldDescriptor(dims=_DIMS, dtype="float", label="Positions")},
)


@training_method(
    settings=StandardTrainingSettings, init=_init_supervised, label="Driving gradient",
    metrics=(Metric("train_loss", "Train loss"),), driven_inputs=("target_pos",),
)
def driving_gradient(state, ctx):
    """The supervised gradient update, with the target input driven by the method rather than the Task."""
    state, metrics = supervised_gradient(state, ctx)
    return state, {"train_loss": metrics["train_loss"]}


class DrivenSettings(BaseModel):
    port: str = "target_pos"
    value: float = 0.05


def _positions(model, task, overrides=None):
    execution = task.prepared.execution
    plant = model.nodes["plant"].state_index
    _, history = execution.rollout_batch(
        model, task.trials, task.keys, input_overrides=overrides,
        capture_state=lambda state, _: {"position": state.get(plant).effector.pos},
    )
    assert history is not None
    return Variable(np.asarray(history["position"]), _DIMS)


@operation(
    settings=DrivenSettings, label="Driven rollout", numerical=JaxOperation(backend="cpu", floating_point_bits=32),
    driven_inputs=lambda settings: (settings.port,),
)
def driven_rollout(
    model: Annotated[Graph, ModelPort(kind="model", label="Model")],
    task: Annotated[SampledTask[PreparedTrialExecution], TaskPort(kind="task", label="Task")],
    params: DrivenSettings,
) -> Annotated[Dataset, DatasetOutput(
    "positions", POSITIONS, label="Positions", carries="task", member_dimension="trial",
)]:
    """The point mass's position over each trial, with the driven input held at ``value`` and at its default."""
    shape = (len(task.ids), task.prepared.execution.task.n_steps, *model.input_shapes[params.port])
    return Dataset.from_arrays({
        "driven": _positions(model, task, {params.port: jnp.full(shape, params.value)}),
        "defaulted": _positions(model, task),
    }, schema_id=POSITIONS.schema_ids[0])


class PlainSettings(BaseModel):
    pass


@operation(settings=PlainSettings, label="Plain rollout", numerical=JaxOperation(backend="cpu", floating_point_bits=32))
def plain_rollout(
    model: Annotated[Graph, ModelPort(kind="model", label="Model")],
    task: Annotated[SampledTask[PreparedTrialExecution], TaskPort(kind="task", label="Task")],
    params: PlainSettings,
) -> Annotated[Dataset, DatasetOutput(
    "positions", PLAIN_POSITIONS, label="Positions", carries="task", member_dimension="trial",
)]:
    """The point mass's position over each trial; the operation drives no Model input."""
    return Dataset.from_arrays({"positions": _positions(model, task)}, schema_id=PLAIN_POSITIONS.schema_ids[0])


@operation(settings=PlainSettings, label="Plain rollout in 64 bits", numerical=JaxOperation(backend="cpu", floating_point_bits=64))
def plain_rollout_64(
    model: Annotated[Graph, ModelPort(kind="model", label="Model")],
    task: Annotated[SampledTask[PreparedTrialExecution], TaskPort(kind="task", label="Task")],
    params: PlainSettings,
) -> Annotated[Dataset, DatasetOutput(
    "positions", PLAIN_POSITIONS, label="Positions", carries="task", member_dimension="trial",
)]:
    """The point mass's position over each trial, computed in 64 bits."""
    return Dataset.from_arrays({"positions": _positions(model, task)}, schema_id=PLAIN_POSITIONS.schema_ids[0])
