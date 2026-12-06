"""An operation that drives a Model input its Task leaves alone, as an adversary drives a push."""

from typing import Annotated

import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel

from feedbax.analysis.operation_inputs import SampledTask
from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort, JaxOperation, ModelPort, TaskPort
from feedbax.dataset import Dataset, Variable
from feedbax.execution.trial_resolution import PreparedTrialExecution
from feedbax.runtime.graph import Graph

_DIMS = ("trial", "step", "axis")
POSITIONS = DatasetPort(
    schema_ids=("test.driven-positions.v1",),
    variables={
        "driven": FieldDescriptor(dims=_DIMS, dtype="float", label="Driven"),
        "defaulted": FieldDescriptor(dims=_DIMS, dtype="float", label="Defaulted"),
    },
)


class DrivenSettings(BaseModel):
    port: str = "target_pos"
    value: float = 0.05


@operation(
    settings=DrivenSettings, label="Driven rollout", numerical=JaxOperation(backend="cpu", floating_point_bits=32),
    driven_inputs=lambda settings: (settings.port,),
)
def driven_rollout(
    model: Annotated[Graph, ModelPort(label="Model")],
    task: Annotated[SampledTask[PreparedTrialExecution], TaskPort(label="Task")],
    params: DrivenSettings,
) -> Annotated[Dataset, DatasetOutput(
    "positions", POSITIONS, label="Positions", carries="task", member_dimension="trial",
)]:
    """The point mass's position over each trial, with the driven input held at ``value`` and at its default."""
    execution = task.prepared.execution
    plant = model.nodes["plant"].state_index
    shape = (len(task.ids), execution.task.n_steps, *model.input_shapes[params.port])

    def positions(overrides):
        _, history = execution.rollout_batch(
            model, task.trials, task.keys, input_overrides=overrides,
            capture_state=lambda state, _: {"position": state.get(plant).effector.pos},
        )
        assert history is not None
        return Variable(np.asarray(history["position"]), _DIMS)

    return Dataset.from_arrays({
        "driven": positions({params.port: jnp.full(shape, params.value)}),
        "defaulted": positions(None),
    }, schema_id=POSITIONS.schema_ids[0])
