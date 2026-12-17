"""A Train method that reads a scalar budget from an upstream Analyze product, and the steps that make one.

A Synthesize writes a diagnostic; the ``budget`` operation scales it to one number, as a calibration does; the
``budgeted`` method trains as the supervised gradient does and reports the budget it read.
"""

from dataclasses import replace
from typing import Annotated

import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel

from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.builtins.synthesis import ConstantParametersSettings, constant_parameters
from feedbax.builtins.training import StandardTrainingSettings, _init_supervised, supervised_gradient
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, JaxOperation
from feedbax.dataset import Dataset, Variable
from feedbax.synthesis import synthesis_method
from feedbax.training.methods import Metric, training_method

DIAGNOSTIC = DatasetPort(
    schema_ids=("test.diagnostic.v1",),
    variables={"level": FieldDescriptor(dims=(), label="Level", dtype="float")},
)
BUDGET = DatasetPort(
    schema_ids=("test.budget.v1",),
    variables={"top_budget": FieldDescriptor(dims=(), label="Top budget", dtype="float")},
)


@synthesis_method(
    settings=ConstantParametersSettings, numerical=JaxOperation(backend="cpu", floating_point_bits=64),
    outputs={"diagnostic": DIAGNOSTIC},
)
def with_diagnostic(problem, settings):
    """Constant parameters, and a diagnostic level of one."""
    level = Dataset.from_arrays({"level": Variable(np.asarray(1.0), ())}, schema_id=DIAGNOSTIC.schema_ids[0])
    return replace(constant_parameters(problem, settings), datasets={"diagnostic": level})


class BudgetSettings(BaseModel):
    scale: float = 1.0


@operation(settings=BudgetSettings, label="Budget")
def budget(
    source: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Source", **DIAGNOSTIC.model_dump())], params: BudgetSettings,
) -> Annotated[Dataset, DatasetOutput("budget", BUDGET, label="Budget")]:
    """The diagnostic level times ``scale``."""
    value = params.scale * np.asarray(source.data("level"))
    return Dataset.from_arrays({"top_budget": Variable(value, ())}, schema_id=BUDGET.schema_ids[0])


@training_method(
    settings=StandardTrainingSettings, init=_init_supervised, label="Budgeted gradient",
    metrics=(Metric("train_loss", "Train loss"), Metric("budget", "Budget", ranked=False)),
    inputs={"budget": BUDGET},
)
def budgeted(state, ctx):
    """The supervised gradient update, reporting the budget it read."""
    state, metrics = supervised_gradient(state, ctx)
    read = jnp.asarray(np.asarray(ctx.datasets["budget"].data("top_budget")), dtype=metrics["train_loss"].dtype)
    return state, {"train_loss": metrics["train_loss"], "budget": read}


class ReplaySettings(BaseModel):
    scale: float = 1.0


@operation(settings=ReplaySettings, label="Replay")
def replay(
    budget: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Budget", **BUDGET.model_dump())], params: ReplaySettings,
) -> Annotated[Dataset, DatasetOutput("budget", BUDGET, label="Replayed budget")]:
    """The budget times ``scale``, as an adversary replayed at the budget and setting its network trained with."""
    value = params.scale * np.asarray(budget.data("top_budget"))
    return Dataset.from_arrays({"top_budget": Variable(value, ())}, schema_id=BUDGET.schema_ids[0])
