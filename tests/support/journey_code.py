"""The journey project's own code, installed as a plugin: an Analyze operation, which reads a file of its package that
`edit code` rewrites without changing what the operation makes; and a Train method and a Synthesize method that read
a summary an Analyze makes."""

from pathlib import Path
from typing import Annotated

import numpy as np

from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.builtins.summary_operations import _SUMMARY, _SUMMARY_INPUT, SummaryParameters, _summary_port, summarize
from feedbax.builtins.synthesis import ConstantParametersSettings, constant_parameters
from feedbax.builtins.training import StandardTrainingSettings, _init_supervised, supervised_gradient
from feedbax.contracts.operation import DatasetPort, JaxOperation
from feedbax.dataset import Dataset
from feedbax.synthesis import synthesis_method
from feedbax.training.methods import Metric, training_method

SUMMARIES = DatasetPort(schema_ids=_SUMMARY.schema_ids)


@operation(settings=SummaryParameters, label="Probe")
def probe(
    dataset: Annotated[Dataset, _SUMMARY_INPUT],
    params: SummaryParameters,
) -> Annotated[Dataset, DatasetOutput("summary", _SUMMARY, label="Summary", carries="dataset", resolve=_summary_port)]:
    Path(__file__).with_name("edition.txt").read_text()
    return summarize(dataset, params)


@training_method(
    settings=StandardTrainingSettings, init=_init_supervised, label="Summary read",
    metrics=(Metric("train_loss", "Train loss"),), inputs={"summary": SUMMARIES},
)
def summary_read(state, ctx):
    """The supervised gradient update, after reading the summary it is given."""
    assert np.isfinite(np.asarray(ctx.datasets["summary"].data("mean"))).all()
    return supervised_gradient(state, ctx)


@synthesis_method(
    settings=ConstantParametersSettings, numerical=JaxOperation(backend="cpu", floating_point_bits=64),
    inputs={"summary": SUMMARIES},
)
def summary_synthesized(problem, settings):
    """Constant parameters, after reading the summary it is given."""
    assert np.isfinite(np.asarray(problem.datasets["summary"].data("mean"))).all()
    return constant_parameters(problem, settings)
