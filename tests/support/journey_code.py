"""The journey project's own code: one Analyze operation, installed as a plugin, which reads a file of its package
that `edit code` rewrites without changing what the operation makes."""

from pathlib import Path
from typing import Annotated

from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.builtins.summary_operations import _SUMMARY, _SUMMARY_INPUT, SummaryParameters, _summary_port, summarize
from feedbax.dataset import Dataset


@operation(settings=SummaryParameters, label="Probe")
def probe(
    dataset: Annotated[Dataset, _SUMMARY_INPUT],
    params: SummaryParameters,
) -> Annotated[Dataset, DatasetOutput("summary", _SUMMARY, label="Summary", carries="dataset", resolve=_summary_port)]:
    Path(__file__).with_name("edition.txt").read_text()
    return summarize(dataset, params)
