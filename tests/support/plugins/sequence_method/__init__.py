"""A Train method whose settings hold a number sequence inside a nested setting, which tests install as a plugin."""

from typing import Annotated

from pydantic import Field

from feedbax.contracts.base import StrictModel
from feedbax.training.methods import TrainingState, training_method


class PriceSettings(StrictModel):
    knots: list[Annotated[float, Field(gt=0.0)]] = Field(min_length=2, title="Knots")


class SequenceSettings(StrictModel):
    prices: PriceSettings = Field(title="Prices")


def _start(_settings: SequenceSettings, graph, _key):
    return TrainingState(graph, None)


@training_method(settings=SequenceSettings, init=_start, label="Sequence prices")
def priced(state, _context):
    return state, {}
