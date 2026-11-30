"""A Train method whose settings hold a number sequence inside a nested setting, which tests install as a plugin.

It reports a ``spread`` it does not declare, which Studio states as a Problem and does not chart.
"""

from typing import Annotated

import jax.numpy as jnp
from pydantic import Field

from feedbax.contracts.base import StrictModel
from feedbax.training.methods import Metric, TrainingState, training_method


class PriceSettings(StrictModel):
    knots: list[Annotated[float, Field(gt=0.0)]] = Field(min_length=2, title="Knots")


class SequenceSettings(StrictModel):
    prices: PriceSettings = Field(title="Prices")


def _start(_settings: SequenceSettings, graph, _key):
    return TrainingState(graph, None)


@training_method(
    settings=SequenceSettings, init=_start, label="Sequence prices", metrics=(Metric("price", "Price"),),
)
def priced(state, context):
    knots = jnp.asarray(context.settings.prices.knots)
    return state, {"price": knots.mean(), "spread": knots.max() - knots.min()}
