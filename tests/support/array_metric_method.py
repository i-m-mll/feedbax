"""A supervised Train method that also reports a per-update record by level band, step and channel.

Tests install it as a plugin; ``record: false`` runs the same update without the record.
"""

from math import prod

import jax.numpy as jnp
from pydantic import Field

from feedbax.builtins.training import StandardTrainingSettings, _init_supervised, supervised_gradient
from feedbax.training.methods import ArrayMetric, Metric, TermMetric, TrainingState, training_method

STEPS = 100
CHANNELS = ("x", "y", "z")


class RecordSettings(StandardTrainingSettings):
    bands: list[str] = Field(min_length=1, title="Level bands")
    record: bool = Field(default=True, title="Record")


def _start(settings, model, key) -> TrainingState:
    return _init_supervised(settings, model, key)


@training_method(
    settings=RecordSettings, init=_start, label="Recorded supervised gradient",
    metrics=(
        Metric("train_loss", "Train loss"), TermMetric("loss_terms", "Loss"), Metric("grad_norm", "Gradient norm"),
        ArrayMetric(
            "push_energy", "Push energy", dims=("level_band", "time", "channel"), units="J",
            coords=lambda settings: {"level_band": settings.bands, "channel": CHANNELS},
        ),
    ),
)
def recorded(state, ctx):
    state, metrics = supervised_gradient(state, ctx)
    metrics = {key: value for key, value in metrics.items() if key != "loss_term_coverage"}
    if ctx.settings.record:
        shape = (len(ctx.settings.bands), STEPS, len(CHANNELS))
        metrics["push_energy"] = metrics["train_loss"] * jnp.arange(1, 1 + prod(shape)).reshape(shape)
    return state, metrics
