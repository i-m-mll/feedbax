"""Built-in finite-horizon linear-quadratic Gaussian synthesis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_values import Problem, ProblemCode
from feedbax.contracts.operation import JaxOperation
from feedbax.synthesis.linear_methods import ObserverGains, linear_synthesis_method
from feedbax.synthesis.linear_quadratic import feedback_gains, predictor_gains

if TYPE_CHECKING:
    from feedbax.linear import LinearProblem


class LqgSettings(StrictModel):
    """The Model, Task and Objective supply the LQG problem."""


@linear_synthesis_method(
    settings=LqgSettings, gains=ObserverGains, label="Linear-quadratic Gaussian",
    numerical=JaxOperation(backend="cpu", floating_point_bits=64),
)
def lqg(problem: LinearProblem, settings: LqgSettings) -> ObserverGains | tuple[Problem, ...]:
    """Synthesize the regulator and the predictor for declared additive noise."""
    A, B, H, D = map(np.asarray, (problem.A, problem.B, problem.H, problem.D))
    states, measurements = A.shape[-1], H.shape[-2]
    process = np.zeros((problem.steps, states, states), dtype=A.dtype)
    measurement = np.zeros((problem.steps, measurements, measurements), dtype=A.dtype)
    cross = np.zeros((problem.steps, states, measurements), dtype=A.dtype)
    for address, channel in problem.inputs.items():
        if channel.kind != "noise":
            continue
        if any(value is not None and np.any(value) for value in (channel.B_x, channel.B_u, channel.D_x, channel.D_u)):
            return (Problem(
                code=ProblemCode.STRUCTURE, path=("inputs", address),
                reason="Linear-quadratic Gaussian synthesis requires additive noise.",
            ),)
        b, d, covariance = map(np.asarray, (channel.B, channel.D, channel.covariance))
        process += b @ covariance @ np.swapaxes(b, -2, -1)
        measurement += d @ covariance @ np.swapaxes(d, -2, -1)
        cross += b @ covariance @ np.swapaxes(d, -2, -1)
    try:
        feedback = feedback_gains(A, B, problem.cost)
        predictor = predictor_gains(A, H, process, measurement, cross)
    except np.linalg.LinAlgError as error:
        return (Problem(
            code=ProblemCode.STRUCTURE, path=("objective",),
            reason=f"The Objective and noise do not define usable regulator and predictor gains: {error}",
        ),)
    observer_output = H - D @ feedback if np.any(D) else H
    return ObserverGains(A, B, observer_output, predictor, feedback, problem.X, problem.Y, problem.x0[:, None])
