"""Finite-horizon gains for a quadratic cost and an additive-noise predictor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from feedbax.linear import QuadraticCost


def _symmetric(matrix: NDArray) -> NDArray:
    return (matrix + matrix.T) / 2


def feedback_gains(A: NDArray, B: NDArray, cost: QuadraticCost) -> NDArray:
    """Return K for u[t] = −K[t] @ x[t] and a stage cross term 2 xᵀ N u."""
    steps, command_width = cost.R.shape[:2]
    state_width = cost.Q.shape[-1]
    A = np.broadcast_to(A, (steps, state_width, state_width))
    B = np.broadcast_to(B, (steps, state_width, command_width))
    Q, R, N = map(np.asarray, (cost.Q, cost.R, cost.N))
    value = np.asarray(cost.Qf)
    feedback = np.empty((steps, command_width, state_width), dtype=value.dtype)
    for step in reversed(range(steps)):
        a, b = A[step], B[step]
        action_cost = _symmetric(R[step] + b.T @ value @ b)
        cross_cost = N[step].T + b.T @ value @ a
        factor = np.linalg.cholesky(action_cost)
        gain = np.linalg.solve(factor.T, np.linalg.solve(factor, cross_cost))
        value = _symmetric(Q[step] + a.T @ value @ a - cross_cost.T @ gain)
        feedback[step] = gain
    return feedback


def predictor_gains(
    A: NDArray,
    H: NDArray,
    process: NDArray,
    measurement: NDArray,
    cross: NDArray,
) -> NDArray:
    """Return L for the predictor that consumes measurement[t] to estimate state[t+1].

    Covariance arrays have a leading step axis. Reset is known, so its error covariance is zero.
    The innovation can be singular, including when a measurement is noise-free.
    """
    steps, state_width = process.shape[:2]
    measurement_width = measurement.shape[-1]
    A = np.broadcast_to(A, (steps, state_width, state_width))
    H = np.broadcast_to(H, (steps, measurement_width, state_width))
    predictor = np.empty((steps, state_width, measurement_width), dtype=process.dtype)
    uncertainty = np.zeros_like(process[0])
    for step in range(steps):
        a, h = A[step], H[step]
        innovation = _symmetric(h @ uncertainty @ h.T + measurement[step])
        joint = a @ uncertainty @ h.T + cross[step]
        gain = joint @ np.linalg.pinv(innovation, hermitian=True)
        uncertainty = _symmetric(a @ uncertainty @ a.T + process[step] - gain @ joint.T)
        predictor[step] = gain
    return predictor
