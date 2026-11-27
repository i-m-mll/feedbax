"""Induced gains of discrete state-space systems."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigvals


@dataclass(frozen=True)
class TrajectoryGain:
    gamma: float
    worst_input: np.ndarray
    iterations: int
    residual: float


@dataclass(frozen=True)
class StationaryGain:
    gamma: float
    worst_input: np.ndarray
    frequency: float
    iterations: int
    upper: float
    spectral_radius: float


@jax.jit
def _power(A, B, C, D, tolerance, max_iterations):
    """Iterate on the normal operator without building its dense response matrix."""
    def measure(inputs):
        def forward(x, arguments):
            a, b, c, d, w = arguments
            return a @ x + b @ w, c @ x + d @ w

        def adjoint(q, arguments):
            a, b, c, d, z = arguments
            return a.T @ q + c.T @ z, b.T @ q + d.T @ z

        zero = jnp.zeros(A.shape[-1], dtype=A.dtype)
        _, output = jax.lax.scan(forward, zero, (A, B, C, D, inputs))
        _, normal = jax.lax.scan(adjoint, zero, (A, B, C, D, output), reverse=True)
        gamma = jnp.linalg.norm(output)
        scale = jnp.linalg.norm(normal)
        denominator = jnp.where(scale > 0, scale, 1)
        residual = jnp.linalg.norm(normal - gamma**2 * inputs) / denominator
        return gamma, residual, jnp.where(scale > 0, normal / denominator, inputs)

    def keep_going(state):
        iterations, _, _, residual, _ = state
        return (iterations < max_iterations) & (residual > tolerance)

    def advance(state):
        iterations, _, _, _, inputs = state
        gamma, residual, next_inputs = measure(inputs)
        return iterations + 1, inputs, gamma, residual, next_inputs

    start = jax.random.normal(jax.random.key(0), (B.shape[0], B.shape[-1]), dtype=B.dtype)
    initial = start / jnp.linalg.norm(start)
    return jax.lax.while_loop(keep_going, advance, (0, initial, 0., jnp.inf, initial))


def trajectory_gain(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, *,
    rtol: float, max_iterations: int,
) -> TrajectoryGain:
    """Return the zero-initial-state gain and unit-energy input over the specified steps."""
    iterations, worst, gamma, residual, _ = _power(A, B, C, D, rtol, max_iterations)
    witness = np.asarray(worst)
    pivot = witness.flat[np.argmax(np.abs(witness))]
    return TrajectoryGain(float(gamma), witness * np.sign(pivot), int(iterations), float(residual))


def _crossings(A, B, C, D, gamma):
    """Unit-circle eigenangles of the discrete Hamiltonian pencil at a singular-value level."""
    n, m = B.shape
    identity = np.eye(n)
    zero = np.zeros((n, n))
    # The pencil couples x, the conjugate adjoint state q, and the input.
    # It leaves the input block uninverted so singular feedthrough is supported.
    left = np.block([
        [A, zero, B],
        [zero, identity, np.zeros((n, m))],
        [D.T @ C, B.T, D.T @ D - gamma**2 * np.eye(m)],
    ])
    right = np.block([
        [identity, zero, np.zeros((n, m))],
        [C.T @ C, A.T, C.T @ D],
        [np.zeros((m, n)), np.zeros((m, n)), np.zeros((m, m))],
    ])
    values = eigvals(left, right)
    finite = values[np.isfinite(values)]
    circle = finite[np.abs(np.abs(finite) - 1) <= 16 * np.sqrt(np.finfo(float).eps)]
    return np.unique(np.abs(np.angle(circle)))


def stationary_gain(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, *,
    rtol: float, max_iterations: int,
) -> StationaryGain:
    """Bracket the peak gain of a stable LTI system by discrete Hamiltonian bisection."""
    radius = float(np.max(np.abs(eigvals(A)))) if A.size else 0.
    if radius >= 1:
        return StationaryGain(
            np.inf, np.full(B.shape[1], complex(np.nan, np.nan)), np.nan, 0, np.inf, radius,
        )

    def response(omega):
        return D + C @ np.linalg.solve(np.exp(1j * omega) * identity - A, B)

    identity = np.eye(A.shape[0])

    def gain(omega):
        return float(np.linalg.svd(response(omega), compute_uv=False)[0])

    def peak(frequencies):
        return max(((gain(omega), float(omega)) for omega in frequencies), key=lambda pair: pair[0])

    def witness(level):
        crossings = _crossings(A, B, C, D, level)
        bounds = np.unique(np.r_[0., crossings, np.pi])
        return peak(np.r_[bounds, (bounds[:-1] + bounds[1:]) / 2])

    if D.shape[0] == 0:
        return StationaryGain(0., np.eye(1, D.shape[1], dtype=complex)[0], 0., 0, 0., radius)
    if not np.any(B) or not np.any(C):
        _, values, vh = np.linalg.svd(D, full_matrices=False)
        return StationaryGain(float(values[0]), _phase(vh[0]), 0., 0, float(values[0]), radius)

    lower, frequency = peak((0., np.pi))
    scale = max(lower, np.linalg.norm(B, 2) * np.linalg.norm(C, 2), np.linalg.norm(D, 2))
    upper = 2 * scale
    # Grow from a scale set by the matrices rather than a physical-unit constant.
    while np.isfinite(upper):
        observed, angle = witness(upper)
        if observed < upper:
            break
        lower, frequency = observed, angle
        upper = 2 * observed
    else:
        raise ValueError("Could not bracket a finite stationary induced gain.")

    floor = np.finfo(float).eps * scale
    iterations = 0
    while iterations < max_iterations and upper - lower > rtol * max(lower, floor):
        iterations += 1
        middle = (lower + upper) / 2
        observed, angle = witness(middle)
        if observed >= middle:
            lower, frequency = observed, angle
        else:
            upper = middle
    _, _, vh = np.linalg.svd(response(frequency), full_matrices=False)
    return StationaryGain(lower, _phase(vh[0]), frequency, iterations, upper, radius)


def _phase(right_row: np.ndarray) -> np.ndarray:
    input_vector = right_row.conj()
    pivot = input_vector[np.argmax(np.abs(input_vector))]
    return input_vector * (pivot.conj() / abs(pivot))
