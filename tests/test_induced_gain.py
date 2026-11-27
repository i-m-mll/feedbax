"""Gain witnesses from exact transfer functions and a small explicit response."""

import jax
import numpy as np
import pytest

from feedbax.analysis.induced_gain import stationary_gain, trajectory_gain


def test_trajectory_gain_reverses_the_causal_state_and_feedthrough():
    # x, w, and z are scalar. The explicit response includes the last two
    # state effects of w₀ and the independent feedthrough from each w.
    A, B, C, D = (
        np.array(values, dtype=np.float64).reshape(-1, 1, 1)
        for values in ((0.4, -0.5, 0.8), (2, 3, 4), (0, 4, 5), (1, -2, 3))
    )
    response = np.array([[1, 0, 0], [8, -2, 0], [-5, 15, 3]])
    with jax.enable_x64(True):
        result = trajectory_gain(A, B, C, D, rtol=1e-10, max_iterations=100)
    expected = np.linalg.svd(response, compute_uv=False)[0]
    assert result.gamma == pytest.approx(expected, rel=1e-11)
    assert result.residual <= 1e-10
    assert np.linalg.norm(result.worst_input) == pytest.approx(1)
    assert np.linalg.norm(response @ result.worst_input) == pytest.approx(expected)


def test_stationary_and_long_hold_gain_match_the_first_order_transfer():
    A, B, C, D = (np.array([[value]], dtype=np.float64) for value in (0.35, 2, 0.65, 0.5))
    exact = 2.5  # D + C B / (1 - A), the DC peak.
    options = {"rtol": 1e-8, "max_iterations": 20_000}
    stationary = stationary_gain(A, B, C, D, **options)
    with jax.enable_x64(True):
        held = trajectory_gain(
            *(np.broadcast_to(matrix, (200, 1, 1)) for matrix in (A, B, C, D)), **options,
        )
    assert stationary.gamma == pytest.approx(exact, rel=1e-8)
    assert stationary.upper - stationary.gamma <= options["rtol"] * exact
    assert stationary.frequency == pytest.approx(0)
    assert held.residual <= options["rtol"]
    assert held.gamma == pytest.approx(exact, rel=2e-4)


def test_stationary_gain_finds_an_interior_resonance_and_its_input_phase():
    angle = 0.8
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    A, B, C, D = 0.8 * rotation, np.eye(2), np.eye(2), np.zeros((2, 2))
    result = stationary_gain(A, B, C, D, rtol=1e-8, max_iterations=100)
    assert result.gamma == pytest.approx(5, rel=1e-8)
    assert result.frequency == pytest.approx(angle, abs=2e-5)
    assert np.linalg.norm(result.worst_input) == pytest.approx(1)
    np.testing.assert_allclose(rotation @ result.worst_input, np.exp(1j * angle) * result.worst_input, atol=2e-5)
