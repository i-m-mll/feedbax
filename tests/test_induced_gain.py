"""Gain witnesses from exact transfer functions and a small explicit response."""

import jax
import numpy as np
import pytest

from feedbax.analysis.induced_gain import stationary_gain, trajectory_gain
from feedbax.analysis.linear_dataset import linearization_dataset
from feedbax.builtins.linear_operations import PeakGainParameters, peak_gain
from feedbax.linear import Linearization, StateCoordinates


def test_trajectory_gain_reverses_the_causal_state_and_feedthrough():
    # x, w, and z are scalar. The explicit response includes the last two
    # state effects of w₀ and the independent feedthrough from each w.
    A, B, C, D = (
        np.array(values, dtype=np.float64).reshape(-1, 1, 1)
        for values in ((0.4, -0.5, 0.8), (2, 3, 4), (0, 4, 5), (1, -2, 3))
    )
    response = np.array([[1, 0, 0], [8, -2, 0], [-5, 15, 3]])
    with jax.enable_x64(True):
        result = trajectory_gain(A, B, C, D, rtol=1e-10, max_iterations=1)
    expected = np.linalg.svd(response, compute_uv=False)[0]
    assert result.gamma == pytest.approx(expected, rel=1e-11)
    assert result.residual <= 1e-10
    assert result.iterations == 0
    assert np.linalg.norm(result.worst_input) == pytest.approx(1)
    assert np.linalg.norm(response @ result.worst_input) == pytest.approx(expected)


def test_wide_gain_keeps_the_matrix_free_iteration():
    width = 721
    d = np.arange(1., width + 1).reshape((1, 1, width))
    with jax.enable_x64(True):
        result = trajectory_gain(
            np.empty((1, 0, 0)), np.empty((1, 0, width)), np.empty((1, 1, 0)), d,
            rtol=1e-10, max_iterations=10,
        )
    assert result.iterations > 0 and result.residual <= 1e-10
    assert result.gamma == pytest.approx(np.linalg.norm(d), rel=1e-11)
    np.testing.assert_allclose(result.worst_input, d[0] / np.linalg.norm(d), atol=1e-15, rtol=0)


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


@pytest.mark.parametrize("changed", [False, True])
def test_peak_preserves_unstable_results_and_refuses_the_first_changed_step(changed):
    matrix = np.ones((1, 1))
    model = Linearization(
        A=np.array([1.02, 1.10 if changed else 1.02]).reshape(2, 1, 1), B=matrix, C=matrix, D=matrix,
        layout=(StateCoordinates("state", (1,), 0, 1),), states=np.zeros((2, 1)), outputs=np.zeros((2, 1)), steps=(4, 5), dt=0.1,
        input_coordinates=("Drive",), output_coordinates=("Response",),
    )
    data = linearization_dataset(model)
    if changed:
        with pytest.raises(ValueError, match="first differ at step 5"):
            peak_gain(data, PeakGainParameters())
    else:
        product = peak_gain(data, PeakGainParameters())
        assert product.data("spectral_radius").item() == pytest.approx(1.02)
        assert product.data("gamma").item() == float("inf")
        assert np.isnan(product.data("frequency").item())
        assert np.isnan(product.data("worst_input")).all()
