import numpy as np

from feedbax.linear import QuadraticCost
from feedbax.synthesis.linear_quadratic import feedback_gains, predictor_gains


def test_feedback_accounts_for_terminal_cost_and_signed_stage_cross_terms():
    # Minimizing the final stage by hand gives u₁ = −9/14 x₁ and leaves cost
    # 87/28 x₁². With the first stage's negative cross term, u₀ = −73/143 x₀.
    cost = QuadraticCost(
        Q=np.array([[[1.0]], [[2.0]]]),
        R=np.array([[[2.0]], [[3.0]]]),
        N=np.array([[[-0.5]], [[0.5]]]),
        Qf=np.array([[4.0]]),
        state_gradient=np.zeros((3, 1)),
        command_gradient=np.zeros((2, 1)),
        constant=np.array(0.0),
    )

    gains = feedback_gains(np.array([[1.0]]), np.array([[1.0]]), cost)

    np.testing.assert_allclose(gains[:, 0, 0], [73 / 143, 9 / 14], atol=1e-14, rtol=0)


def test_predictor_learns_from_shared_noise_then_from_noiseless_state():
    # The first output reveals the very disturbance entering the next state.
    # The second reveals nothing, leaving uncertainty for the third, ideal sensor.
    gains = predictor_gains(
        np.array([[1.5]]), np.array([[2.0]]),
        process=np.array([[[4.0]], [[4.0]], [[4.0]]]),
        measurement=np.array([[[1.0]], [[1.0]], [[0.0]]]),
        cross=np.array([[[2.0]], [[0.0]], [[0.0]]]),
    )

    np.testing.assert_allclose(gains[:, 0, 0], [2.0, 0.0, 0.75], atol=1e-14, rtol=0)
