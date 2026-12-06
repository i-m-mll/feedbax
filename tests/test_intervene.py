"""Behavioral tests for intervention components and feedback impulses."""

from equinox.nn import State
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from feedbax.models.feedback_impulse import feedback_impulse
from feedbax.builtins.mechanics.force_fields import DynamicsMatrixPerturb, DynamicsMatrixPerturbParams
from feedbax.runtime.graph import init_state_from_component
from feedbax.runtime.iteration import run_component
from feedbax.runtime.state import CartesianState
def _make_state(component: DynamicsMatrixPerturb, params: DynamicsMatrixPerturbParams) -> State:
    """Construct an Equinox ``State`` container with the component's params set."""
    state = State(component)
    return state.set(component.params_index, params)


def _call(
    component: DynamicsMatrixPerturb,
    *,
    effector: CartesianState,
    force_in: jnp.ndarray,
    params: DynamicsMatrixPerturbParams,
):
    state = _make_state(component, params)
    inputs = {"effector": effector, "force": force_in}
    out, _ = component(inputs, state, key=jr.PRNGKey(0))
    return out["force"]


class TestDynamicsMatrixPerturb:
    def test_mass_must_be_explicit_and_positive(self):
        with pytest.raises(ValueError, match="requires an explicit positive mass"):
            DynamicsMatrixPerturb()
        with pytest.raises(ValueError, match="(greater than 0|finite and positive)"):
            DynamicsMatrixPerturb(mass=0.0)


@pytest.fixture
def feedback():
    pos = jnp.arange(12, dtype=jnp.float32).reshape(6, 2)
    vel = -pos - 1
    return pos, vel


def _run_feedback_impulse(feedback, *, seed=0, **kwargs):
    n_transitions = feedback[0].shape[0]
    component = feedback_impulse(n_steps=n_transitions + 1, **kwargs)
    outputs, _, _ = run_component(
        component,
        {"input": feedback},
        init_state_from_component(component),
        n_steps=n_transitions,
        key=jr.key(seed),
        state_filter=False,
    )
    result = outputs["output"]
    assert isinstance(result, tuple)
    return result


@pytest.mark.parametrize(
    ("feedback_var", "feedback_dim", "start", "duration", "active"),
    [
        (0, 1, 1, 2, slice(1, 3)),
        (1, 0, -2, 4, slice(0, 2)),
    ],
    ids=["position", "velocity-clipped-at-start"],
)
def test_feedback_impulse_adds_signed_offset_in_window(
    feedback, feedback_var, feedback_dim, start, duration, active
):
    actual = _run_feedback_impulse(
        feedback,
        amplitude=-0.25,
        feedback_var=feedback_var,
        feedback_dim=feedback_dim,
        start_timestep=start,
        duration=duration,
    )
    expected = list(feedback)
    expected[feedback_var] = expected[feedback_var].at[active, feedback_dim].add(-0.25)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("start", "duration"),
    [(2, 0), (6, 3), (-3, 2)],
    ids=["zero-duration", "after-rollout", "before-rollout"],
)
def test_feedback_impulse_is_identity_without_active_transitions(feedback, start, duration):
    actual = _run_feedback_impulse(
        feedback,
        amplitude=0.25,
        feedback_var=0,
        start_timestep=start,
        duration=duration,
    )
    np.testing.assert_array_equal(actual, feedback)


def test_feedback_impulse_uses_one_seeded_direction_per_trial(feedback):
    kwargs = dict(amplitude=0.75, feedback_var=1, start_timestep=2, duration=3)
    pos, vel = _run_feedback_impulse(feedback, seed=7, **kwargs)
    np.testing.assert_array_equal(pos, feedback[0])
    np.testing.assert_array_equal(vel[:2], feedback[1][:2])
    np.testing.assert_array_equal(vel[5:], feedback[1][5:])

    offsets = vel[2:5] - feedback[1][2:5]
    np.testing.assert_allclose(jnp.linalg.norm(offsets, axis=1), 0.75, atol=1e-6)
    np.testing.assert_allclose(offsets, jnp.broadcast_to(offsets[0], offsets.shape), atol=1e-6)

    np.testing.assert_array_equal(_run_feedback_impulse(feedback, seed=7, **kwargs)[1], vel)
    other_vel = _run_feedback_impulse(feedback, seed=8, **kwargs)[1]
    assert not jnp.allclose(other_vel[2:5], vel[2:5])
