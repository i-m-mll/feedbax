"""Tests for DAE components, on an acausal system composed from leaves.

:copyright: Copyright 2024 by MLL <mll@mll.bio>.
:license: Apache 2.0. See LICENSE for details.
"""

import diffrax as dfx
import equinox as eqx
import pytest
import jax
import jax.numpy as jnp
import jax.random as jr

from feedbax.runtime.graph import init_state_from_component
from feedbax.runtime.iteration import iterate_component
from tests.support.acausal_mass import DrivenMass


pytestmark = pytest.mark.usefixtures("enable_jax_x64")


class _IterationLimitedImplicitEuler(dfx.ImplicitEuler):
    root_find_max_steps: int = 1


def test_compiled_dae_rollout_rejects_finite_unconverged_step():
    model = DrivenMass(dt=0.1, solver_type=_IterationLimitedImplicitEuler).prepare()
    key = jr.PRNGKey(0)
    state = model.init_state(key=key)
    initial = model.state_view(state)
    force = jnp.array([1.0])
    candidate, _, _, _, result = model.solver.step(
        dfx.ODETerm(model.vector_field),
        0.0,
        model.dt,
        initial.system,
        force,
        initial.solver,
        made_jump=True,
    )
    assert result == dfx.RESULTS.nonlinear_max_steps_reached
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(candidate))

    with pytest.raises(RuntimeError, match=r"maximum number of steps.*nonlinear solver"):
        outputs, _, _ = eqx.filter_jit(iterate_component)(
            model, {"force": jnp.array([1.0, -2.0])}, state, 2, key
        )
        jax.block_until_ready(outputs)


def test_constant_force_matches_uniform_acceleration():
    mass, force, dt, n_steps = 2.0, 0.6, 0.001, 200
    model = DrivenMass(mass=mass, dt=dt)
    state = init_state_from_component(model)
    step = jax.jit(lambda state, key: model({"force": jnp.asarray(force)}, state, key=key))
    for key in jr.split(jr.PRNGKey(1), n_steps):
        outputs, state = step(state, key)

    elapsed = n_steps * dt
    assert jnp.allclose(outputs["position"], force / mass * elapsed**2 / 2, rtol=0.02)


def test_vmap_over_inputs():
    dt = 0.01
    model = DrivenMass(dt=dt)

    def single_step(force):
        outputs, _ = model({"force": force}, init_state_from_component(model), key=jr.PRNGKey(2))
        return outputs["velocity"]

    forces = jr.normal(jr.PRNGKey(1), (4,))
    velocities = jax.vmap(single_step)(forces)

    assert jnp.allclose(velocities.reshape(4), forces * dt)
