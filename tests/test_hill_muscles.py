"""Tests for Hill-type muscle models.

Tests force-length-velocity curves, rigid and compliant tendon muscles,
and musculoskeletal arm integration.

:copyright: Copyright 2024 by MLL <mll@mll.bio>.
:license: Apache 2.0. See LICENSE for details.
"""

from dataclasses import replace
import math

import pytest
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from feedbax.mechanics.hill_muscles import (
    ForceLengthCurve,
    PassiveForceLengthCurve,
    ForceVelocityCurve,
    TendonForceLengthCurve,
    HillMuscleParams,
    RigidTendonHillMuscle,
    CompliantTendonHillMuscle,
    ActivationDynamics,
)
from feedbax.mechanics.geometry import ConstantMomentArmGeometry
from feedbax.mechanics.units import DEFAULT_MUSCLE_VMAX
from feedbax.runtime.graph import init_state_from_component


pytestmark = pytest.mark.usefixtures("enable_jax_x64")


class TestForceLengthCurve:
    """Tests for the active force-length relationship."""

    @pytest.fixture
    def fl_curve(self):
        return ForceLengthCurve()

    def test_optimal_length_force(self, fl_curve):
        """Force at optimal length (1.0) should be maximal (~1.0)."""
        force = fl_curve(jnp.array(1.0))
        assert jnp.isclose(force, 1.0, atol=0.01)

    def test_force_decreases_away_from_optimal(self, fl_curve):
        """Force should decrease as length deviates from optimal."""
        optimal_force = fl_curve(jnp.array(1.0))
        short_force = fl_curve(jnp.array(0.7))
        long_force = fl_curve(jnp.array(1.4))

        assert short_force < optimal_force
        assert long_force < optimal_force

    def test_force_positive(self, fl_curve):
        """Force should always be positive."""
        lengths = jnp.linspace(0.5, 1.8, 50)
        forces = jax.vmap(fl_curve)(lengths)
        assert jnp.all(forces >= 0)

class TestPassiveForceLengthCurve:
    """Tests for the passive force-length relationship."""

    @pytest.fixture
    def passive_curve(self):
        return PassiveForceLengthCurve()

    def test_zero_below_optimal(self, passive_curve):
        """Passive force should be zero below optimal length."""
        force = passive_curve(jnp.array(0.9))
        assert jnp.isclose(force, 0.0, atol=1e-6)

    def test_increases_above_optimal(self, passive_curve):
        """Passive force should increase exponentially above optimal."""
        force_1 = passive_curve(jnp.array(1.2))
        force_2 = passive_curve(jnp.array(1.4))
        force_3 = passive_curve(jnp.array(1.6))

        assert force_2 > force_1
        assert force_3 > force_2

    def test_reaches_one_at_strain_threshold(self, passive_curve):
        """Passive force should reach ~1.0 at specified strain."""
        strain = passive_curve.strain_at_one_norm_force
        length = 1.0 + strain
        force = passive_curve(jnp.array(length))
        assert jnp.isclose(force, 1.0, atol=0.1)


class TestForceVelocityCurve:
    """Tests for the force-velocity relationship."""

    @pytest.fixture
    def fv_curve(self):
        return ForceVelocityCurve()

    def test_bounded_monotone_curve(self, fv_curve):
        velocities = jnp.linspace(-1.0, 0.1, 221)
        forces = jax.vmap(fv_curve)(velocities)

        assert fv_curve(jnp.array(-1.0)) == 0.0
        assert fv_curve(jnp.array(0.0)) == 1.0
        assert jnp.all((forces >= 0.0) & (forces <= 1.4))
        assert jnp.all(jnp.diff(forces) > 0.0)
        saturated_velocities = jnp.array([-2.0, 0.1, 0.25, 1.0])
        assert jnp.array_equal(fv_curve(saturated_velocities), jnp.array([0.0, 1.4, 1.4, 1.4]))

    def test_finite_reverse_gradients_at_branch_boundaries_and_former_poles(self, fv_curve):
        velocities = jnp.array([-1.0, -0.25, -1e-6, 0.0, 1e-6, 0.1, 0.25])
        gradients = jax.jit(jax.vmap(jax.grad(lambda v: fv_curve(v))))(velocities)

        assert jnp.all(jnp.isfinite(gradients))

    def test_inverse_recovers_velocity_and_saturates(self, fv_curve):
        forces = jnp.array([-0.1, 0.0, 1.0, 1.4, 1.5])
        assert jnp.array_equal(fv_curve.inverse(forces), jnp.array([-1.0, -1.0, 0.0, 0.1, 0.1]))

        velocities = jnp.array([-0.9, -0.5, -0.01, 0.01, 0.05, 0.09])
        assert jnp.allclose(fv_curve.inverse(fv_curve(velocities)), velocities)


class TestTendonForceLengthCurve:
    """Tests for tendon force-length relationship."""

    @pytest.fixture
    def tendon_curve(self):
        return TendonForceLengthCurve()

    def test_zero_below_slack(self, tendon_curve):
        """Tendon force should be zero below slack length."""
        force = tendon_curve(jnp.array(0.95))
        assert jnp.isclose(force, 0.0, atol=1e-6)

    def test_force_at_slack(self, tendon_curve):
        """Force at slack length should be zero."""
        force = tendon_curve(jnp.array(1.0))
        assert jnp.isclose(force, 0.0, atol=1e-6)

    def test_increasing_above_slack(self, tendon_curve):
        """Force should increase above slack length."""
        force_1 = tendon_curve(jnp.array(1.01))
        force_2 = tendon_curve(jnp.array(1.02))
        force_3 = tendon_curve(jnp.array(1.03))

        assert force_2 > force_1
        assert force_3 > force_2

    def test_inverse_roundtrip(self, tendon_curve):
        """Forward-inverse should round-trip."""
        length = jnp.array(1.02)
        force = tendon_curve(length)
        recovered_length = tendon_curve.inverse(force)
        assert jnp.isclose(length, recovered_length, atol=1e-6)


class TestRigidTendonHillMuscle:
    """Tests for rigid tendon Hill muscle."""

    @pytest.fixture
    def muscle_params(self):
        return HillMuscleParams(
            max_isometric_force=500.0,
            optimal_fiber_length=0.1,
            tendon_slack_length=0.15,
            pennation_angle=0.0,
            tau_activation=0.01,
            tau_deactivation=0.04,
            vmax=DEFAULT_MUSCLE_VMAX,
        )

    @pytest.fixture
    def muscle(self, muscle_params):
        return RigidTendonHillMuscle(params=muscle_params)

    def test_isometric_force_at_optimal(self, muscle):
        """Isometric force at optimal length should equal max isometric."""
        # MT length = tendon slack + optimal fiber
        mt_length = (
            muscle.params.tendon_slack_length +
            muscle.params.optimal_fiber_length
        )

        force = muscle.compute_force(
            activation=jnp.array(1.0),
            fiber_length=jnp.array(muscle.params.optimal_fiber_length),
            fiber_velocity=jnp.array(0.0),
            musculotendon_length=jnp.array(mt_length),
        )

        # Should be close to max isometric (slight passive component)
        assert jnp.isclose(force, muscle.params.max_isometric_force, rtol=0.05)

    def test_zero_activation_gives_passive_force(self, muscle):
        """Zero activation should give only passive force."""
        mt_length = (
            muscle.params.tendon_slack_length +
            muscle.params.optimal_fiber_length * 1.3  # stretched
        )

        force = muscle.compute_force(
            activation=jnp.array(0.0),
            fiber_length=jnp.array(muscle.params.optimal_fiber_length * 1.3),
            fiber_velocity=jnp.array(0.0),
            musculotendon_length=jnp.array(mt_length),
        )

        # Should have some passive force due to stretching
        assert force > 0
        assert force < muscle.params.max_isometric_force

    def test_fiber_length_from_mt_length(self, muscle):
        """Test rigid tendon fiber length calculation."""
        mt_length = jnp.array(0.2)  # arbitrary
        fiber_length = muscle.compute_fiber_length_from_mt_length(mt_length)

        expected = mt_length - muscle.params.tendon_slack_length
        assert jnp.isclose(fiber_length, expected, atol=1e-6)

    @pytest.mark.parametrize("angle", [0.005, 0.3])
    def test_fiber_velocity_differentiates_the_authored_length(self, muscle_params, angle):
        muscle = RigidTendonHillMuscle(params=replace(muscle_params, pennation_angle=angle))
        fiber_length, expected = jax.jvp(
            muscle.compute_fiber_length_from_mt_length,
            (jnp.asarray(0.24),), (jnp.asarray(-0.15),),
        )
        actual = muscle.compute_fiber_velocity_from_mt_velocity(fiber_length, jnp.asarray(-0.15))
        assert float(actual) == pytest.approx(float(expected), rel=1e-6)


class TestCompliantTendonMuscle:
    """Tests for compliant tendon Hill muscle."""

    @pytest.fixture
    def muscle_params(self):
        return HillMuscleParams(
            max_isometric_force=500.0,
            optimal_fiber_length=0.1,
            tendon_slack_length=0.15,
            pennation_angle=0.0,
            tau_activation=0.01,
            tau_deactivation=0.04,
            vmax=DEFAULT_MUSCLE_VMAX,
        )

    @pytest.fixture
    def muscle(self, muscle_params):
        return CompliantTendonHillMuscle(
            muscle_params=muscle_params,
            dt=0.001,
            key=jr.PRNGKey(0),
        )

    def test_pennation_tracks_replaced_parameter(self, muscle_params):
        original = CompliantTendonHillMuscle(replace(muscle_params, pennation_angle=0.1))
        fresh = CompliantTendonHillMuscle(replace(muscle_params, pennation_angle=0.3))
        optimal_length = jnp.asarray(muscle_params.optimal_fiber_length)

        def pennation(angle):
            updated = eqx.tree_at(lambda model: model.muscle_params.pennation_angle, original, angle)
            return updated.compute_pennation_angle(optimal_length)

        value, derivative = jax.jit(jax.value_and_grad(pennation))(jnp.asarray(0.3))
        assert float(value) == pytest.approx(float(fresh.compute_pennation_angle(optimal_length)))
        assert float(derivative) == pytest.approx(1.0)

    def test_extract_outputs_rejects_state_only_force_contract(self, muscle):
        dae_state = init_state_from_component(muscle).get(muscle.state_index)

        with pytest.raises(NotImplementedError, match="musculotendon_length"):
            muscle.extract_outputs(dae_state.system)

    def test_single_step_force_uses_tendon_length_not_zero_placeholder(self, muscle):
        state = init_state_from_component(muscle)
        outputs, _ = muscle(
            {
                "excitation": jnp.array(0.5),
                "musculotendon_length": jnp.array(0.30),
                "musculotendon_velocity": jnp.array(0.0),
            },
            state,
            key=jr.PRNGKey(11),
        )

        assert outputs["force"] > 0.0

    @pytest.mark.parametrize(
        "activation, expected_velocity", [(0.6, -0.5), (1e-7, -0.5), (0.0, 0.0)],
    )
    def test_fiber_velocity_balances_fiber_and_tendon_force(
        self, muscle_params, activation, expected_velocity,
    ):
        params = replace(muscle_params, pennation_angle=0.3)
        muscle = CompliantTendonHillMuscle(params)
        projection = math.cos(params.pennation_angle)
        activation = jnp.asarray(activation)
        state = eqx.tree_at(
            lambda s: s.activation,
            muscle.init_system_state(key=jr.PRNGKey(2)),
            activation,
        )
        normalized_tendon_force = activation * projection / 6.0
        tendon_length = params.tendon_slack_length * muscle.tendon_force_length.inverse(
            normalized_tendon_force
        )
        if activation == 0.0:
            tendon_length -= 0.001  # A slack tendon remains unloaded after rounding.
        mt_length = state.fiber_length * projection + tendon_length

        derivative = muscle.vector_field(0.0, state, (activation, mt_length, jnp.array(0.0)))
        fiber_velocity = derivative.fiber_length
        fiber_force = muscle.compute_fiber_force(activation, state.fiber_length, fiber_velocity)
        tendon_force = muscle.compute_tendon_force(tendon_length)

        assert jnp.isclose(
            fiber_velocity, expected_velocity * params.vmax * params.optimal_fiber_length,
        )
        assert jnp.isclose(fiber_force * projection, tendon_force, rtol=1e-6, atol=0.0)


class TestMuscleGeometry:
    """Tests for muscle geometry computations."""

    def test_constant_moment_arm_length(self):
        """Test constant moment arm geometry."""
        geometry = ConstantMomentArmGeometry(
            moment_arms=jnp.array([0.04, 0.025]),
            reference_length=0.2,
        )

        angles = jnp.array([0.0, 0.0])
        length = geometry.musculotendon_length(angles)
        assert jnp.isclose(length, 0.2)

        # Flexion should shorten
        angles_flexed = jnp.array([0.5, 0.3])
        length_flexed = geometry.musculotendon_length(angles_flexed)
        assert length_flexed < 0.2

class TestActivationDynamics:
    """Tests for activation dynamics."""

    @pytest.fixture
    def dynamics(self):
        return ActivationDynamics(tau_activation=0.01, tau_deactivation=0.04)

    def test_activation_increase(self, dynamics):
        """Activation should increase when excitation > activation."""
        d_act = dynamics(
            excitation=jnp.array(1.0),
            activation=jnp.array(0.5),
        )
        assert d_act > 0

    def test_activation_decrease(self, dynamics):
        """Activation should decrease when excitation < activation."""
        d_act = dynamics(
            excitation=jnp.array(0.0),
            activation=jnp.array(0.5),
        )
        assert d_act < 0

    def test_equilibrium(self, dynamics):
        """Derivative should be zero at equilibrium."""
        d_act = dynamics(
            excitation=jnp.array(0.5),
            activation=jnp.array(0.5),
        )
        assert jnp.isclose(d_act, 0.0, atol=1e-10)
