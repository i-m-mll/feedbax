"""Tests for 2-link arm muscle routing with biarticular muscles.

Bug: 138bbe5 -- Validates the generalized moment arm matrix approach
for muscle-to-torque conversion, including biarticular muscles that
span multiple joints.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from feedbax.mechanics.analytical_plant import AnalyticalMusculoskeletalPlant
from feedbax.mechanics.body import (
    BodyPreset,
    default_2link_bounds,
    sample_preset,
)
from feedbax.mechanics.geometry import TwoLinkArmMuscleGeometry
from feedbax.mechanics.model_builder import ChainConfig
from feedbax.mechanics.muscle_config import (
    default_6muscle_2link_moment_arm_magnitudes,
    default_6muscle_2link_moment_arms,
    default_6muscle_2link_reference_lengths,
    default_6muscle_2link_topology,
    default_monoarticular_topology,
    default_muscle_config,
)
from feedbax.mechanics.skeleton.arm import TwoLinkArm


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def key():
    return jax.random.PRNGKey(42)


@pytest.fixture
def topo_2link():
    return default_6muscle_2link_topology()


@pytest.fixture
def topo_3link_mono():
    return default_monoarticular_topology(3)


@pytest.fixture
def chain_2link(topo_2link):
    return ChainConfig(n_joints=2, muscle_topology=topo_2link)


@pytest.fixture
def bounds_2link():
    return default_2link_bounds()


@pytest.fixture
def preset_2link(bounds_2link, key):
    return sample_preset(bounds_2link, key)


# ---------------------------------------------------------------------------
# MuscleTopology tests
# ---------------------------------------------------------------------------


class TestMuscleTopology:

    def test_6muscle_2link_routing(self, topo_2link):
        r = topo_2link.routing_array
        # Monoarticular shoulder muscles: span joint 0 only.
        assert bool(r[0, 0]) and not bool(r[0, 1])
        assert bool(r[1, 0]) and not bool(r[1, 1])
        # Monoarticular elbow muscles: span joint 1 only.
        assert not bool(r[2, 0]) and bool(r[2, 1])
        assert not bool(r[3, 0]) and bool(r[3, 1])
        # Biarticular muscles: span both joints.
        assert bool(r[4, 0]) and bool(r[4, 1])
        assert bool(r[5, 0]) and bool(r[5, 1])

    def test_6muscle_2link_sign(self, topo_2link):
        s = topo_2link.sign_array
        # Flexors: positive.
        assert int(s[0, 0]) == +1   # shoulder flexor
        assert int(s[2, 1]) == +1   # elbow flexor
        assert int(s[4, 0]) == +1   # biarticular flexor at shoulder
        assert int(s[4, 1]) == +1   # biarticular flexor at elbow
        # Extensors: negative.
        assert int(s[1, 0]) == -1   # shoulder extensor
        assert int(s[3, 1]) == -1   # elbow extensor
        assert int(s[5, 0]) == -1   # biarticular extensor at shoulder
        assert int(s[5, 1]) == -1   # biarticular extensor at elbow

    def test_monoarticular_backward_compat(self, topo_3link_mono):
        """3-joint monoarticular topology should be backward-compatible."""
        assert topo_3link_mono.n_muscles == 6
        assert topo_3link_mono.n_joints == 3
        r = topo_3link_mono.routing_array
        s = topo_3link_mono.sign_array
        # Each muscle spans exactly one joint.
        for i in range(6):
            assert int(jnp.sum(r[i])) == 1
        # Check alternating flex/ext pattern.
        assert int(s[0, 0]) == +1   # joint0 flexor
        assert int(s[1, 0]) == -1   # joint0 extensor
        assert int(s[2, 1]) == +1   # joint1 flexor
        assert int(s[3, 1]) == -1   # joint1 extensor
        assert int(s[4, 2]) == +1   # joint2 flexor
        assert int(s[5, 2]) == -1   # joint2 extensor

class TestCanonicalSixMuscleDefaults:
    def test_geometry_uses_canonical_moment_arms_and_lengths(self):
        geometry = TwoLinkArmMuscleGeometry.default_six_muscle()
        angles = jnp.array([0.4, -0.2])

        assert jnp.allclose(
            geometry.moment_arms(angles),
            default_6muscle_2link_moment_arms(),
        )
        assert jnp.allclose(
            geometry.musculotendon_lengths(jnp.zeros(2)),
            default_6muscle_2link_reference_lengths(),
        )

    def test_default_muscle_config_uses_canonical_matrix(
        self,
        preset_2link,
        chain_2link,
    ):
        preset = BodyPreset(
            segment_lengths=preset_2link.segment_lengths,
            segment_masses=preset_2link.segment_masses,
            joint_damping=preset_2link.joint_damping,
            joint_stiffness=preset_2link.joint_stiffness,
            muscle_pcsa=preset_2link.muscle_pcsa,
            muscle_optimal_fiber_length=preset_2link.muscle_optimal_fiber_length,
            muscle_tendon_slack_length=preset_2link.muscle_tendon_slack_length,
            muscle_moment_arm_magnitudes=default_6muscle_2link_moment_arm_magnitudes(),
            tau_act=preset_2link.tau_act,
            tau_deact=preset_2link.tau_deact,
        )
        muscle_config = default_muscle_config(preset, chain_2link)

        assert jnp.allclose(
            muscle_config.moment_arms,
            default_6muscle_2link_moment_arms(),
        )

    def test_analytical_plant_public_muscle_accessors(
        self,
        preset_2link,
        chain_2link,
        key,
    ):
        plant = AnalyticalMusculoskeletalPlant.from_body_preset(
            preset_2link,
            chain_2link,
            clip_states=False,
        )
        state = plant.init(key=key)
        muscle_config = default_muscle_config(preset_2link, chain_2link)

        assert jnp.allclose(plant.moment_arms, muscle_config.moment_arms)
        assert jnp.allclose(
            plant.musculotendon_velocities(state.skeleton.d_angle),
            jnp.zeros(6),
        )


def test_analytical_isometric_actuation_survives_load_release(key):
    arm = TwoLinkArm()
    angle = jnp.array([0.6, 0.9])
    moment_arms = jnp.array([[0.03, -0.02]])
    optimal_length, slack_length = jnp.array([0.1]), jnp.array([0.15])
    plant = AnalyticalMusculoskeletalPlant(
        skeleton=arm,
        segment_lengths=arm.l,
        moment_arms=moment_arms,
        muscle_gear=jnp.array([200.0]),
        optimal_fiber_length=optimal_length,
        tendon_slack_length=slack_length,
        mt_reference_length=optimal_length + slack_length + moment_arms @ angle,
        vmax=jnp.array([10.0]),
    )
    state = eqx.tree_at(
        lambda s: (s.skeleton.angle, s.muscles.activations),
        plant.init(key=key),
        (angle, jnp.array([0.25])),
    )
    # At optimal length and zero velocity, 25% activation gives 50 N.
    muscle_torque = 50.0 * moment_arms[0]
    for force in (jnp.array([4.0, -2.0]), jnp.zeros(2)):
        loaded = arm.update_state_given_effector_force(force, state.skeleton)
        state = eqx.tree_at(lambda s: s.skeleton, state, loaded)
        actual = plant.vector_field(0.0, state, jnp.zeros(1)).skeleton.d_angle
        expected = arm.vector_field(0.0, loaded, muscle_torque).d_angle
        assert jnp.allclose(actual, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# ChainConfig with topology tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2-link BodyPreset tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# MuscleConfig (moment arm matrix) tests
# ---------------------------------------------------------------------------


class TestMuscleConfig:

    def test_monoarticular_zero_cross_joint(self, preset_2link, chain_2link):
        """Monoarticular muscles should have zero moment arm at non-spanned joint."""
        mc = default_muscle_config(preset_2link, chain_2link)
        # Shoulder muscles: zero at elbow.
        assert float(mc.moment_arms[0, 1]) == 0.0
        assert float(mc.moment_arms[1, 1]) == 0.0
        # Elbow muscles: zero at shoulder.
        assert float(mc.moment_arms[2, 0]) == 0.0
        assert float(mc.moment_arms[3, 0]) == 0.0

    def test_biarticular_nonzero_both_joints(self, preset_2link, chain_2link):
        """Biarticular muscles should have non-zero moment arms at both joints."""
        mc = default_muscle_config(preset_2link, chain_2link)
        # Biarticular flexor (index 4): positive at both joints.
        assert float(mc.moment_arms[4, 0]) > 0
        assert float(mc.moment_arms[4, 1]) > 0
        # Biarticular extensor (index 5): negative at both joints.
        assert float(mc.moment_arms[5, 0]) < 0
        assert float(mc.moment_arms[5, 1]) < 0
