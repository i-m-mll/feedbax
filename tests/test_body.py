"""Tests for feedbax.mechanics.body."""

import jax
import jax.numpy as jnp
import pytest

from feedbax.mechanics.body import (
    default_2link_bounds,
    default_3link_bounds,
    sample_preset,
)


@pytest.fixture
def key():
    return jax.random.PRNGKey(42)


@pytest.fixture
def bounds():
    return default_3link_bounds()


class TestBodyPreset:

    def test_sample_within_bounds(self, bounds, key):
        preset = sample_preset(bounds, key)
        assert jnp.all(preset.segment_lengths >= bounds.segment_lengths_min)
        assert jnp.all(preset.segment_lengths <= bounds.segment_lengths_max)
        assert jnp.all(preset.muscle_pcsa >= bounds.muscle_pcsa_min)
        assert jnp.all(preset.muscle_pcsa <= bounds.muscle_pcsa_max)
        assert jnp.all(
            preset.muscle_moment_arm_magnitudes
            >= bounds.muscle_moment_arm_magnitudes_min
        )
        assert jnp.all(
            preset.muscle_moment_arm_magnitudes
            <= bounds.muscle_moment_arm_magnitudes_max
        )

    def test_different_keys_differ(self, bounds):
        p1 = sample_preset(bounds, jax.random.PRNGKey(0))
        p2 = sample_preset(bounds, jax.random.PRNGKey(1))
        assert not jnp.allclose(p1.segment_lengths, p2.segment_lengths)


class TestBounds:
    def test_default_3link(self):
        bounds = default_3link_bounds()
        assert bounds.segment_lengths_min.shape == (3,)
        assert bounds.muscle_pcsa_max.shape == (6,)
        assert bounds.muscle_moment_arm_magnitudes_min.shape == (6, 3)
        assert bounds.muscle_moment_arm_magnitudes_max.shape == (6, 3)
        assert jnp.all(bounds.segment_lengths_min < bounds.segment_lengths_max)

    def test_default_2link(self):
        bounds = default_2link_bounds()
        assert bounds.segment_lengths_min.shape == (2,)
        assert bounds.muscle_pcsa_max.shape == (6,)
        assert bounds.muscle_moment_arm_magnitudes_min.shape == (6, 2)
        assert bounds.muscle_moment_arm_magnitudes_max.shape == (6, 2)
        assert jnp.all(bounds.segment_lengths_min < bounds.segment_lengths_max)
        # Biarticular muscles (rows 4,5) should have non-zero bounds at both joints.
        assert float(bounds.muscle_moment_arm_magnitudes_min[4, 0]) > 0
        assert float(bounds.muscle_moment_arm_magnitudes_min[4, 1]) > 0
        assert float(bounds.muscle_moment_arm_magnitudes_min[5, 0]) > 0
        assert float(bounds.muscle_moment_arm_magnitudes_min[5, 1]) > 0
