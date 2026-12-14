"""Behavioral tests for intervention components."""

import pytest

from feedbax.builtins.mechanics.force_fields import DynamicsMatrixPerturb


class TestDynamicsMatrixPerturb:
    def test_mass_must_be_explicit_and_positive(self):
        with pytest.raises(ValueError, match="requires an explicit positive mass"):
            DynamicsMatrixPerturb()
        with pytest.raises(ValueError, match="(greater than 0|finite and positive)"):
            DynamicsMatrixPerturb(mass=0.0)
