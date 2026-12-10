"""Builders shared by the tests of solver checkpoint continuation."""

import equinox as eqx
import jax.tree as jt
import numpy as np


def assert_same_arrays(actual, expected):
    assert jt.structure(actual) == jt.structure(expected)
    for actual_leaf, expected_leaf in zip(jt.leaves(actual), jt.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)
        if eqx.is_array(expected_leaf):
            assert actual_leaf.dtype == expected_leaf.dtype
