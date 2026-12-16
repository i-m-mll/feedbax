"""Behavioral witnesses for exact and environment-only validity evidence."""

from hashlib import sha256
import os
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
from jax._src.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.computation_validity import (
    ComputationStart,
    ComputationTrace,
    EnvironmentCall,
    UnidentifiedCall,
)
from feedbax.runtime.delay import DelayLayout
from feedbax.validity.computation import (
    _canonical_asm,
    argument_signature,
    bounded_program_archive,
    capture_arguments,
    capture_program,
    pytree_operands,
)
from tests.support.hang import HANG_SECONDS


class Objects:
    def __init__(self):
        self.data = {}

    def store(self, data):
        digest = sha256(data).hexdigest()
        self.data[digest] = data
        return ContentObjectRef((digest, len(data)))


def _trace(traced, args, *, platform="cpu", retain=None):
    arguments = capture_arguments(args)
    reference = traced.lower(lowering_platforms=("cpu",))
    execution = reference if platform == "cpu" else traced.lower(lowering_platforms=(platform,))
    program = capture_program(
        execution,
        slot="slot",
        specialization=arguments.signature,
        execution_platform=platform,
        reference_lowered=reference,
        retain_program=retain,
    )
    return ComputationTrace(
        driver={"name": "test", "revision": 1},
        starts=(ComputationStart(slot="slot", arguments=arguments),),
        programs=(program,),
        completed_steps=5,
    )


def test_private_rename_keeps_the_lowered_program_but_a_numeric_edit_changes_it():
    @jax.jit
    def alpha(x):
        return x * 3

    @jax.jit
    def beta(x):
        return x * 3

    @jax.jit
    def changed(x):
        return x * 4

    args = (jnp.full((2,), 2, dtype=jnp.float32),)
    original = _trace(jax.jit(lambda x: alpha(x) + 7).trace(*args), args)
    renamed = _trace(jax.jit(lambda x: beta(x) + 7).trace(*args), args)
    numerical = _trace(jax.jit(lambda x: changed(x) + 7).trace(*args), args)

    assert original.programs[0].reference == renamed.programs[0].reference
    assert original.programs[0].execution == renamed.programs[0].execution
    assert original.programs[0].reference != numerical.programs[0].reference


def test_private_symbol_references_in_array_and_dictionary_attributes_are_renamed():
    def module(symbol):
        return ir.Module.parse(
            f'module attributes {{feedbax.references = [{{callee = @{symbol}, label = "external"}}]}} '
            f"{{func.func private @{symbol}() {{return}}}}"
        )

    with make_ir_context():
        former = _canonical_asm(module("alpha").operation)
        current = _canonical_asm(module("beta").operation)
        reserved = _canonical_asm(module("__feedbax_func_0").operation)
    assert former == current == reserved


def test_cpu_reference_does_not_hide_an_execution_platform_edit():
    def lower(factor):
        return jax.jit(
            lambda x: jax.lax.platform_dependent(
                x,
                cpu=lambda y: y + 1,
                cuda=lambda y: y * factor,
            )
        )

    args = (jnp.array([1, 2], dtype=jnp.int32),)
    old = _trace(lower(2).trace(*args), args, platform="cuda")
    new = _trace(lower(3).trace(*args), args, platform="cuda")
    assert old.programs[0].reference == new.programs[0].reference
    assert old.programs[0].execution != new.programs[0].execution


def test_unknown_result_callback_is_recorded_as_an_unidentified_call():
    def method(factor):
        return jax.jit(lambda x: jax.pure_callback(lambda value: np.asarray(value) * factor, x, x))

    args = (jnp.array([2, 4], dtype=jnp.int32),)
    former, current = method(2), method(3)
    old = _trace(former.trace(*args), args)
    new = _trace(current.trace(*args), args)
    np.testing.assert_array_equal(former(*args), [4, 8])
    np.testing.assert_array_equal(current(*args), [6, 12])
    assert old.programs[0].execution.sha256 == new.programs[0].execution.sha256
    calls = old.programs[0].execution.calls
    assert len(calls) == 1 and isinstance(calls[0], UnidentifiedCall)


def test_jaxlib_lapack_call_belongs_to_the_environment():
    args = (jnp.eye(2, dtype=jnp.float32),)
    flow = _trace(jax.jit(jnp.linalg.cholesky).trace(*args), args)
    calls = flow.programs[0].execution.calls
    assert calls and all(isinstance(call, EnvironmentCall) for call in calls)


def test_argument_identity_includes_values_tree_weak_type_and_placement():
    key = jax.random.key(4)
    for left, right in (
        ((key,), (jax.random.key(5),)),
        ((jnp.array(-0.0),), (jnp.array(0.0),)),
        ((jnp.array(1.0),), (jnp.asarray(1.0, dtype=jnp.float32),)),
        ((jnp.array([1.0]),), (jax.device_put(jnp.array([1.0]), jax.devices("cpu")[0]),)),
    ):
        assert capture_arguments(left) != capture_arguments(right)
    assert argument_signature((), static=(0.0,)) != argument_signature((), static=(-0.0,))
    value = {"a": (key, 1)}
    arrays, static = pytree_operands(value)
    other_arrays, other_static = pytree_operands({"a": [key, 1]})
    assert capture_arguments(arrays, static=static) != capture_arguments(
        other_arrays, static=other_static
    )
    linear = eqx.nn.Linear(2, 1, key=key)
    same = eqx.nn.Linear(2, 1, key=key)
    selected = jax.tree_util.GetAttrKey("weight")
    arrays, static = pytree_operands((linear, selected))
    other_arrays, other_static = pytree_operands((same, selected))
    assert capture_arguments(arrays, static=static) == capture_arguments(
        other_arrays, static=other_static
    )
    _, other_static = pytree_operands((same, jax.tree_util.GetAttrKey("bias")))
    assert argument_signature(arrays, static=static) != argument_signature(
        arrays, static=other_static
    )


def test_static_delay_digest_distinguishes_tree_types_with_identical_leaf_layouts():
    prototype = jax.ShapeDtypeStruct((2,), jnp.float32)
    list_delay = DelayLayout.from_prototype([prototype], 2)
    tuple_delay = DelayLayout.from_prototype((prototype,), 2)
    assert list_delay.leaves == tuple_delay.leaves
    assert argument_signature((), static=list_delay) != argument_signature((), static=tuple_delay)


@pytest.mark.real_process("A fresh process with another hash seed must compute the same argument digest.")
def test_equinox_argument_digest_survives_a_new_worker_hash_seed():
    snippet = """
import equinox as eqx
import jax
from feedbax.runtime.delay import DelayLayout
from feedbax.runtime.state import CartesianState
from feedbax.validity.computation import capture_arguments, pytree_operands

linear = eqx.nn.Linear(2, 1, key=jax.random.key(7))
delay = DelayLayout.from_prototype(CartesianState(), 2)
arrays, static = pytree_operands((linear, delay))
print(capture_arguments(arrays, static=static).sha256)
"""
    digests = [
        subprocess.check_output(
            [sys.executable, "-c", snippet],
            env={**os.environ, "PYTHONHASHSEED": str(seed), "JAX_PLATFORMS": "cpu"},
            timeout=HANG_SECONDS,
        ).strip()
        for seed in (19, 271)
    ]
    assert len(digests[0]) == 64 and digests[0] == digests[1]


def test_optional_program_archive_deduplicates_without_extending_the_attempt_budget():
    objects = Objects()
    archive = bounded_program_archive(objects.store, byte_budget=8)
    first = archive(b"abcde")
    assert first is not None and archive(b"abcde") == first
    assert archive(b"wxyz") is None
    second = archive(b"abc")
    assert second is not None
    assert set(objects.data) == {first.sha256, second.sha256}
