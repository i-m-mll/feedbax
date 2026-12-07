"""The environment a numerical worker receives: keys that change its results, and keys that only place it."""

from __future__ import annotations

from typing import Literal

from feedbax.host.io import GPU_PLATFORMS

type Backend = Literal["cpu", "gpu"]

RESULT_KEYS = frozenset({"JAX_ENABLE_X64", "XLA_FLAGS"})
"""Keys that change what a worker computes."""

PLACEMENT_KEYS = frozenset({"JAX_PLATFORMS", "XLA_PYTHON_CLIENT_PREALLOCATE"})
"""Keys that change where and how a worker runs, and not what it computes."""

FORWARDED_KEYS = RESULT_KEYS | PLACEMENT_KEYS
"""Every key a venue or This Mac passes from its own environment to a worker."""


def placement_environment(backend: Backend) -> dict[str, str]:
    """GPU workers allocate device memory on demand, so that several share one device."""
    if backend == "gpu":
        return {"JAX_PLATFORMS": GPU_PLATFORMS, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    return {"JAX_PLATFORMS": "cpu"}


def result_environment(*, floating_point_bits: Literal[32, 64]) -> dict[str, str]:
    return {"JAX_ENABLE_X64": str(int(floating_point_bits == 64))}


def worker_environment(backend: Backend, *, floating_point_bits: Literal[32, 64]) -> dict[str, str]:
    return placement_environment(backend) | result_environment(floating_point_bits=floating_point_bits)
