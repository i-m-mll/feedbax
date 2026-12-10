"""Canonical bytes and hashes of training-run specifications."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping


def training_spec_canonical_bytes(value: Any) -> bytes:
    """Encode new spec-storage surfaces with shortest round-trip-safe floats.

    Integers retain exact integer identity. Finite floats use Python's shortest
    correctly-round-tripping representation; negative zero is normalized to
    positive zero. Object keys must already be strings, preventing coercion
    collisions. Existing manifest/checkpoint canonicalizers remain unchanged.
    """
    normalized = _normalize_json(value)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def training_spec_sha256(value: Any) -> str:
    """Return the canonical content identity of a new spec-storage value."""
    return hashlib.sha256(training_spec_canonical_bytes(value)).hexdigest()


def training_run_execution_hash(
    resolved_root_hash: str,
    input_data_identities: list[dict[str, Any]],
) -> str:
    """Hash exact resolved semantics and immutable external input identities."""
    return training_spec_sha256(
        {
            "resolved_root_hash": resolved_root_hash,
            "input_data_identities": input_data_identities,
        }
    )


def _normalize_json(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical training specs require finite numbers")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("canonical training spec object keys must all be strings")
        return {key: _normalize_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json(child) for child in value]
    if hasattr(value, "model_dump"):
        return _normalize_json(value.model_dump(mode="json", exclude_none=True))
    raise TypeError(f"value is not JSON-compatible: {type(value).__name__}")
