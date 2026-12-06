"""Resolve the drivers of a Model's root inputs."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


type DrivenInputs[S] = Sequence[str] | Callable[[S], Sequence[str]]
"""The Model input keys a training method or an operation drives, directly or from its validated settings."""


@dataclass(frozen=True)
class InputDriver:
    """The Model inputs that a training method or an operation drives in place of the Task."""

    label: str
    ports: tuple[str, ...]


def input_driver(label: str, driven: DrivenInputs[Any], settings: object) -> InputDriver | None:
    """The driver that ``label``'s declaration gives for ``settings``, or None when it drives nothing."""
    keys = driven(settings) if callable(driven) else driven
    if (
        isinstance(keys, str) or not isinstance(keys, Sequence)
        or any(not isinstance(key, str) or not key.strip() for key in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError(f"{label} must declare a sequence of distinct Model input keys.")
    return InputDriver(label, tuple(keys)) if keys else None


def selected_signal_id(
    input_id: str, signal_keys: Collection[str], bindings: Mapping[str, str | None],
) -> str | None:
    """Use an explicit selection or the Task signal with the Model input's key."""
    if input_id in bindings:
        return bindings[input_id]
    return input_id if input_id in signal_keys else None
