"""Resolve the drivers of a Model's root inputs."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingInputDriver:
    """The Model inputs that the selected training method drives."""

    method_label: str
    ports: tuple[str, ...]


def selected_signal_id(
    input_id: str, signal_keys: Collection[str], bindings: Mapping[str, str | None],
) -> str | None:
    """Use an explicit selection or the Task signal with the Model input's key."""
    if input_id in bindings:
        return bindings[input_id]
    return input_id if input_id in signal_keys else None
