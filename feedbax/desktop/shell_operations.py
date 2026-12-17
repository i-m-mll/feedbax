"""What a Studio window's page asks of the desktop shell itself, by the shell command that answers it."""

from __future__ import annotations

from typing import NamedTuple

from pydantic import BaseModel

from feedbax.contracts.window_picture import CaptureRefused, CaptureRegion


class ShellOperation(NamedTuple):
    command: str
    request: type[BaseModel]
    refusal: type[BaseModel]


SHELL_OPERATIONS = {
    "capture_region": ShellOperation("capture_studio_region", CaptureRegion, CaptureRefused),
}
"""A picture of a region of the window: a PNG, or a `CaptureRefused`."""
