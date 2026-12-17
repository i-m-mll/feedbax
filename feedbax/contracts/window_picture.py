"""A picture the desktop shell takes of a region of a Studio window, for an interface note.

The limits bound every picture that leaves Studio: the shell scales a picture down to `PICTURE_MAX_PIXELS`, and refuses
one whose PNG is still over `PICTURE_MAX_BYTES`; the relay refuses a picture over the same bound.
"""

from __future__ import annotations

from typing import Literal

from feedbax.contracts.base import StrictModel

PICTURE_MAX_PIXELS = 4_194_304
"""The most pixels a picture has: a whole 2560x1600 window on a 2x display is scaled to about 0.64 of its width."""

PICTURE_MAX_BYTES = 6 * 1024 * 1024
"""The largest PNG a picture may be."""


class CaptureRegion(StrictModel):
    """A region of a window's viewport in CSS pixels, as ``getBoundingClientRect()`` gives it."""

    x: float
    y: float
    width: float
    height: float


class CaptureRefused(StrictModel):
    """Why a region gave no picture: none of it is in the viewport or it has no area (``region_not_visible``), its PNG
    is over `PICTURE_MAX_BYTES` (``picture_too_large``), or WebKit took none (``capture_failed``)."""

    code: Literal["region_not_visible", "picture_too_large", "capture_failed"]
