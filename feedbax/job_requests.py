"""What a request of the project's jobs is made of and refused with, which a client of Studio reads without loading the
job service."""

from __future__ import annotations

from pathlib import Path

from pydantic import JsonValue

from feedbax.contracts.base import StrictModel
from feedbax.contracts.model_origin import ModelProductKey
from feedbax.contracts.request_refs import RequestId


class JobConflict(ValueError):
    """The project's jobs do not allow the request now."""


class ResumedRun(StrictModel):
    """The saved row a Resume continues an attempt as: its project and Store, and what its job records of the row."""

    project: str
    key: ModelProductKey
    request: RequestId
    store: Path
    project_root: Path
    data: dict[str, JsonValue]
