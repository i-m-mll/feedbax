"""The runs of a saved project that a person approved for a machine, as its session records and ships them."""

from __future__ import annotations

from pydantic import Field, JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.request_refs import RequestId
from feedbax.orchestration.session import Digest, SessionModel


class Delegation(SessionModel):
    project: ProjectName
    revision: Digest
    semantic_root: Digest
    run_keys: tuple[RunKey, ...]
    request_ids: tuple[RequestId, ...] | None = None
    files: dict[str, str] | None = None
    """The saved project as frozen for the machine; removed once the delegation's runs are collected or its session
    is closed (`_SNAPSHOT_ENDS`)."""
    local_store: str | None = None
    project_root: str | None = None
    environment: str | None = None
    upstream: tuple[RequestId, ...] = Field(default=(), exclude_if=lambda value: not value)
    """The requests whose results the delegated runs read and do not themselves make."""
    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    """The update each delegated Train attempt stops at; none runs it to the end."""
    continues: tuple[dict[str, JsonValue], ...] = Field(default=(), exclude_if=lambda value: not value)
    """For a Resume: the attempt the one delegated Train continues, last, naming its newest publication in this Mac's
    Store, which is shipped to the venue's Store with what the venue lacks of the attempts it continues
    (``continued_attempts``). A delegation saved before publications were chained also names those attempts first."""
    predecessors: dict[RequestId, ContentObjectRef] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The receipt here of each delegated row's current result when it was approved. The machine's Store has none of
    it, so the row runs there, and its attempt names that receipt as the result it supersedes."""

    @property
    def resumed(self) -> str | None:
        """The attempt this delegation resumes, or None when it starts its runs."""
        return str(self.continues[-1]["id"]) if self.continues else None
