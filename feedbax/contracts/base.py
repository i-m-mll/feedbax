"""Shared contract models, references, provenance, and content hashing."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Literal, NamedTuple, Optional, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from feedbax._frozen_json import freeze_json

from feedbax.contracts.canonical_json import canonical_json_v1_bytes

try:
    from importlib.metadata import PackageNotFoundError, version
except ImportError:  # pragma: no cover - Python 3.12 always has importlib.metadata.
    PackageNotFoundError = Exception  # type: ignore[assignment]
    version = None  # type: ignore[assignment]


DEFAULT_MANIFEST_ROOT_ENV = "FEEDBAX_RUNS_DIR"


def feedbax_version() -> str:
    """Return the installed Feedbax package version, or a useful local fallback."""
    if version is None:
        return "unknown"
    try:
        return version("feedbax")
    except PackageNotFoundError:
        return "unknown"


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp with stable second precision."""
    return datetime.now(timezone.utc).replace(microsecond=0)


def default_manifest_root() -> Path:
    """Return the root directory for local manifests and artifacts."""
    configured = os.environ.get(DEFAULT_MANIFEST_ROOT_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.cwd() / "feedbax_runs"


class StrictModel(BaseModel):
    """Base model for provider-contract records."""

    model_config = ConfigDict(extra="forbid")


def sent_json(record: BaseModel) -> str:
    """``record`` as Studio sends it, in a reply or an event: fields under their aliases, unset ones left out."""
    return record.model_dump_json(by_alias=True, exclude_unset=True)


class SharedModel(StrictModel):
    """A record the compiler shares and keys by content: it never changes, so a change builds a new one.

    Its lists and dicts are read-only too.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    def model_post_init(self, context: Any, /) -> None:
        for name, member in self.__dict__.items():
            if type(member) is dict or type(member) is list:
                object.__setattr__(self, name, freeze_json(member))

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """A copy with ``update``, its JSON read-only like the rest. A copy shares its members, which never change."""
        del deep
        return super().model_copy(update=None if update is None else {
            name: freeze_json(value) for name, value in update.items()
        })


class ValidationFailure(NamedTuple):
    """One failure of a validation: where it is, below the validated value, and pydantic's message for it."""

    loc: tuple[int | str, ...]
    message: str
    code: str

    def path(self, *prefix: int | str) -> str:
        """The failure's dotted path below ``prefix``."""
        return ".".join(map(str, (*prefix, *self.loc)))


def validation_failures(error: ValidationError, *prefix: int | str) -> tuple[ValidationFailure, ...]:
    """Each failure of ``error`` at its own location below ``prefix``, without the input it saw or a link to docs.

    ``str(error)`` is a dump for developers; a Problem or refusal is made from these instead.
    """
    return tuple(
        ValidationFailure((*prefix, *failure["loc"]), failure["msg"], failure["type"])
        for failure in error.errors(include_url=False, include_input=False)
    )


def diagnostic_detail(error: Exception) -> str:
    """Format validation failures for a diagnostic or refusal with one text field."""
    if not isinstance(error, ValidationError):
        return str(error)
    return "\n".join(
        f"{path}: {failure.message}" if (path := failure.path()) else failure.message
        for failure in validation_failures(error)
    )


class ArtifactRef(StrictModel):
    """Reference to a large output artifact stored outside a manifest."""

    role: str
    logical_name: str
    artifact_id: Optional[str] = None
    sha256: Optional[str] = None
    media_type: str = "application/octet-stream"
    size_bytes: Optional[int] = None
    storage_backend: str = "feedbax-local"
    uri: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArrayStoreRef(StrictModel):
    """Reference to a role-addressed parameter/state array store."""

    role: Literal["params", "state", "optimizer", "history"]
    schema_version: str
    storage_backend: str
    logical_name: str
    artifact_id: Optional[str] = None
    sha256: Optional[str] = None
    uri: Optional[str] = None
    array_count: int
    roles: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactValidationRecord(StrictModel):
    """Validation outcome for a durable artifact or migration step."""

    name: str
    status: Literal["passed", "failed", "warning"]
    checked_at: datetime = Field(default_factory=utc_now)
    schema_version: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)


class ArtifactMigrationRecord(StrictModel):
    """Provenance for a schema-to-schema artifact migration."""

    migration_id: str
    source_schema_version: str
    target_schema_version: str
    applied_at: datetime = Field(default_factory=utc_now)
    tool: str = "feedbax"
    deterministic: bool = True
    validation: list[ArtifactValidationRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntrypointRef(StrictModel):
    """How a manifest-producing operation was invoked."""

    kind: str
    command: Optional[str] = None
    name: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParentRef(StrictModel):
    """Reference to an input spec, parent manifest, or parent artifact."""

    kind: str
    id: str
    role: Optional[str] = None
    uri: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Provenance(StrictModel):
    """Shared provenance fields recorded on durable manifests."""

    source_repo: Optional[str] = None
    source_branch: Optional[str] = None
    source_commit: Optional[str] = None
    dirty: Optional[bool] = None
    entrypoint: Optional[EntrypointRef] = None
    issues: list[str] = Field(default_factory=list)
    parents: list[ParentRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize with the permanent public ``canonical_json_v1`` contract."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json", exclude_none=True)
    return canonical_json_v1_bytes(value)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


