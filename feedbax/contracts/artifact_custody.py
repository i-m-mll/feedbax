"""Contracts of the content Store: object, tree and manifest references and the provider protocol."""

from __future__ import annotations

from collections.abc import Buffer, Sequence
from pathlib import Path
import unicodedata
from typing import Annotated, Literal, Protocol

from pydantic import Field, RootModel, field_validator, model_validator

from feedbax.contracts.base import StrictModel


CONTENT_OBJECT_REF_SCHEMA_ID = "feedbax.spec.content_object_ref"
CONTENT_OBJECT_REF_SCHEMA_VERSION = "feedbax.spec.content_object_ref.v1"
CONTENT_TREE_SCHEMA_ID = "feedbax.spec.content_tree"
CONTENT_TREE_SCHEMA_VERSION = "feedbax.spec.content_tree.v1"
CONTENT_MANIFEST_REF_SCHEMA_ID = "feedbax.spec.content_manifest_ref"
CONTENT_MANIFEST_REF_SCHEMA_VERSION = "feedbax.spec.content_manifest_ref.v1"
CONTENT_BINDING_SCHEMA_ID = "feedbax.spec.content_binding"
CONTENT_BINDING_SCHEMA_VERSION = "feedbax.spec.content_binding.v1"
CONTENT_OBJECT_REF_PREFIX = "content-object://sha256/"
CONTENT_TREE_REF_PREFIX = "content-tree://sha256/"
CONTENT_MANIFEST_REF_PREFIX = "content-manifest://"


class ArtifactBlobCustodyError(ValueError):
    """Base error exposed by an immutable artifact custody provider."""


class ArtifactBlobReferenceError(ArtifactBlobCustodyError):
    """An artifact identifier or reference is invalid."""


class ArtifactBlobIntegrityError(ArtifactBlobCustodyError):
    """Immutable artifact bytes fail identity validation."""


class ArtifactBlobContainmentError(ArtifactBlobCustodyError):
    """A custody path escapes or aliases its canonical store."""


class ContentManifestConflictError(ArtifactBlobCustodyError):
    """One manifest kind/id was already pinned to different exact bytes."""


def _canonical_content_path(value: str) -> str:
    if (
        not value
        or "\\" in value
        or "\x00" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ValueError("content-tree members require canonical POSIX relative paths")
    if unicodedata.normalize("NFC", value) != value:
        raise ValueError("content-tree member paths must use NFC Unicode normalization")
    return value


_ObjectDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_ObjectSize = Annotated[int, Field(ge=0, strict=True)]


class ContentObjectRef(RootModel[tuple[_ObjectDigest, _ObjectSize]]):
    """Role-free reference to one exact immutable byte object."""

    @property
    def sha256(self) -> str:
        return self.root[0]

    @property
    def size_bytes(self) -> int:
        return self.root[1]

    @property
    def object_id(self) -> str:
        return CONTENT_OBJECT_REF_PREFIX + self.sha256


class PortableContentObjectRef(StrictModel):
    """Named asset reference carried in authored and portable MuJoCo graphs."""

    schema_id: Literal[CONTENT_OBJECT_REF_SCHEMA_ID] = CONTENT_OBJECT_REF_SCHEMA_ID
    schema_version: Literal[CONTENT_OBJECT_REF_SCHEMA_VERSION] = CONTENT_OBJECT_REF_SCHEMA_VERSION
    object_id: str = Field(pattern=r"^content-object://sha256/[0-9a-f]{64}$")
    sha256: _ObjectDigest
    size_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_identity(self) -> "PortableContentObjectRef":
        if self.object_id != f"{CONTENT_OBJECT_REF_PREFIX}{self.sha256}":
            raise ValueError("content object id does not match its SHA-256")
        return self

    def lower(self) -> ContentObjectRef:
        return ContentObjectRef((self.sha256, self.size_bytes))

    @classmethod
    def from_ref(cls, ref: ContentObjectRef) -> "PortableContentObjectRef":
        return cls(object_id=ref.object_id, sha256=ref.sha256, size_bytes=ref.size_bytes)


class ContentTreeFile(StrictModel):
    """One regular-file member of a role-free content tree."""

    relative_path: str
    object: ContentObjectRef

    @field_validator("relative_path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        return _canonical_content_path(value)


class StoreTransferProgress(StrictModel):
    verified_bytes: int = Field(ge=0)
    total_bytes: int = Field(ge=0)


class ContentTree(StrictModel):
    """Canonical role-free descriptor for a directory tree."""

    schema_id: Literal[CONTENT_TREE_SCHEMA_ID] = CONTENT_TREE_SCHEMA_ID
    schema_version: Literal[CONTENT_TREE_SCHEMA_VERSION] = CONTENT_TREE_SCHEMA_VERSION
    directories: tuple[str, ...] = ()
    files: tuple[ContentTreeFile, ...] = ()

    @field_validator("directories")
    @classmethod
    def _validate_directories(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_canonical_content_path(path) for path in value)

    @model_validator(mode="after")
    def _validate_paths(self) -> "ContentTree":
        directories = list(self.directories)
        files = [entry.relative_path for entry in self.files]
        if directories != sorted(directories) or len(directories) != len(set(directories)):
            raise ValueError("content-tree directories must be unique and canonically ordered")
        if files != sorted(files) or len(files) != len(set(files)):
            raise ValueError("content-tree files must be unique and canonically ordered")
        all_paths = directories + files
        collision_keys = [unicodedata.normalize("NFC", path).casefold() for path in all_paths]
        if len(collision_keys) != len(set(collision_keys)):
            raise ValueError("content-tree paths collide after target-path normalization")
        directory_set = set(directories)
        for path in all_paths:
            cut = path.rfind("/")
            if cut != -1 and path[:cut] not in directory_set:
                raise ValueError(f"content-tree path lacks explicit parent directory: {path}")
        return self


class ContentTreeRef(StrictModel):
    """Pinned identity of one canonical content-tree descriptor."""

    descriptor: ContentObjectRef

    @property
    def tree_id(self) -> str:
        return CONTENT_TREE_REF_PREFIX + self.descriptor.sha256


class ContentManifestRef(StrictModel):
    """One logical manifest kind/id pinned to exact immutable bytes."""

    schema_id: Literal[CONTENT_MANIFEST_REF_SCHEMA_ID] = CONTENT_MANIFEST_REF_SCHEMA_ID
    schema_version: Literal[CONTENT_MANIFEST_REF_SCHEMA_VERSION] = (
        CONTENT_MANIFEST_REF_SCHEMA_VERSION
    )
    kind: str = Field(min_length=1)
    id: str = Field(min_length=1)
    ref: str = Field(min_length=1)
    object: ContentObjectRef

    @model_validator(mode="after")
    def _validate_ref(self) -> "ContentManifestRef":
        expected = f"{CONTENT_MANIFEST_REF_PREFIX}{self.kind}/{self.id}"
        if self.ref != expected:
            raise ValueError("content manifest ref does not match its kind and id")
        if any("\x00" in value for value in (self.kind, self.id)):
            raise ValueError("content manifest kind/id must be NUL-free")
        return self


class ContentBinding(StrictModel):
    """A runtime role attached separately to role-free tree identity."""

    schema_id: Literal[CONTENT_BINDING_SCHEMA_ID] = CONTENT_BINDING_SCHEMA_ID
    schema_version: Literal[CONTENT_BINDING_SCHEMA_VERSION] = CONTENT_BINDING_SCHEMA_VERSION
    binding_name: str = Field(min_length=1)
    root_kind: str = Field(min_length=1)
    tree: ContentTreeRef


class ContentRetentionTarget(StrictModel):
    """One exact object, tree, or manifest reference retained as a root."""

    ref_kind: Literal["object", "tree", "manifest"]
    object: ContentObjectRef | None = None
    tree: ContentTreeRef | None = None
    manifest: ContentManifestRef | None = None

    @model_validator(mode="after")
    def _validate_target(self) -> "ContentRetentionTarget":
        populated = {
            "object": self.object,
            "tree": self.tree,
            "manifest": self.manifest,
        }
        if (
            populated[self.ref_kind] is None
            or sum(value is not None for value in populated.values()) != 1
        ):
            raise ValueError("retention target must populate exactly the field named by ref_kind")
        return self


class ArtifactBlobProvider(Protocol):
    """Scientific-core byte custody dependency supplied by a persistence adapter."""

    @property
    def root(self) -> Path: ...


    def store_object(self, data: Buffer | Sequence[Buffer]) -> ContentObjectRef: ...

    def get_object(
        self,
        object_ref: ContentObjectRef | str,
        *,
        size_bytes: int | None = None,
    ) -> bytes: ...

    def bind_manifest(
        self,
        kind: str,
        manifest_id: str,
        raw_bytes: bytes,
    ) -> ContentManifestRef: ...

    def resolve_manifest(
        self,
        kind: str,
        manifest_id: str,
    ) -> tuple[ContentManifestRef, bytes]: ...

    def get_tree(self, tree_ref: ContentTreeRef) -> ContentTree: ...


__all__ = [
    "CONTENT_BINDING_SCHEMA_ID",
    "CONTENT_BINDING_SCHEMA_VERSION",
    "CONTENT_MANIFEST_REF_PREFIX",
    "CONTENT_MANIFEST_REF_SCHEMA_ID",
    "CONTENT_MANIFEST_REF_SCHEMA_VERSION",
    "CONTENT_OBJECT_REF_PREFIX",
    "CONTENT_OBJECT_REF_SCHEMA_ID",
    "CONTENT_OBJECT_REF_SCHEMA_VERSION",
    "CONTENT_TREE_REF_PREFIX",
    "CONTENT_TREE_SCHEMA_ID",
    "CONTENT_TREE_SCHEMA_VERSION",
    "ArtifactBlobContainmentError",
    "ArtifactBlobCustodyError",
    "ArtifactBlobIntegrityError",
    "ArtifactBlobProvider",
    "ArtifactBlobReferenceError",
    "ContentBinding",
    "ContentManifestConflictError",
    "ContentManifestRef",
    "ContentRetentionTarget",
    "ContentObjectRef",
    "PortableContentObjectRef",
    "ContentTree",
    "ContentTreeFile",
    "ContentTreeRef",
]
