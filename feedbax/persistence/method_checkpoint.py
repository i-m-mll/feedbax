"""Authenticate and transfer portable Train checkpoints without numerical execution."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from feedbax._secure_fs import (
    SecurePathRigor,
    open_directory_chain,
    open_existing_file,
    validate_opened_path,
)
from feedbax.contracts.artifact_custody import (
    ArtifactBlobProvider,
    ContentBinding,
    ContentObjectRef,
    ContentTreeRef,
)
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.checkpoint_projection import CheckpointOccurrenceRef
from feedbax.contracts.method_checkpoint import (
    CheckpointLatestPointer,
    MethodCheckpointManifest,
    method_checkpoint_extra_path,
    method_checkpoint_manifest_path,
)
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.contracts.store_closure import StoreClosureRef, read_store_closure_ref
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.content_materialization import (
    acquire_content_projection_lease,
    compile_content_input_projection,
    materialize_content_input_projection,
)
from feedbax.persistence.model_tree import (
    MODEL_CHECKPOINT_STORE,
    checkpoint_model_object_path,
    read_model_tree,
)
from feedbax.persistence.checkpoint_errors import CheckpointCustodyError


LATEST_NAME = "latest.json"


def _content_kind(include_extra: bool) -> str:
    return "checkpoint-custody" if include_extra else "checkpoint-model-custody"


def _checkpoint_ref(raw: bytes) -> ContentObjectRef:
    digest = sha256_bytes(raw)
    return ContentObjectRef((digest, len(raw)))


def method_checkpoint_pointer(manifest: MethodCheckpointManifest, raw: bytes) -> CheckpointLatestPointer:
    return CheckpointLatestPointer(
        run_id=manifest.run_id,
        transaction_id=manifest.transaction_id,
        manifest_sha256=sha256_bytes(raw),
        transaction_root_sha256=manifest.state_sha256,
        completed_updates=manifest.clock.completed_updates,
        final=manifest.final,
    )


def read_checkpoint_file(path: Path, expected: ContentObjectRef | None = None) -> bytes:
    try:
        with ExitStack() as stack:
            chain = open_directory_chain(
                path.parent, create=False, error_factory=CheckpointCustodyError, context="checkpoint directory",
            )
            for _, fd, _ in chain:
                stack.callback(os.close, fd)
            parent_fd = chain[-1][1]
            fd, info = open_existing_file(
                path.name,
                dir_fd=parent_fd,
                rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
                error_factory=CheckpointCustodyError,
                context="checkpoint file",
            )
            stream = stack.enter_context(os.fdopen(fd, "rb"))
            if expected is not None and info.st_size != expected.size_bytes:
                raise CheckpointCustodyError(f"{path}: checkpoint file size changed")
            raw = stream.read()
            after = validate_opened_path(
                path.name, fd, dir_fd=parent_fd, rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
                expected_identity=(info.st_dev, info.st_ino),
                error_factory=CheckpointCustodyError, context="checkpoint file",
            )
            if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise CheckpointCustodyError(f"{path}: checkpoint file changed while reading")
            if expected is not None and _checkpoint_ref(raw) != expected:
                raise CheckpointCustodyError(f"{path}: checkpoint file content changed")
            return raw
    except OSError as error:
        raise CheckpointCustodyError(f"{path}: checkpoint file cannot be read: {error}") from error


def parse_method_checkpoint_manifest(raw: bytes, pointer: CheckpointLatestPointer) -> MethodCheckpointManifest:
    manifest = strict_model_validate_json(MethodCheckpointManifest, raw)
    if raw != canonical_json_v2_bytes(manifest.model_dump(mode="json")):
        raise CheckpointCustodyError("Method checkpoint manifest is not canonical")
    if pointer != method_checkpoint_pointer(manifest, raw):
        raise CheckpointCustodyError("Method checkpoint manifest differs from its exact published pointer")
    return manifest


def _local_manifest(
    root: Path, pointer: CheckpointLatestPointer,
) -> tuple[Path, MethodCheckpointManifest, ContentObjectRef]:
    relative = Path(pointer.manifest_relative_path)
    raw = read_checkpoint_file(root / relative)
    return relative, parse_method_checkpoint_manifest(raw, pointer), _checkpoint_ref(raw)


def occurrence_pointer(root: Path, occurrence: CheckpointOccurrenceRef) -> CheckpointLatestPointer:
    """The pointer of a checkpoint occurrence held in the attempt directory ``root``."""
    raw = read_checkpoint_file(root / method_checkpoint_manifest_path(occurrence.transaction_id))
    pointer = method_checkpoint_pointer(strict_model_validate_json(MethodCheckpointManifest, raw), raw)
    if (pointer.run_id, pointer.manifest_sha256) != (occurrence.run_id, occurrence.manifest_sha256):
        raise CheckpointCustodyError("Checkpoint manifest differs from its receipt occurrence")
    return pointer


def read_method_checkpoint_manifest(root: Path, pointer: CheckpointLatestPointer) -> MethodCheckpointManifest:
    return _local_manifest(root, pointer)[1]


def retain_checkpoint_evidence(
    store: ImmutableArtifactBlobProvider, root: Path, pointer: CheckpointLatestPointer, *,
    evidence: tuple[ContentObjectRef | ContentTreeRef, ...],
) -> None:
    """Give the authenticated checkpoint custody of its staged evidence."""
    from feedbax.persistence.evidence import release_checkpoint_evidence

    relative, _, ref = _local_manifest(root, pointer)
    with store._exclusive_lock():
        manifest = store._store_file(root / relative, sha256=ref.sha256, size_bytes=ref.size_bytes)
        ref_name = f"checkpoints/{pointer.run_id}/{pointer.transaction_id}"
        value = StoreClosureRef(roots=(manifest, *evidence)).model_dump(mode="json")
        if not store.compare_and_swap_ref(ref_name, expected=None, replacement=value) and store.read_ref(ref_name) != value:
            raise CheckpointCustodyError("Checkpoint already has different durable evidence")
        release_checkpoint_evidence(store, pointer.run_id)


def _member_files(
    relative: Path, manifest: MethodCheckpointManifest, manifest_ref: ContentObjectRef,
    model_store: ArtifactBlobProvider, *, include_extra: bool,
) -> dict[Path, ContentObjectRef]:
    model = read_model_tree(model_store, manifest.model.tree, manifest.model.encoding)
    refs = (manifest.model.tree.descriptor, *model.members.values())
    files = {
        relative: manifest_ref,
        **{checkpoint_model_object_path(ref): ref for ref in refs},
    }
    if include_extra:
        files[relative.parent / method_checkpoint_extra_path(manifest.extra)] = manifest.extra.object
    return files


def method_checkpoint_files(
    root: Path, pointer: CheckpointLatestPointer, *, include_extra: bool,
    model_store: ImmutableArtifactBlobProvider | None = None,
) -> dict[Path, ContentObjectRef]:
    """Locate every authenticated file in the active or materialized checkpoint."""
    relative, manifest, manifest_ref = _local_manifest(root, pointer)
    source = model_store or ImmutableArtifactBlobProvider(root / MODEL_CHECKPOINT_STORE)
    return {
        _checkpoint_source_path(root, source, path, ref): ref
        for path, ref in _member_files(relative, manifest, manifest_ref, source, include_extra=include_extra).items()
    }


def _checkpoint_source_path(
    root: Path, source: ImmutableArtifactBlobProvider, relative: Path, ref: ContentObjectRef,
) -> Path:
    return source.object_path(ref) if relative.is_relative_to(MODEL_CHECKPOINT_STORE) else root / relative


def bind_method_checkpoint_content(
    root: Path, pointer: CheckpointLatestPointer, provider: ImmutableArtifactBlobProvider, *,
    include_extra: bool = True, model_store: ImmutableArtifactBlobProvider | None = None,
) -> ContentBinding:
    relative, manifest, manifest_ref = _local_manifest(root, pointer)
    source = model_store or ImmutableArtifactBlobProvider(root / MODEL_CHECKPOINT_STORE)
    files = _member_files(relative, manifest, manifest_ref, source, include_extra=include_extra)
    kind = _content_kind(include_extra)
    with provider._exclusive_lock():
        members = {
            relative.as_posix(): ref if source == provider and relative.is_relative_to(MODEL_CHECKPOINT_STORE)
            else provider._store_file(
                _checkpoint_source_path(root, source, relative, ref), sha256=ref.sha256, size_bytes=ref.size_bytes,
            )
            for relative, ref in files.items()
        }
        members[LATEST_NAME] = provider.store_object(canonical_json_v2_bytes(pointer.model_dump(mode="json")))
        tree, _ = provider.publish_rooted_tree(
            members, root_id=f"{kind}:{pointer.transaction_id}", root_kind="logical-ref",
        )
    return ContentBinding(binding_name=pointer.transaction_id, root_kind=kind, tree=tree)


def checkpoint_content_ref(transaction_id: str) -> str:
    """The Store ref naming a Train checkpoint's content, for a Train that starts from it with no producer job."""
    return f"train-checkpoints/{transaction_id}"


def read_named_checkpoint_content(
    store: ImmutableArtifactBlobProvider, transaction_id: str,
) -> tuple[CheckpointLatestPointer, ContentBinding] | None:
    """The verified checkpoint content the Store names for ``transaction_id``, if it names one."""
    value = store.read_ref(checkpoint_content_ref(transaction_id))
    if value is None:
        return None
    roots = read_store_closure_ref(value).roots
    if len(roots) != 1 or not isinstance(tree := roots[0], ContentTreeRef):
        raise CheckpointCustodyError("A named checkpoint must be one content tree")
    binding = ContentBinding(binding_name=transaction_id, root_kind=_content_kind(True), tree=tree)
    latest = {file.relative_path: file.object for file in store.get_tree(tree).files}.get(LATEST_NAME)
    if latest is None:
        raise CheckpointCustodyError("Checkpoint binding differs from its exact published pointer")
    pointer = strict_model_validate_json(CheckpointLatestPointer, store.get_object(latest))
    verify_method_checkpoint_content(store, pointer, binding)
    return pointer, binding


def verify_method_checkpoint_content(
    store: ImmutableArtifactBlobProvider, pointer: CheckpointLatestPointer, binding: ContentBinding, *,
    include_extra: bool = True,
) -> MethodCheckpointManifest:
    if binding.binding_name != pointer.transaction_id or binding.root_kind != _content_kind(include_extra):
        raise CheckpointCustodyError("Checkpoint binding has the wrong occurrence or state projection")
    members = {file.relative_path: file.object for file in store.get_tree(binding.tree).files}
    latest = members.get(LATEST_NAME)
    if latest is None or store.get_object(latest) != canonical_json_v2_bytes(pointer.model_dump(mode="json")):
        raise CheckpointCustodyError("Checkpoint binding differs from its exact published pointer")
    relative = Path(pointer.manifest_relative_path)
    manifest_ref = members.get(relative.as_posix())
    if manifest_ref is None:
        raise CheckpointCustodyError("Checkpoint binding has no transaction manifest")
    manifest = parse_method_checkpoint_manifest(store.get_object(manifest_ref), pointer)
    expected = _member_files(relative, manifest, manifest_ref, store, include_extra=include_extra)
    if members.keys() != {LATEST_NAME, *(path.as_posix() for path in expected)}:
        raise CheckpointCustodyError("Checkpoint binding has an incomplete or unexpected member closure")
    for path, ref in expected.items():
        if members[path.as_posix()] != ref:
            raise CheckpointCustodyError(f"{path}: checkpoint binding names different content")
        store.verify_object(ref)
    return manifest


@contextmanager
def materialize_checkpoint_content(
    binding: ContentBinding, provider: ArtifactBlobProvider, *,
    owner: str, include_extra: bool = True,
) -> Iterator[Path]:
    if binding.root_kind != _content_kind(include_extra):
        raise CheckpointCustodyError("Checkpoint binding has the wrong state projection")
    transport = binding.model_copy(update={"root_kind": "checkpoint-custody"})
    projection = compile_content_input_projection((transport,), provider)
    lease_id = f"{owner}:{uuid4().hex}"
    acquire_content_projection_lease(
        projection, provider, lease_id=lease_id, owner=owner,
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    try:
        with TemporaryDirectory(prefix="feedbax-checkpoint-content-") as temporary:
            (view,) = materialize_content_input_projection(
                projection, provider, destination_root=Path(temporary) / "trees",
            )
            yield view.destination
    finally:
        provider.release_lease(lease_id)
