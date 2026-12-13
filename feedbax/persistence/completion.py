"""Exact file evidence for an authenticated local completion."""

import hashlib
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

from feedbax.host.delivery import current_delivery
from feedbax._secure_fs import (
    SecurePathRigor,
    open_directory_chain,
    open_existing_directory,
    open_existing_file,
)
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.store_damage import Unreadable, require_sound
from feedbax.contracts.job_inputs import JobInputs, delivered
from feedbax.contracts.refusal import Refused


class CompletionFileError(ValueError):
    """A pinned completion file is absent, malformed or changed."""


def read_bound_inputs() -> JobInputs:
    """The job's inputs as the Host bound them for this delivery, authenticated by the delivery's digest."""
    pinned = current_delivery().bound_inputs
    if pinned is None:
        raise CompletionFileError("This Host delivery has no bound inputs.")
    raw = pinned.path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pinned.sha256:
        raise CompletionFileError("The Host's bound inputs changed after assignment.")
    try:
        return delivered(strict_json_loads(raw))
    except (ValueError, TypeError, KeyError) as error:
        raise CompletionFileError(str(error)) from error


def refused_error(refused: Refused | Unreadable) -> dict:
    """A job's error for the first refusal of ``refused``: its code, its parameters and its text."""
    refusal = refused.refusal if isinstance(refused, Unreadable) else refused.refusals[0]
    return refusal.model_dump(mode="json") | {"message": refusal.text()}


def completion_checkpoint(root: Path, checkpoint: dict) -> PublishedTrainingCheckpoint:
    from feedbax.persistence.canonical_train import train_attempt_path

    pointer = CheckpointLatestPointer.model_validate(checkpoint)
    return PublishedTrainingCheckpoint(
        checkpoint_root=train_attempt_path(root, pointer.run_id),
        completed_updates=pointer.completed_updates, pointer=pointer,
    )


def _checkpoint_slot_paths(root: Path, binding: dict) -> dict[str, Path]:
    from feedbax.contracts.method_checkpoint import MethodCheckpointManifest, method_checkpoint_extra_path

    checkpoint = completion_checkpoint(root, binding["checkpoint"])
    pointer = checkpoint.pointer
    manifest = checkpoint.checkpoint_root / pointer.manifest_relative_path
    with completion_file(root, manifest.relative_to(root).as_posix()) as (stream, _):
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != pointer.manifest_sha256:
        raise CompletionFileError("Train checkpoint manifest changed before source verification")
    decoded = MethodCheckpointManifest.model_validate_json(data)
    return {
        "model": content_object_relative_path(decoded.model.tree.descriptor.sha256),
        "extra": (manifest.parent / method_checkpoint_extra_path(decoded.extra)).relative_to(root),
    }


@contextmanager
def completion_file(root: Path, relative: str) -> Iterator[tuple[BinaryIO, int]]:
    if not isinstance(relative, str) or any(
        part in {"", ".", ".."} or "\\" in part or "\x00" in part for part in relative.split("/")
    ):
        raise CompletionFileError(f"Invalid relative completion path: {relative!r}")
    parts = relative.split("/")
    with ExitStack() as stack:
        root_chain = open_directory_chain(
            root, create=False, error_factory=CompletionFileError, context="completion root"
        )
        for _, fd, _ in root_chain:
            stack.callback(os.close, fd)
        fd = root_chain[-1][1]
        for component in parts[:-1]:
            fd = open_existing_directory(
                component,
                error_factory=CompletionFileError,
                context="completion directory",
                dir_fd=fd,
            )
            stack.callback(os.close, fd)
        member, info = open_existing_file(
            parts[-1],
            rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
            error_factory=CompletionFileError,
            context="completion file",
            dir_fd=fd,
        )
        stream = stack.enter_context(os.fdopen(member, "rb"))
        yield stream, info.st_size
        after = os.fstat(stream.fileno())
        named = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
        if (after.st_dev, after.st_ino) != (named.st_dev, named.st_ino) or (
            after.st_size,
            after.st_mtime_ns,
        ) != (info.st_size, info.st_mtime_ns):
            raise CompletionFileError(f"Completion file changed while open: {relative}")


def verify_completion_files(
    root: Path, binding: dict, *, checkpoint_model: bool = False,
) -> None:
    """Rehash the producer-attested immutable byte closure before delivery."""
    try:
        files = binding["files"]
        if not root.is_absolute() or not isinstance(files, list) or not files:
            raise CompletionFileError("Completion requires an absolute root and file evidence.")
        store = ImmutableArtifactBlobProvider(root)
        slots = _checkpoint_slot_paths(root, binding) if checkpoint_model else {}
        ignored = {path.as_posix() for name, path in slots.items() if name != "model"}
        retained = {path.as_posix() for name, path in slots.items() if name == "model"}
        paths = set()
        for item in files:
            relative = item["path"]
            if relative in paths or type(item["size_bytes"]) is not int:
                raise CompletionFileError("Invalid or duplicate completion file evidence.")
            paths.add(relative)
            if relative in ignored:
                continue
            digest = item["sha256"]
            canonical = content_object_relative_path(digest).as_posix()
            if relative == canonical or relative in retained:
                ref = ContentObjectRef((digest, item["size_bytes"]))
                require_sound(store, ref)
                if relative == canonical:
                    store.verify_object(ref, verifier="Host input")
                    continue
            with completion_file(root, relative) as (stream, size):
                if (
                    size != item["size_bytes"]
                    or hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]
                ):
                    raise CompletionFileError(f"Completion file changed: {relative}")
    except CompletionFileError:
        raise
    except (KeyError, TypeError, OSError, ValueError) as error:
        raise CompletionFileError(f"Cannot verify completion files: {error}") from error
