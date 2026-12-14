"""What a Store's refs are and what each names: the one reading of a ref's value, below the record and the liveness."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import stat

from feedbax.contracts.artifact_custody import (
    CONTENT_MANIFEST_REF_SCHEMA_ID,
    ContentManifestRef,
    ContentObjectRef,
    ContentRetentionTarget,
    ContentTreeRef,
)
from feedbax.contracts.dataset import DatasetProductRef
from feedbax.contracts.effective_success import read_attempt_ref
from feedbax.contracts.store_closure import (
    STORE_CLOSURE_REF_SCHEMA,
    ReceiptRoot,
    StoreClosureRef,
    read_store_closure_ref,
)
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider,
    _manifest_reference_key,
    _read_store_document,
)
from feedbax.persistence.committed import ATTEMPT_REFS


def object_target(ref: ContentObjectRef) -> ContentRetentionTarget:
    return ContentRetentionTarget(ref_kind="object", object=ref)


def store_files(directory: Path) -> Iterator[Path]:
    """Every file under ``directory``, in name order; nothing when it is absent."""
    try:
        mode = directory.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        raise ValueError(f"expected a directory at {directory}")
    for path in sorted(directory.iterdir()):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            yield from store_files(path)
        else:
            yield path


def ref_files(store: ImmutableArtifactBlobProvider) -> Iterator[tuple[str, Path]]:
    """Every ref of the Store, by name: every file under its refs but a dot-file, such as an atomic write's, or one
    under a dot-folder, which are no refs."""
    root = store.root / "refs"
    for path in store_files(root):
        name = path.relative_to(root).as_posix()
        if not any(part.startswith(".") for part in name.split("/")):
            yield name, path


def read_ref_file(store: ImmutableArtifactBlobProvider, name: str, path: Path) -> tuple[bytes, dict]:
    if path != store._ref_path(name) or (record := _read_store_document(path)) is None:
        raise ValueError("ref changed while being read")
    return record


@dataclass(frozen=True)
class RefNames:
    """What one ref names, whatever the form of its value: a Store closure selection, or the targets of an older
    form. An attempt ref names its receipt and holds nothing."""

    selection: StoreClosureRef | None = None
    targets: tuple[ContentRetentionTarget, ...] = ()
    held: bool = True
    accepted: datetime | None = None
    """When an attempt ref's result was first accepted here."""
    array: DatasetProductRef | None = None
    gaps: tuple[str, ...] = ()
    """What the liveness cannot say about this ref's form."""


def ref_names(name: str, value: dict) -> RefNames:
    """What the ref ``name`` with ``value`` names; raises when its value has no known form. A run ref holds its
    result with its ancestry, unless an import wrote it, which holds the selection it imported."""
    if name.startswith(f"{ATTEMPT_REFS}/"):
        attempt = read_attempt_ref(value)
        return RefNames(StoreClosureRef(roots=(ReceiptRoot(receipt=attempt.receipt),)), held=False, accepted=attempt.accepted)
    if value.get("schema_version") == STORE_CLOSURE_REF_SCHEMA:
        selection = read_store_closure_ref(value)
        if name.startswith("runs/") and not selection.imported:
            selection = selection.model_copy(update={"include_ancestry": True})
        return RefNames(selection)
    gaps = [f"ref {name}: plan or result root contract is unavailable"] if name == "plan" or name.startswith("runs/") else []
    if value.keys() == {"content", "descriptor_sha256"}:
        dataset = DatasetProductRef.model_validate(value)
        return RefNames(targets=(object_target(dataset.object_ref),), array=dataset, gaps=tuple(gaps))
    if value.keys() == {"descriptor"}:
        target = ContentRetentionTarget(ref_kind="tree", tree=ContentTreeRef.model_validate(value))
    elif value.get("schema_id") == CONTENT_MANIFEST_REF_SCHEMA_ID:
        target = ContentRetentionTarget(ref_kind="manifest", manifest=ContentManifestRef.model_validate(value))
        gaps.append(f"ref {name}: typed receipt closure and supersession are unavailable")
    else:
        raise ValueError("no known typed root contract")
    return RefNames(targets=(target,), gaps=tuple(gaps))


def read_manifest_ref(store: ImmutableArtifactBlobProvider, path: Path) -> tuple[bytes, ContentManifestRef]:
    if path != store._manifest_reference_path(path.name) or len(path.name) != 64:
        raise ValueError("unexpected manifest ref path")
    raw = store._read_manifest_reference(path.name, required=True)
    assert raw is not None
    ref = ContentManifestRef.model_validate(strict_json_loads(raw))
    if _manifest_reference_key(ref.kind, ref.id) != path.name:
        raise ValueError("manifest ref does not match its canonical identity")
    return raw, ref
