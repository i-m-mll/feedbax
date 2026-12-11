"""Transfer and publish exact typed closures between immutable Stores."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import errno
from functools import partial
import os
from pathlib import Path
import stat
import sys
from typing import Literal

from pydantic import Field, JsonValue, TypeAdapter

from feedbax._secure_fs import close_directory_chain, open_directory_chain
from feedbax.contracts.artifact_custody import (
    ArtifactBlobContainmentError,
    ArtifactBlobIntegrityError,
    ContentObjectRef,
    StoreTransferProgress,
)
from feedbax.contracts.base import StrictModel
from feedbax.contracts.effective_success import INDEX_REF, Success, SuccessIndex, decode_success_index
from feedbax.contracts.execution_target import AttemptTarget
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef, read_store_closure_ref
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider,
    content_object_relative_path,
)
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.ssh_store import RemoteStore, SSHStoreConnection as SSHStoreConnection
from feedbax.persistence.train_job import (
    TrainJobEntry, _entry_ref, _job_ref, _origins, _read_entry, _verify_added, _verify_entry,
    advance_train_job, extends, held_train_job_ref, hold_train_job,
)

type StoreEndpoint = ImmutableArtifactBlobProvider | RemoteStore
_INCOMING = ".incoming"


@dataclass(frozen=True)
class StoreSyncResult:
    closure: StoreClosureRef
    cloned: int
    reused: int


class _ClosureSource(StrictModel):
    kind: Literal["closure"] = "closure"
    selection: StoreClosureRef | str


class _SuccessSource(StrictModel):
    kind: Literal["success"] = "success"
    receipt: ContentObjectRef
    attempt: str
    request_id: RequestId
    expected_target: AttemptTarget | None = Field(default=None, exclude_if=lambda target: target is None)


class _TrainSource(StrictModel):
    kind: Literal["train_entry"] = "train_entry"
    attempt: str
    request_id: RequestId
    expected: ContentObjectRef | None = None
    """The exact entry to take, or None for the source's current one."""
    held: ContentObjectRef | None = None
    """The entry the destination holds; its closure is neither listed nor verified again."""


type _Selection = _ClosureSource | _SuccessSource | _TrainSource


class _Inventory(StrictModel):
    closure: StoreClosureRef
    objects: tuple[ContentObjectRef, ...]
    supersession_times: dict[str, datetime] = Field(default_factory=dict)
    custody: dict[str, tuple[ContentObjectRef, ...]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """For a closure, the custody receipts of each attempt it carries, newest first: the destination commits the newest
    as the attempt's entry unless it has one."""

    def custody_index(self) -> SuccessIndex:
        """The carried attempts' newest receipts, as an index a destination walk reads custody from."""
        return SuccessIndex(attempts={attempt: chain[0] for attempt, chain in self.custody.items()})


class _RefUpdate(StrictModel):
    name: str
    expected: StoreClosureRef | None = None


class _PublishRequest(StrictModel):
    inventory: _Inventory
    ref: _RefUpdate
    admit: _SuccessSource | _TrainSource | None = None


def _directory_identity(path: Path | str) -> tuple[int, int]:
    info = Path(path).lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "Expected a Store directory", str(path))
    return info.st_dev, info.st_ino


def _open_directory(path: Path | str, *, create: bool, mode: int = 0o777):
    return open_directory_chain(
        path, create=create, error_factory=ArtifactBlobContainmentError,
        context="Store transfer directory", create_mode=mode,
    )


def _open_destination(source: StoreEndpoint, destination: ImmutableArtifactBlobProvider) -> None:
    close_directory_chain(_open_directory(destination.root, create=True))
    if isinstance(source, RemoteStore):
        return
    source_identity = _directory_identity(source.root)
    destination_identity = _directory_identity(destination.root)
    if source_identity == destination_identity:
        raise ValueError("Store sync requires two distinct Store directories")
    if source_identity[0] != destination_identity[0]:
        raise OSError(errno.EXDEV, "Store sync requires both Stores on the same volume")


@contextmanager
def _locked_store(store: ImmutableArtifactBlobProvider, *, create: bool) -> Iterator[None]:
    identity = _directory_identity(store.root)
    with store._exclusive_lock(create=create):
        if _directory_identity(store.root) != identity:
            raise ValueError(f"Store directory changed while taking its lock: {store.root}")
        yield


def _named_closure(store: ImmutableArtifactBlobProvider, name: str) -> StoreClosureRef:
    value = store.read_ref(name)
    if value is None:
        raise FileNotFoundError(f"Source closure ref is missing: {name}")
    return read_store_closure_ref(value)


def _selected_train(
    store: ImmutableArtifactBlobProvider, closure: StoreClosureRef, selection: _TrainSource,
) -> tuple[TrainJobEntry, TrainJobEntry | None]:
    """The selected entry and the held entry it advances, each read from ``store``."""
    entry = _read_entry(store, closure, selection.attempt, expected=selection.expected)
    if entry.request.id != selection.request_id:
        raise ValueError("Collected Train binding differs from the mirrored request")
    if selection.held is None:
        return entry, None
    held = TrainJobEntry.model_validate_json(store.get_object(selection.held))
    if held.object_ref != selection.held or not extends(entry, held):
        raise ValueError("Collected Train entry does not extend the held entry of its attempt")
    return entry, held


def _inventory(store: ImmutableArtifactBlobProvider, selection: _Selection) -> _Inventory:
    if isinstance(selection, _ClosureSource):
        chosen = selection.selection
        custody = decode_success_index(store.read_ref(INDEX_REF))
        if isinstance(chosen, str):
            closure = _named_closure(store, chosen)
            index = None
        else:
            closure = chosen
            index = custody if any(isinstance(root, ReceiptRoot) for root in closure.roots) else None
        carried: dict[str, tuple[ContentObjectRef, ...]] = {}
        objects = ReceiptClosure(store, index, custody=custody).walk(closure, carried=carried)
        return _Inventory(
            closure=closure, objects=objects, custody=carried,
            supersession_times={
                ref.sha256: when for chain in carried.values() for ref in chain
                if (when := custody.accepted(ref)) is not None
            },
        )

    index = decode_success_index(store.read_ref(INDEX_REF))
    receipts = ReceiptClosure(store, index)
    if isinstance(selection, _SuccessSource):
        committed = receipts.receipt_at(selection.receipt)
        if (committed.attempt, committed.request.id) != (selection.attempt, selection.request_id):
            raise ValueError("Source receipt differs from the expected attempt and request")
        if selection.expected_target is not None and committed.target != selection.expected_target:
            raise ValueError("Source receipt differs from the expected execution target")
        closure = StoreClosureRef(roots=(ReceiptRoot(receipt=selection.receipt),), include_ancestry=True)
        origins = (selection.receipt,)
        objects = ()
    else:
        closure = _named_closure(store, _job_ref(selection.attempt))
        entry, held = _selected_train(store, closure, selection)
        if held is None:
            _verify_entry(store, entry)
            origins = _origins(entry)
            objects = receipts.walk(closure)
        else:
            added = _verify_added(store, entry, held)
            origins = ()
            objects = tuple(
                ref for ref in receipts.walk(StoreClosureRef(roots=added.roots)) if ref.sha256 not in added.held
            )

    by_digest = {ref.sha256: ref for ref in objects}
    times = {}
    for receipt in origins:
        graph = receipts.for_admission(receipt)
        for ref in graph.objects:
            if by_digest.setdefault(ref.sha256, ref) != ref:
                raise ValueError(f"Conflicting object evidence: {ref.sha256}")
        for ref, result in graph.receipts:
            if result.supersedes is not None:
                if (when := index.accepted(ref)) is None:
                    raise KeyError(ref.sha256)
                times[ref.sha256] = when
    return _Inventory(
        closure=closure, objects=tuple(by_digest[digest] for digest in sorted(by_digest)),
        supersession_times=times,
    )


def _verify_source(store: ImmutableArtifactBlobProvider, objects: tuple[ContentObjectRef, ...]) -> None:
    for ref in objects:
        store.verify_observed_object(ref, verifier="SSH Store transfer source")


def _unchecked(_: _Inventory) -> None:
    return None


@contextmanager
def _transfer[T](
    source: StoreEndpoint, destination: ImmutableArtifactBlobProvider, selection: _Selection,
    check: Callable[[_Inventory], T] = _unchecked,
    *, progress: Callable[[StoreTransferProgress], None] | None = None,
) -> Iterator[tuple[_Inventory, T, int]]:
    """Bring a selection's objects into ``destination`` and hold its lock for admission.

    Yields the inventory, ``check``'s answer under the admission lock, and how many objects were transferred.
    The objects are read, verified and installed without either Store's lock, since a Store's objects are
    immutable; admission takes the destination's lock, asks ``check`` again, and moves the refs. A download from
    another machine also sends its bytes to ``.incoming``. Either asks ``check`` before copying, so that a refused
    selection copies nothing.
    """
    _open_destination(source, destination)
    if not isinstance(source, RemoteStore):
        inventory = source.read_section(partial(_inventory, source, selection))
        destination.read_section(partial(check, inventory), create=True)
        transferred = sum(destination._clone_object_from(source, ref) for ref in inventory.objects)
        with _locked_store(destination, create=True):
            yield inventory, check(inventory), transferred
        return
    inventory = _Inventory.model_validate_json(source.call("inventory", selection))
    destination.read_section(partial(check, inventory), create=True)
    missing = _receive(inventory, destination, prepare=True)
    total_bytes = sum(ref.size_bytes for ref in inventory.objects)
    received = total_bytes - sum(ref.size_bytes for ref in missing)
    remaining = {ref.sha256 for ref in missing}

    def verified(ref: ContentObjectRef) -> None:
        nonlocal received
        if progress is not None and ref.sha256 in remaining:
            remaining.remove(ref.sha256)
            received += ref.size_bytes
            progress(StoreTransferProgress(verified_bytes=received, total_bytes=total_bytes))

    if progress is not None:
        progress(StoreTransferProgress(verified_bytes=received, total_bytes=total_bytes))
    source.connection.copy_objects(source.root, Path(destination.root) / _INCOMING, missing, pull=True)
    _receive(inventory, destination, prepare=False, verified=verified if progress is not None else None)
    with _locked_store(destination, create=True):
        yield inventory, check(inventory), len(missing)


def _incoming_path(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> Path:
    return Path(store.root) / _INCOMING / content_object_relative_path(ref.sha256)


def _receive(
    inventory: _Inventory, store: ImmutableArtifactBlobProvider, *, prepare: bool,
    verified: Callable[[ContentObjectRef], None] | None = None,
) -> tuple[ContentObjectRef, ...]:
    """Adopt completed staged files, returning only objects still needed."""
    missing = []
    for ref in inventory.objects:
        if _adopt(store, ref, prepare=prepare):
            if verified is not None:
                verified(ref)
        else:
            missing.append(ref)
    return tuple(missing)


def _adopt(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, *, prepare: bool) -> bool:
    """Install ``ref`` from its staged file unless it is installed already; False when nothing is staged.

    Concurrent transfers share ``.incoming`` without the Store lock: another may install the same object and
    remove its staged file, or download it again over the staged path, while this one reads it. Either is seen
    as the staged file changing or vanishing; the object is then installed, or the path holds a new file to read.
    """
    staged = _incoming_path(store, ref)
    while True:
        if _installed(store, ref):
            _remove_incoming(staged)
            return True
        opened = _file_identity(staged)
        try:
            store._store_file(staged, sha256=ref.sha256, size_bytes=ref.size_bytes)
        except (FileNotFoundError, ArtifactBlobIntegrityError) as error:
            if _installed(store, ref):
                _remove_incoming(staged)
                return True
            if (current := _file_identity(staged)) is not None and current != opened:
                continue
            if isinstance(error, ArtifactBlobIntegrityError):
                _remove_incoming(staged)
                raise
            if not prepare:
                raise
            close_directory_chain(_open_directory(staged.parent, create=True, mode=0o700))
            return False
        _remove_incoming(staged)
        return True


def _installed(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> bool:
    if not store._reuse_object(ref, store._replacement_validator(ref)):
        return False
    with store._exclusive_lock():
        store._settle_install(ref)
    return True


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        found = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return found.st_dev, found.st_ino


def _remove_incoming(staged: Path) -> None:
    try:
        records = _open_directory(staged.parent, create=False)
    except FileNotFoundError:
        return
    try:
        os.unlink(staged.name, dir_fd=records[-1][1])
    except FileNotFoundError:
        pass
    finally:
        close_directory_chain(records)


def _ref_before(
    store: ImmutableArtifactBlobProvider, closure: StoreClosureRef, update: _RefUpdate,
) -> dict[str, JsonValue] | None:
    if update.name == INDEX_REF or update.name.startswith("runs/"):
        raise ValueError("Store sync cannot publish successful results without admission")
    current = store.read_ref(update.name)
    previous = update.expected.model_dump(mode="json") if update.expected is not None else None
    if current != closure.model_dump(mode="json") and current != previous:
        raise ValueError(f"Destination closure ref changed: {update.name}")
    return current


def _publish(
    store: ImmutableArtifactBlobProvider, inventory: _Inventory, update: _RefUpdate,
    current: dict[str, JsonValue] | None,
) -> None:
    if not store.compare_and_swap_ref(
        update.name, expected=current, replacement=inventory.closure.model_dump(mode="json")
    ):
        raise ValueError(f"Destination closure ref changed: {update.name}")


def _verify_closure(store: ImmutableArtifactBlobProvider, inventory: _Inventory) -> None:
    if ReceiptClosure(store, custody=inventory.custody_index()).walk(inventory.closure) != inventory.objects:
        raise ValueError("Transferred inventory differs from its exact Store closure")


def sync_store(
    source: StoreEndpoint,
    destination: StoreEndpoint,
    selection: StoreClosureRef | str,
    *,
    destination_ref: str,
    expected: StoreClosureRef | None = None,
) -> StoreSyncResult:
    """Publish a verified closure from committed receipts or a named packet ref."""
    selected = _ClosureSource(selection=selection)
    update = _RefUpdate(name=destination_ref, expected=expected)
    if isinstance(destination, RemoteStore):
        if isinstance(source, RemoteStore):
            raise ValueError("Store transfer requires one local endpoint")
        inventory, transferred = _push(source, destination, selected, update)
    else:
        with _transfer(
            source, destination, selected, lambda inventory: _ref_before(destination, inventory.closure, update),
        ) as (inventory, current, transferred):
            if isinstance(source, RemoteStore):
                _verify_closure(destination, inventory)
            SuccessView(destination).adopt_custody(inventory.custody, inventory.supersession_times)
            _publish(destination, inventory, update, current)
    return StoreSyncResult(inventory.closure, transferred, len(inventory.objects) - transferred)


def _push(
    source: ImmutableArtifactBlobProvider, destination: RemoteStore, selection: _Selection,
    update: _RefUpdate,
) -> tuple[_Inventory, int]:
    inventory = source.read_section(partial(_inventory, source, selection))
    request = _PublishRequest(
        inventory=inventory, ref=update, admit=selection if not isinstance(selection, _ClosureSource) else None,
    )
    missing = TypeAdapter(tuple[ContentObjectRef, ...]).validate_json(destination.call("missing", request))
    object_refs = {ref.sha256: ref for ref in inventory.objects}
    if len({ref.sha256 for ref in missing}) != len(missing) or any(
        object_refs.get(ref.sha256) != ref for ref in missing
    ):
        raise ValueError("Destination asked for objects outside the exact Store closure")
    _verify_source(source, missing)
    destination.connection.copy_objects(Path(source.root), destination.root / _INCOMING, missing, pull=False)
    destination.call("publish", request)
    return inventory, len(missing)


def deliver_success(
    source: ImmutableArtifactBlobProvider, destination: RemoteStore, receipt: ContentObjectRef,
    *, attempt: str, request_id: RequestId,
) -> StoreSyncResult:
    """Push a committed result with its ancestry and admit it at ``destination`` with its original receipt identity."""
    selection = _SuccessSource(receipt=receipt, attempt=attempt, request_id=request_id)
    inventory, transferred = _push(source, destination, selection, _RefUpdate(name=f"packets/{receipt.sha256}"))
    return StoreSyncResult(inventory.closure, transferred, len(inventory.objects) - transferred)


def deliver_train_job(
    source: ImmutableArtifactBlobProvider, destination: RemoteStore, entry: ContentObjectRef,
    *, attempt: str, request_id: RequestId,
) -> StoreSyncResult:
    """Push an attempt's exact entry, with what it was bound to, and admit it at ``destination`` for Resume there."""
    selection = _TrainSource(attempt=attempt, request_id=request_id, expected=entry)
    inventory, transferred = _push(source, destination, selection, _RefUpdate(name=_job_ref(attempt)))
    return StoreSyncResult(inventory.closure, transferred, len(inventory.objects) - transferred)


def import_packet(
    packet: ImmutableArtifactBlobProvider,
    destination: ImmutableArtifactBlobProvider,
    *, packet_ref: str, name: str,
) -> StoreSyncResult:
    """Transfer and admit one exact receipt selection without a Host job."""
    selection = _ClosureSource(selection=packet_ref)
    update = _RefUpdate(name=f"packets/{name}")
    with _transfer(
        packet, destination, selection, lambda inventory: _ref_before(destination, inventory.closure, update),
    ) as (inventory, current, transferred):
        (root,) = inventory.closure.roots
        if not isinstance(root, ReceiptRoot):
            raise ValueError("A receipt packet must name an exact receipt")
        receipt = ReceiptClosure(packet).receipt_at(root.receipt)
        SuccessView(destination).admit_collected(
            root.receipt, attempt=receipt.attempt, request_id=receipt.request.id,
            supersession_times=inventory.supersession_times, promote=True, selection=inventory.closure,
            custody=inventory.custody,
        )
        _publish(destination, inventory, update, current)
    return StoreSyncResult(inventory.closure, transferred, len(inventory.objects) - transferred)


def collect_success(
    source: StoreEndpoint,
    destination: ImmutableArtifactBlobProvider,
    receipt: ContentObjectRef,
    *,
    attempt: str,
    request_id: RequestId,
    expected_target: AttemptTarget | None = None,
    verify: Callable[[Success], None] | None = None,
    progress: Callable[[StoreTransferProgress], None] | None = None,
) -> PublishedSuccess:
    """Transfer and admit an accepted result with its original receipt identity."""
    return _collect_success(
        source, destination, receipt, attempt, request_id,
        promote=True, expected_target=expected_target, verify=verify,
        progress=progress,
    )


def collect_success_evidence(
    source: StoreEndpoint,
    destination: ImmutableArtifactBlobProvider,
    receipt: ContentObjectRef,
    *,
    attempt: str,
    request_id: RequestId,
) -> PublishedSuccess:
    """Collect a producer by attempt, preserving the destination's current results."""
    return _collect_success(source, destination, receipt, attempt, request_id, promote=False)


def _collect_success(
    source: StoreEndpoint,
    destination: ImmutableArtifactBlobProvider,
    receipt: ContentObjectRef,
    attempt: str,
    request_id: RequestId,
    *,
    promote: bool,
    expected_target: AttemptTarget | None = None,
    verify: Callable[[Success], None] | None = None,
    progress: Callable[[StoreTransferProgress], None] | None = None,
) -> PublishedSuccess:
    selection = _SuccessSource(
        receipt=receipt, attempt=attempt, request_id=request_id, expected_target=expected_target,
    )
    with _transfer(source, destination, selection, progress=progress) as (inventory, _, _):
        if verify is not None:
            verify(ReceiptClosure(destination).receipt_at(receipt))
        return SuccessView(destination).admit_collected(
            receipt, attempt=attempt, request_id=request_id,
            supersession_times=inventory.supersession_times, promote=promote,
            expected_target=expected_target,
        )


def _collect_train_job(
    source: StoreEndpoint, destination: ImmutableArtifactBlobProvider,
    *, attempt: str, request_id: RequestId, expected: ContentObjectRef | None,
    progress: Callable[[StoreTransferProgress], None] | None = None,
) -> TrainJobEntry:
    """Advance a Train attempt's Resume custody from the entry ``destination`` holds."""
    held = held_train_job_ref(destination, attempt)
    selection = _TrainSource(attempt=attempt, request_id=request_id, expected=expected, held=held)

    def already_held(inventory: _Inventory) -> bool:
        return _entry_ref(inventory.closure, selection.expected) == held_train_job_ref(destination, attempt)

    with _transfer(source, destination, selection, already_held, progress=progress) as (inventory, held_now, _):
        ref = _entry_ref(inventory.closure, selection.expected)
        if held_now:
            return _selected_train(destination, inventory.closure, selection)[0]
        entry = _admit_train_entry(destination, inventory, selection)
        if entry.object_ref != ref:
            raise ValueError("Collected Train entry differs from its source closure")
        hold_train_job(destination, entry)
        return entry


def _admit_train_entry(
    store: ImmutableArtifactBlobProvider, inventory: _Inventory, selection: _TrainSource,
) -> TrainJobEntry:
    """Admit the results a transferred entry was bound to, unless it extends a held entry, then advance to it."""
    entry, previous = _selected_train(store, inventory.closure, selection)
    if previous is None:
        receipts = ReceiptClosure(store)
        for origin in _origins(entry):
            receipt = receipts.receipt_at(origin)
            SuccessView(store).admit_collected(
                origin, attempt=receipt.attempt, request_id=receipt.request.id,
                supersession_times=inventory.supersession_times, promote=False,
            )
    advance_train_job(store, entry)
    return entry


def _serve(operation: str, root: Path, raw: bytes) -> bytes:
    store = ImmutableArtifactBlobProvider(root)
    if operation == "inventory":
        selection = TypeAdapter(_Selection).validate_json(raw)
        inventory = store.read_section(partial(_inventory, store, selection))
        _verify_source(store, inventory.objects)
        return inventory.model_dump_json().encode()
    if operation not in {"missing", "publish"}:
        raise ValueError(f"Unknown Store transfer operation: {operation!r}")
    request = _PublishRequest.model_validate_json(raw)
    close_directory_chain(_open_directory(store.root, create=True, mode=0o700))
    store.read_section(partial(_ref_before, store, request.inventory.closure, request.ref), create=True)
    missing = _receive(request.inventory, store, prepare=operation == "missing")
    if operation == "missing":
        return TypeAdapter(tuple[ContentObjectRef, ...]).dump_json(missing)
    with store._exclusive_lock():
        current = _ref_before(store, request.inventory.closure, request.ref)
        if (admitted := request.admit) is None:
            _verify_closure(store, request.inventory)
            SuccessView(store).adopt_custody(request.inventory.custody, request.inventory.supersession_times)
        elif isinstance(admitted, _TrainSource):
            _admit_train_entry(store, request.inventory, admitted)
            return b""
        else:
            SuccessView(store).admit_collected(
                admitted.receipt, attempt=admitted.attempt, request_id=admitted.request_id,
                supersession_times=request.inventory.supersession_times, promote=True,
            )
        _publish(store, request.inventory, request.ref, current)
        return b""


if __name__ == "__main__":
    _operation, _root = sys.argv[1:]
    sys.stdout.buffer.write(_serve(_operation, Path(_root), sys.stdin.buffer.read()))
