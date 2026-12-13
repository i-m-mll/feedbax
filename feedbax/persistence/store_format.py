"""The Store's stored format, and its conversion when a Store is opened.

``store.json`` states the format a Store is written in; a Store without one is format 1. A Store below the code's
format is converted once, under the exclusive lock, by one numbered step per change of stored form, each of which ends
by writing its number. A Store above it is refused: a later release wrote it. A new Store is made at the current
format.
"""

from __future__ import annotations

from collections.abc import Callable
import shutil
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import AwareDatetime, Field

from feedbax._atomic import sync_directory

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


STORE_FORMAT = 5
INDEX_REF = "proof/effective-successes-v1"
"""Format 1's success index, which step 2 replaces by one ref per attempt."""


class StoreFormatError(ValueError):
    """The Store cannot be opened at the code's format."""


def store_format(document: dict) -> int:
    """The format ``store.json`` states."""
    value = document.get("format", 1)
    if type(value) is not int or value < 1:
        raise StoreFormatError(f"store.json states no format: {value!r}")
    return value


def open_store(store: ImmutableArtifactBlobProvider) -> None:
    """Convert ``store`` to the current format if it is below it; refuse one above it. A Store opened ``recorded`` is
    never converted: one at another format is refused."""
    from feedbax.persistence.artifact_custody import _read_store_document

    record = _read_store_document(store.root / "store.json")
    if record is None or (found := store_format(record[1])) == STORE_FORMAT:
        return
    if store.recorded:
        raise StoreFormatError(
            f"The Store at {store.root} is in format {found}; this release reads format {STORE_FORMAT}, and converts a "
            "Store only when it is opened for its own project."
        )
    with store._exclusive_lock():
        record = _read_store_document(store.root / "store.json")
        assert record is not None
        found = store_format(record[1])
        if found > STORE_FORMAT:
            raise StoreFormatError(
                f"The Store at {store.root} is in format {found}, which a later release of Feedbax wrote; this "
                f"release reads format {STORE_FORMAT}."
            )
        for step in range(found + 1, STORE_FORMAT + 1):
            _STEPS[step](store)
            _write_format(store, step)


def _write_format(store: ImmutableArtifactBlobProvider, step: int) -> None:
    from feedbax.contracts.artifact_custody import ArtifactBlobContainmentError
    from feedbax.persistence._store_metadata import write_store_metadata
    from feedbax.persistence.artifact_custody import _encode_store_document

    write_store_metadata(
        store.root, store.root / "store.json",
        _encode_store_document({"format": step, "id": store._ensure_stored_id_locked()}),
        error_factory=ArtifactBlobContainmentError,
    )


def _success_index():
    """Format 1's success index, read only by step 2."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.request_refs import ReferenceValue

    class SuccessIndex(ReferenceValue):
        schema_version: str
        authored: dict[str, ContentObjectRef] = Field(default_factory=dict)
        effective: dict[str, ContentObjectRef] = Field(default_factory=dict)
        attempts: dict[str, ContentObjectRef] = Field(default_factory=dict)
        supersession_times: dict[str, AwareDatetime] = Field(default_factory=dict)

    return SuccessIndex


def _finish_retiring(store: ImmutableArtifactBlobProvider, value: dict) -> dict:
    """The index with the entries of an unfinished retirement applied, after its ref edits: a record made before
    results were refs is not replayed once they are. Its files are removed when the retirement is finished."""
    from feedbax.persistence.retirement import unfinished_retirement

    record = unfinished_retirement(store)
    if record is None:
        return value
    updated = {key: dict(value.get(key, {})) for key in ("attempts", "authored", "effective", "supersession_times")}
    for item in (*record.plan.attempts, *record.plan.releases):
        for entry in item.index:
            table = updated[entry.field]
            if table.get(entry.key) == entry.before:
                if entry.after is None:
                    del table[entry.key]
                else:
                    table[entry.key] = entry.after
        for ref in item.refs:
            store.compare_and_swap_ref(ref.name, expected=ref.before, replacement=ref.after)
    return {**value, **updated}


def _accepted(store: ImmutableArtifactBlobProvider, receipt) -> datetime:
    """When a receipt the index kept no time for was accepted: its object's modification time, or now when it is
    absent. A later time only keeps a superseded result longer."""
    try:
        return datetime.fromtimestamp(store.object_path(receipt).stat().st_mtime, UTC)
    except FileNotFoundError:
        return datetime.now(UTC)


def _one_ref_per_attempt(store: ImmutableArtifactBlobProvider) -> None:
    """Step 2: the success index becomes an attempt ref for each attempt and a run ref for each current result.

    Each attempt's ref names its newest receipt, accepted at the time the index kept for that receipt, or else at its
    object's modification time. Each current result's run ref names it; a run ref with no current result in the index
    an import wrote, and is marked so. Then the index is deleted. No object is touched and no receipt is opened."""
    from feedbax.contracts.store_closure import read_store_closure_ref
    from feedbax.persistence.committed import (
        ATTEMPT_REFS, attempt_ref_name, attempt_value, run_receipt, run_ref_name, run_value,
    )

    value = store.read_ref(INDEX_REF)
    if value is None:
        return
    index = _success_index().model_validate(_finish_retiring(store, value))
    for attempt, ref in index.attempts.items():
        when = index.supersession_times.get(ref.sha256) or _accepted(store, ref)
        name = attempt_ref_name(attempt)
        store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=attempt_value(ref, when))
    for request, ref in index.authored.items():
        name = run_ref_name(request)
        current = store.read_ref(name)
        if current is None or run_receipt(read_store_closure_ref(current)).receipt != ref:
            try:
                store.compare_and_swap_ref(name, expected=current, replacement=run_value(ref))
            except (ValueError, OSError) as error:
                raise StoreFormatError(f"The run ref of {request} cannot name its current result: {error}") from error
    runs = store.root / "refs" / "runs"
    for path in sorted(runs.glob("*/*")) if runs.is_dir() else ():
        name = path.relative_to(store.root / "refs").as_posix()
        if path.name not in index.authored and (current := store.read_ref(name)) is not None:
            selection = read_store_closure_ref(current)
            if not selection.imported:
                store.compare_and_swap_ref(
                    name, expected=current, replacement=selection.model_copy(update={"imported": True}).model_dump(
                        mode="json",
                    ),
                )

    attempts = store.root / "refs" / ATTEMPT_REFS
    written = {path.name for path in attempts.iterdir()} if attempts.is_dir() else set()
    if missing := sorted(index.attempts.keys() - written):
        raise StoreFormatError(f"The Store's conversion wrote no attempt ref for {missing[0]}")
    for request, ref in index.authored.items():
        current = store.read_ref(run_ref_name(request))
        if current is None or run_receipt(read_store_closure_ref(current)).receipt != ref:
            raise StoreFormatError(f"The Store's conversion left the run ref of {request} naming another result")

    store.compare_and_swap_ref(INDEX_REF, expected=value, replacement=None)
    proof = store._ref_path(INDEX_REF).parent
    try:
        proof.rmdir()
    except OSError:
        return
    sync_directory(proof.parent)


def _without_retention_index(store: ImmutableArtifactBlobProvider) -> None:
    """Step 3: the retention index, which no longer holds anything, is deleted. No object is touched."""
    shutil.rmtree(store.root / "retention", ignore_errors=True)
    sync_directory(store.root)


def _train_job_entry():
    """Format 3's Train entry, which step 4 replaces by publications."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.base import StrictModel
    from feedbax.contracts.effective_success import Bindings, RequestObject
    from feedbax.persistence.train_job import TrainJobCheckpoint

    class TrainJobEntry(StrictModel):
        attempt: str
        request: RequestObject
        inputs: Bindings
        binding: ContentObjectRef
        checkpoints: tuple[TrainJobCheckpoint, ...] = Field(min_length=1)

    return TrainJobEntry


def _train_publications(store: ImmutableArtifactBlobProvider) -> None:
    """Step 4: each Train entry, which lists every checkpoint of an attempt, becomes one publication per checkpoint.

    A ``jobs/*`` or ``held/*`` ref that names an entry names the publication of the entry's last checkpoint. An
    attempt that resumed another names the publication it resumed from, which its predecessor's ref holds first. The
    objects the entries named are all still held: the entries become unreferenced objects, which a collection removes.
    No receipt is touched. Each ref is checked to list, as publications, the checkpoints its entry listed."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.store_closure import PublicationRoot, read_store_closure_ref
    from feedbax.persistence import train_job
    from feedbax.persistence.canonical_train import StoredTrainBinding

    entry_type = _train_job_entry()
    chains: dict[str, tuple[ContentObjectRef, ...]] = {}
    converting: set[str] = set()

    def entry_of(value: dict):
        first = read_store_closure_ref(value).roots[0]
        if isinstance(first, PublicationRoot):
            return None
        if not isinstance(first, ContentObjectRef):
            raise StoreFormatError("A Train ref names no entry")
        return first, entry_type.model_validate_json(store.get_object(first))

    def resumed(entry) -> ContentObjectRef | None:
        binding = StoredTrainBinding.model_validate_json(store.get_object(entry.binding))
        if binding.collected_resume is not None:
            convert(f"jobs/{binding.collected_resume}")
            job = train_job.read_named_train_job(store, binding.collected_resume)
            if job is None:
                raise StoreFormatError(
                    f"The Train attempt {entry.attempt} resumed {binding.collected_resume}, which the Store lacks"
                )
            return job.ref
        if binding.resume is not None:
            pointer = binding.resume
            convert(f"jobs/{pointer.run_id}")
            try:
                return train_job.published_at(
                    store, pointer.run_id, pointer.transaction_id, pointer.manifest_sha256,
                ).ref
            except ValueError as error:
                raise StoreFormatError(
                    f"The Train attempt {entry.attempt} resumed a checkpoint the Store lacks: {error}"
                ) from error
        return None

    def chain(ref: ContentObjectRef, entry) -> tuple[ContentObjectRef, ...]:
        if (found := chains.get(ref.sha256)) is not None:
            return found
        header = train_job.TrainAttempt(
            attempt=entry.attempt, request=entry.request, inputs=entry.inputs, binding=entry.binding,
            resumed=resumed(entry),
        )
        attempt = train_job.write_attempt_header(store, header)
        previous, written = None, []
        for checkpoint in entry.checkpoints:
            previous = train_job.write_publication(
                store, train_job.TrainPublication(attempt=attempt, previous=previous, checkpoint=checkpoint),
            )
            written.append(previous)
        chains[ref.sha256] = tuple(written)
        listed = tuple(reversed([
            job.recovery for job in train_job.publications(store, previous) if job.attempt == entry.attempt
        ]))
        if listed != entry.checkpoints:
            raise StoreFormatError(
                f"The Store's conversion of the Train attempt {entry.attempt} lists other updates than its entry"
            )
        return chains[ref.sha256]

    def convert(name: str) -> None:
        value = store.read_ref(name)
        if value is None or (found := entry_of(value)) is None:
            return
        if name in converting:
            raise StoreFormatError(f"The Train attempts of {name} resume one another")
        converting.add(name)
        ref, entry = found
        tip = chain(ref, entry)[-1]
        converting.discard(name)
        replacement = train_job.publication_ref(tip).model_dump(mode="json")
        if not store.compare_and_swap_ref(name, expected=value, replacement=replacement):
            raise StoreFormatError(f"The Store ref {name} changed during its conversion")

    for kind in ("jobs", "held"):
        directory = store.root / "refs" / kind
        for path in sorted(directory.iterdir()) if directory.is_dir() else ():
            convert(f"{kind}/{path.name}")


def _request_id_rule():
    """Format 5's rule for request ids, which step 5 restates every stored request by.

    A request states what its run is given: a member a Train or an Evaluate reads, and a light role's one unlabelled
    member, is its reference alone (`given`); a step label's value digests the references of the members the row
    reads, not of every member of its role; a Best candidate is its reference. A request of format 4 states each
    member's key and labels, step labels digested over the role's members, and each Best candidate with its key,
    variant and row (`OldCandidate`)."""
    from feedbax.contracts._request_codec import decode, encode
    from feedbax.contracts.base import StrictModel, sha256_bytes
    from feedbax.contracts.canonical_json import canonical_json_v2_bytes
    from feedbax.contracts.effective_success import Success
    from feedbax.contracts.project_sweep import STEP_LABELS
    from feedbax.contracts.request_identity import (
        _identity_contract, _pins, decode_request, effective_binding_id,
    )
    from feedbax.contracts.request_refs import InputMember, MemberLabel, given
    from feedbax.persistence.request_restatement import Restated

    class OldCandidate(StrictModel):
        """A Best candidate as format 4 stated it."""

        key: str
        variant: str
        row: str
        reference: dict

    def replaced(value, ids):
        if isinstance(value, str):
            return ids.get(value, value)
        if isinstance(value, list):
            return [replaced(item, ids) for item in value]
        if isinstance(value, dict):
            return {key: replaced(item, ids) for key, item in value.items()}
        return value

    def stated(member: dict, ids, candidates: dict[str, str]) -> InputMember:
        reference = replaced(member["reference"], ids)
        if reference.get("$family") == "best_rank" and "group" in reference or any(
            "reference" in item for item in reference.get("candidates", ())
        ):
            olds = [OldCandidate.model_validate(item) for item in reference["candidates"]]
            reference = {key: item for key, item in reference.items() if key != "group"} | {
                "candidates": [candidate.reference for candidate in olds],
            }
            candidates.update((candidate.key, candidate.reference["request_id"]) for candidate in olds)
        return InputMember.model_validate(
            decode(member | {"reference": reference}, InputMember, _identity_contract()["fields"]),
        )

    def relabelled(members: list[InputMember]) -> list[InputMember]:
        """The members a row reads with their step labels digested over those members alone (`_identified`), or
        without them when the row reads one operation output of one producer row (`_labelled`), whose members name
        one request."""
        steps = [{name: label for name, label in member.labels.items() if name in STEP_LABELS} for member in members]
        if all("element" in labels for labels in steps) and len({
            getattr(member.reference, "request_id", None) for member in members
        }) == 1:
            return [
                member.model_copy(update={"labels": {
                    name: label for name, label in member.labels.items() if name not in STEP_LABELS
                }})
                for member in members
            ]
        sharing: dict[tuple[str, str], set[str]] = {}
        for member, labels in zip(members, steps, strict=True):
            reference = canonical_json_v2_bytes(member.reference.model_dump(mode="json")).decode()
            for name, label in labels.items():
                sharing.setdefault((name, label.value_id), set()).add(reference)
        values: dict[tuple[str, str], str] = {}
        taken: dict[tuple[str, str], int] = {}
        for (name, old), references in sharing.items():
            digest = "members-" + sha256_bytes(canonical_json_v2_bytes(sorted(references)))
            taken[name, digest] = taken.get((name, digest), 0) + 1
            values[name, old] = digest if taken[name, digest] == 1 else f"{digest}-{taken[name, digest]}"
        return [
            member.model_copy(update={"labels": member.labels | {
                name: MemberLabel(value_id=values[name, label.value_id]) for name, label in labels.items()
            }})
            for member, labels in zip(members, steps, strict=True)
        ]

    class Rule:
        def restate(self, payload: dict, ids, read_document):
            kind, inputs, keys = payload["kind"], {}, {}
            candidates: dict[str, str] = {}
            for role, members in payload["inputs"].items():
                read = [stated(member, ids, candidates) for member in members]
                if kind not in ("train", "evaluate"):
                    read = relabelled(read)
                new = given(kind, read)
                inputs[role] = [encode(member, InputMember, _pins()) for member in new]
                keys[role] = {old.get("key", "default"): member.key for old, member in zip(members, new, strict=True)}
            spec = payload["spec"]
            if (tasks := spec.get("params", {}).get("best_variant_tasks")) is not None:
                keyed: dict[str, object] = {}
                for key, task in tasks.items():
                    request = candidates[key]
                    if request in keyed and canonical_json_v2_bytes(keyed[request]) != canonical_json_v2_bytes(task):
                        raise StoreFormatError(f"The Best candidates of {request} name different Tasks")
                    keyed[request] = task
                spec = spec | {"params": spec["params"] | {"best_variant_tasks": keyed}}
            data = canonical_json_v2_bytes({"schema": payload["schema"], "kind": kind, "inputs": inputs, "spec": spec})
            if data != canonical_json_v2_bytes(payload) and kind not in ("train", "evaluate") and any(
                name in STEP_LABELS for members in payload["inputs"].values() for member in members
                for name in member.get("labels", {})
            ):
                return "its outputs state its inputs' step labels, which digest its producers' request ids"
            return Restated(data, decode_request(data, read_document).id, keys)

        def effective(self, receipt: dict, request: bytes, read_document) -> str:
            success = Success.model_validate(receipt)
            return effective_binding_id(
                decode_request(request, read_document), success.inputs, excluded=success.excluded,
            )

    return Rule()


def _restated_requests(store: ImmutableArtifactBlobProvider) -> None:
    """Step 5: every stored result is restated under the request id format 5's rule gives it (`_request_id_rule`).

    Outputs are not touched; each old and new id is recorded in the Store (`request_restatement.RECORD_REF`). A light
    result whose inputs carry step labels is left under its old id, since its outputs state those labels' values,
    which digest its producers' old ids; so is every result that reads it. The next Run makes them again."""
    from feedbax.persistence.request_restatement import restate_requests
    from feedbax.persistence.store_refs import ref_files

    done = restate_requests(store, _request_id_rule())
    moved = {old for old, new in done.ids.items() if old != new}
    for name, _ in ref_files(store):
        if (old := name.rpartition("/")[2]) in moved:
            raise StoreFormatError(f"The Store's conversion left the ref {name} of {old}")


_STEPS: dict[int, Callable[[ImmutableArtifactBlobProvider], None]] = {
    2: _one_ref_per_attempt, 3: _without_retention_index, 4: _train_publications, 5: _restated_requests,
}
