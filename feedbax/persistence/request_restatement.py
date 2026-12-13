"""Restating a Store's results under new request ids, for a conversion of the Store's format when the rule for request
ids changes (Store format 5).

A request id is stated in its request object, in the records of its results (receipts, a Train's attempt header and
publications, its checkpoint manifests and binding, an Evaluate's manifest), in the records of every reader, and in the
names of refs. Every record is filed under the digest of its bytes, so a record that states an old id, or names a
restated record, is itself restated: written again with the new id and the new digests, which changes its own digest
in turn. The conversion is therefore one pass over the records the Store's refs reach, producers first:

- a request object is restated by the conversion's rule (`RequestRule`), which gives its new bytes, its new id, and
  for each role the new key of each old member key;
- a receipt and a Train attempt header state their inputs' member keys, which follow the request's; a receipt's
  effective binding id is recomputed from its restated request;
- a Train checkpoint manifest's state digest, which its pointer states, is recomputed from the restated manifest;
- every other record has each old id and old digest it states replaced.

No output is touched, even one that states a request id, as a figure drawn before format 5 states the Evaluates
it read: such a figure reads as out of date and is drawn again. The files
an attempt keeps outside the objects (its checkpoint directory, its run manifest, a manifest reference) are rewritten in
place the same way, and then every ref: a run ref moves to its new request's name. A request the rule leaves, and every
record that states it, is left whole under its old id. What was restated and left is recorded in the Store, under
`RECORD_REF`.

The pass is deterministic, so a conversion stopped part way is run again from the start: what it wrote is written
again with the same bytes, and a ref it already moved names records that state no old id.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from graphlib import TopologicalSorter
import json
from pathlib import Path
import re
from typing import Any, Protocol

from feedbax._atomic import write_bytes_atomic
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v1_bytes, canonical_json_v2_bytes
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.store_refs import ref_files

REQUEST_ID = re.compile(r"(train|evaluate|analyze|synthesize|render|report):[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_EFFECTIVE = re.compile(r"effective:[0-9a-f]{64}")
RECEIPT_SCHEMA = "feedbax.proof.effective-success.v2"
CHECKPOINT_MANIFEST_SCHEMA = "feedbax.method_checkpoint.v1"
RECORD_REF = "conversions/request-ids"
"""The ref naming the record of each converted request's old and new id, and of each request left."""
_RECORD_SCHEMA = "feedbax.request_id_conversion.v1"
_LARGEST_RECORD = 64 * 2**20
"""No record is this large; an object this large is an output, which is never read."""
_ATTEMPT_FILES = ("checkpoints", "manifests", "references")
"""The Store's folders of files that are not objects: each Train attempt's checkpoint directory and run manifest, and
each manifest reference."""

type Json = Any
type KeyMap = dict[str, dict[str, str]]
"""For each role, the new key of each old member key."""


@dataclass(frozen=True)
class Restated:
    """A request object as the new rule states it."""

    data: bytes
    id: str
    keys: KeyMap


class RequestRule(Protocol):
    """How one change of the rule for request ids restates a stored request and recomputes what derives from it."""

    def restate(self, payload: dict, ids: Mapping[str, str], read_document: Callable[[str], bytes]) -> Restated | str:
        """The request ``payload`` states under the new rule, with every producer id already in ``ids``; or why it
        is left under its old id."""
        ...

    def effective(self, receipt: dict, request: bytes, read_document: Callable[[str], bytes]) -> str:
        """The effective binding id of ``receipt``, whose request and inputs are already restated, and whose request
        object's bytes are ``request``."""
        ...


@dataclass
class _Record:
    path: Path
    value: Json
    data: bytes


@dataclass
class Conversion:
    """What a conversion restated: each request's old and new id, and each request left with why."""

    ids: dict[str, str] = field(default_factory=dict)
    left: dict[str, str] = field(default_factory=dict)
    objects: dict[str, ContentObjectRef] = field(default_factory=dict)
    """Each restated record's new ref, by its old digest."""
    strings: dict[str, str] = field(default_factory=dict)
    """Each old id, digest and effective binding id a record may state, with its new one."""
    keys: dict[str, KeyMap] = field(default_factory=dict)
    """Each restated request's member keys, by its old id."""


class _Pass:
    def __init__(self, store: ImmutableArtifactBlobProvider, rule: RequestRule) -> None:
        self.store = store
        self.rule = rule
        self.records: dict[str, _Record] = {}
        self.leaves: set[str] = set()
        self.requests: dict[str, str] = {}
        """Each request id's object digest, from the records that name the object with its id."""
        self.effective: dict[str, set[str]] = {}
        """The receipts stating each effective binding id: every attempt of one request with one binding states it."""
        self.states: dict[str, str] = {}
        self.outputs: set[str] = set()
        self.done = Conversion()

    def object_path(self, digest: str) -> Path:
        return self.store.root / content_object_relative_path(digest)

    def read_document(self, digest: str) -> bytes:
        return self.object_path(digest).read_bytes()

    def record(self, digest: str) -> _Record | None:
        """The record ``digest`` names, read once; nothing for an object that is no record or is absent."""
        if digest in self.records:
            return self.records[digest]
        if digest in self.leaves:
            return None
        path = self.object_path(digest)
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            self.leaves.add(digest)
            return None
        value = None
        if size <= _LARGEST_RECORD:
            with path.open("rb") as file:
                if file.read(1) in (b"{", b"["):
                    data = path.read_bytes()
                    try:
                        value = strict_json_loads(data)
                    except ValueError:
                        value = None
        if not isinstance(value, dict):
            self.leaves.add(digest)
            return None
        found = self.records[digest] = _Record(path, value, data)
        self._index(digest, value)
        return found

    def _index(self, digest: str, value: dict) -> None:
        for item in _dicts(value):
            if item.keys() == {"id", "object", "documents"} and isinstance(item["id"], str) and REQUEST_ID.fullmatch(
                item["id"],
            ):
                self.requests[item["id"]] = item["object"][0]
        if value.get("schema_version") == RECEIPT_SCHEMA:
            self.effective.setdefault(value["effective"], set()).add(digest)
            for items in value["products"].values():
                self.outputs.update(item["content"]["sha256"] for item in items)
        if value.get("schema_version") == CHECKPOINT_MANIFEST_SCHEMA:
            self.states[_checkpoint_state(value)] = digest

    def reach(self, roots: Iterator[Json]) -> None:
        """Read every record the values in ``roots`` reach."""
        waiting = [digest for value in roots for digest in _digests(value)]
        while waiting:
            found = self.record(waiting.pop())
            if found is not None:
                waiting.extend(digest for digest in _digests(found.value) if digest not in self.records)

    def edges(self, value: Json) -> set[str]:
        """The records ``value`` names: by digest, by request id, by checkpoint state, or, unless it is a receipt,
        which states only its own, by effective binding id."""
        named = set()
        receipt = value.get("schema_version") == RECEIPT_SCHEMA
        for text in _strings(value):
            if _DIGEST.fullmatch(text):
                named.add(self.states.get(text, text))
            elif REQUEST_ID.fullmatch(text):
                named.add(self.requests.get(text, text))
            elif not receipt and _EFFECTIVE.fullmatch(text):
                named.update(self.effective.get(text, ()))
        return {item for item in named if item in self.records}

    def run(self) -> None:
        order = TopologicalSorter({digest: self.edges(record.value) - {digest} for digest, record in self.records.items()})
        objects = {object_digest: request for request, object_digest in self.requests.items()}
        for digest in order.static_order():
            record = self.records[digest]
            if digest in self.outputs:
                continue
            if (left := self._left(record.value)) is not None:
                if digest in objects:
                    self.done.left[objects[digest]] = left
                continue
            if digest in objects and _is_request(record.value):
                self._request(digest, objects[digest], record)
            else:
                self._restate(digest, record)

    def _left(self, value: Json) -> str | None:
        """Why a record is left: it states a request that is left, or one the Store holds no request object of."""
        for text in _strings(value):
            if REQUEST_ID.fullmatch(text):
                if text in self.done.left:
                    return f"it reads {text}, which is left"
                if text not in self.requests:
                    return f"it reads {text}, whose request is not in the Store"
        return None

    def _request(self, digest: str, old: str, record: _Record) -> None:
        restated = self.rule.restate(record.value, self.done.ids, self.read_document)
        if isinstance(restated, str):
            self.done.left[old] = restated
            return
        self.done.ids[old] = restated.id
        self.done.keys[old] = restated.keys
        self.done.strings[old] = restated.id
        self._write(digest, record, restated.data)

    def _restate(self, digest: str, record: _Record) -> None:
        value = _substituted(record.value, self.done)
        if value.get("schema_version") == RECEIPT_SCHEMA:
            value = _receipt_keys(value, self.done.keys.get(record.value["request"]["id"], {}), self.done)
            if value != record.value:
                request = self.read_document(value["request"]["object"][0])
                value["effective"] = self.rule.effective(value, request, self.read_document)
                self.done.strings[record.value["effective"]] = value["effective"]
        elif _is_attempt_header(value):
            value["inputs"] = _bound_keys(value["inputs"], self.done.keys.get(record.value["request"]["id"], {}))
        if value == record.value:
            return
        if value.get("schema_version") == CHECKPOINT_MANIFEST_SCHEMA:
            self.done.strings[_checkpoint_state(record.value)] = _checkpoint_state(value)
        self._write(digest, record, _encoded_like(record.data, record.value, value))

    def _write(self, digest: str, record: _Record, data: bytes) -> None:
        if digest in self.outputs:
            raise ValueError(f"The conversion would change the output {digest}")
        if data == record.data:
            return
        ref = self.store.store_object(data)
        self.done.objects[digest] = ref
        self.done.strings[digest] = ref.sha256


def restate_requests(store: ImmutableArtifactBlobProvider, rule: RequestRule) -> Conversion:
    """Restate every result of ``store`` by ``rule``, record what was converted, and move every ref to the restated
    records. The caller holds the Store's exclusive lock."""
    work = _Pass(store, rule)
    refs = {name: store.read_ref(name) for name, _ in ref_files(store) if name != RECORD_REF}
    files = list(_attempt_files(store))
    work.reach(iter([*refs.values(), *(strict_json_loads(path.read_bytes()) for path in files)]))
    work.run()
    done = work.done
    _record(store, done)
    for path in files:
        _rewrite_file(store, path, done)
    for name, value in refs.items():
        _move_ref(store, name, value, done, work)
    return done


def _record(store: ImmutableArtifactBlobProvider, done: Conversion) -> None:
    """Write the record of what was converted, with what an earlier run of the conversion recorded."""
    previous = store.read_ref(RECORD_REF)
    earlier = read_conversion(store)
    converted = earlier.ids | done.ids
    left = {request: reason for request, reason in (earlier.left | done.left).items() if request not in converted}
    ref = store.store_object(canonical_json_v2_bytes({
        "schema_version": _RECORD_SCHEMA,
        "converted": [{"old": old, "new": new} for old, new in sorted(converted.items())],
        "left": [{"request": request, "reason": reason} for request, reason in sorted(left.items())],
        "at": datetime.now(UTC).isoformat(),
    }))
    store.compare_and_swap_ref(
        RECORD_REF, expected=previous, replacement=StoreClosureRef(roots=(ref,)).model_dump(mode="json"),
    )


def read_conversion(store: ImmutableArtifactBlobProvider) -> Conversion:
    """What the Store's record states was converted: each request's new id by its old, and each request left with
    why."""
    value = store.read_ref(RECORD_REF)
    if value is None:
        return Conversion()
    record = strict_json_loads(store.get_object(StoreClosureRef.model_validate(value).roots[0]))
    return Conversion(
        ids={item["old"]: item["new"] for item in record["converted"]},
        left={item["request"]: item["reason"] for item in record["left"]},
    )


def _move_ref(store: ImmutableArtifactBlobProvider, name: str, value: Json, done: Conversion, work: _Pass) -> None:
    replacement = value if work._left(value) is not None else _substituted(value, done)
    renamed = "/".join(done.ids.get(part, part) for part in name.split("/"))
    if renamed == name:
        if replacement != value and not store.compare_and_swap_ref(name, expected=value, replacement=replacement):
            raise ValueError(f"The Store ref {name} changed during its conversion")
        return
    current = store.read_ref(renamed)
    if current is not None and current != replacement:
        if not name.startswith("runs/"):
            raise ValueError(f"The conversion moves {name} to {renamed}, which names another record")
        replacement = _newest(store, current, replacement)
    if not store.compare_and_swap_ref(renamed, expected=current, replacement=replacement):
        raise ValueError(f"The Store ref {renamed} changed during its conversion")
    store.compare_and_swap_ref(name, expected=value, replacement=None)


def _newest(store: ImmutableArtifactBlobProvider, one: Json, other: Json) -> Json:
    """Of two run refs that name results of one request, which two old requests became, the one accepted last."""
    from feedbax.contracts.effective_success import read_success_object
    from feedbax.contracts.store_closure import read_store_closure_ref
    from feedbax.persistence.committed import CommittedResults, run_receipt

    committed = CommittedResults(store)

    def accepted(value: Json) -> datetime:
        receipt = run_receipt(read_store_closure_ref(value)).receipt
        attempt = read_success_object(receipt, store.get_object).attempt
        return committed.accepted(attempt) or datetime.min.replace(tzinfo=UTC)

    return max((one, other), key=accepted)


def _attempt_files(store: ImmutableArtifactBlobProvider) -> Iterator[Path]:
    for folder in _ATTEMPT_FILES:
        for path in sorted((store.root / folder).rglob("*")) if (store.root / folder).is_dir() else ():
            if path.is_file() and path.name[:1] != "." and path.suffix in ("", ".json"):
                with path.open("rb") as file:
                    if file.read(1) == b"{":
                        yield path


def _rewrite_file(store: ImmutableArtifactBlobProvider, path: Path, done: Conversion) -> None:
    """Rewrite a file kept outside the objects: as its object's restatement when it is a copy of one, else with each
    old id and digest it states replaced."""
    data = path.read_bytes()
    if (ref := done.objects.get(sha256_bytes(data))) is not None:
        replacement = store.get_object(ref)
    else:
        value = strict_json_loads(data)
        if any(REQUEST_ID.fullmatch(text) and text in done.left for text in _strings(value)):
            return
        replacement = _encoded_like(data, value, _substituted(value, done))
    if replacement != data:
        write_bytes_atomic(path, replacement)


def _substituted(value: Json, done: Conversion) -> Json:
    """``value`` with each old id and digest it states replaced, and each object it names by digest and size named
    by its restatement's."""
    if isinstance(value, str):
        return done.strings.get(value, value)
    if isinstance(value, list):
        if len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int and value[0] in done.objects:
            ref = done.objects[value[0]]
            return [ref.sha256, ref.size_bytes]
        return [_substituted(item, done) for item in value]
    if isinstance(value, dict):
        if isinstance(value.get("sha256"), str) and value["sha256"] in done.objects and "size" in value:
            ref = done.objects[value["sha256"]]
            return {**value, "sha256": ref.sha256, "size": ref.size_bytes}
        return {done.strings.get(key, key): _substituted(item, done) for key, item in value.items()}
    return value


def _bound_keys(inputs: dict, keys: KeyMap) -> dict:
    """Bound members under the keys their request's members now have."""
    return {
        role: [item | {"key": keys.get(role, {}).get(item["key"], item["key"])} for item in items]
        for role, items in inputs.items()
    }


def _receipt_keys(receipt: dict, keys: KeyMap, done: Conversion) -> dict:
    """A receipt with its bound members and its exclusions under the keys their requests' members now have."""
    receipt = receipt | {"inputs": _bound_keys(receipt["inputs"], keys)}
    if excluded := receipt.get("excluded"):
        receipt["excluded"] = {
            role: {keys.get(role, {}).get(key, key): _excluded(product, done) for key, product in members.items()}
            for role, members in excluded.items()
        }
    return receipt


def _excluded(product: dict, done: Conversion) -> dict:
    cause = product["cause"]
    if cause["kind"] != "empty_input":
        return product
    old = next((old for old, new in done.ids.items() if new == product["request"]["id"]), product["request"]["id"])
    keys = done.keys.get(old, {}).get(cause["role"], {})
    return product | {"cause": cause | {"members": {
        keys.get(key, key): _excluded(member, done) for key, member in cause["members"].items()
    }}}


def _checkpoint_state(manifest: dict) -> str:
    """A Train checkpoint manifest's state digest, which its pointer states (`MethodCheckpointManifest.state_sha256`)."""
    state = {
        key: item for key, item in manifest.items()
        if key not in ("transaction_id", "run_id", "final", "validity", "metrics_prefix")
    }
    return sha256_bytes(canonical_json_v2_bytes(state))


_ENCODINGS: tuple[Callable[[Json], bytes], ...] = (
    canonical_json_v2_bytes,
    canonical_json_v1_bytes,
    lambda value: json.dumps(value, separators=(",", ":")).encode(),
    lambda value: (json.dumps(value, indent=2) + "\n").encode(),
)


def _encoded_like(data: bytes, value: Json, replacement: Json) -> bytes:
    """``replacement`` in the encoding ``data`` spells ``value`` in."""
    for encode in _ENCODINGS:
        if encode(value) == data:
            return encode(replacement)
    raise ValueError(f"A record the conversion restates is in no encoding it knows: {data[:200]!r}")


def _is_request(value: dict) -> bool:
    return value.keys() == {"schema", "kind", "inputs", "spec"}


def _is_attempt_header(value: dict) -> bool:
    return {"attempt", "request", "inputs", "binding"} <= value.keys() and "schema_version" not in value


def _strings(value: Json) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)


def _dicts(value: Json) -> Iterator[dict]:
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _dicts(item)


def _digests(value: Json) -> Iterator[str]:
    return (text for text in _strings(value) if _DIGEST.fullmatch(text))

