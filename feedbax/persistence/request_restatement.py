"""Restating a Store's results under new request ids, for a conversion of the Store's format when the rule for request
ids changes (Store format 5).

A request id is stated in its request object, in the records of its results (receipts, a Train's attempt header and
publications, its checkpoint manifests and binding, an Evaluate's manifest), in the records of every reader, in the
names of refs, and, as the value of a step label a request digests from its members' references, in the header of a
dataset its run made. Every record is filed under the digest of its bytes, so a record that states an old id, or names
a restated record, is itself restated: written again with the new id and the new digests, which changes its own digest
in turn. The conversion is therefore one pass over the records the Store's refs reach, producers first:

- a request object is restated by the conversion's rule (`RequestRule`), which gives its new bytes, its new id, for
  each role the new key of each old member key, and the new value of each old step-label value;
- each dataset output of a restated request's results whose header states a step-label value is written again with
  the new values and its arrays' bytes unchanged; the values it may state are its request's and those of every request
  whose outputs its request read;
- a receipt and a Train attempt header state their inputs' member keys, which follow the request's; a receipt's
  effective binding id is recomputed from its restated request;
- a Train checkpoint manifest's state digest, which its pointer states, is recomputed from the restated manifest;
- every other record has each old id and old digest it states replaced.

No other output is opened: the rule leaves a figure or Report whose request id changes, since what it states of its
inputs is drawn, and cannot be read. A not-kept dataset's descriptor object is read only when its request's step-label
values change. The files an attempt keeps outside the objects (its checkpoint directory, its run manifest, a manifest
reference) are rewritten in place the same way, and then every ref: a run ref moves to its new request's name, and a
side run's ref to its record's new id.

The conversion declares every family of refs and every entry of the Store's folder it knows, with what it does to each
(`REF_FAMILIES`, `STORE_ENTRIES`); one it does not know stops it before it writes anything. The Store's history (its
retirement records and its trash) is not read and not changed: a retirement record keeps the ids its results had, and
the conversion's record names each retirement made before it, which is then never restored. An unfinished retirement
stops the conversion.

A request the rule leaves, and every record that states it, is set aside whole under its old id: each ref and attempt
file that states it, or names one of its records, moves under `SET_ASIDE` in the Store's folder, where no reader of
results looks, and every object of those results is held by the closure ref `SET_ASIDE_REF`, a plain list that the
Store's liveness walk reads without decoding a request. A Train attempt's checkpoint directory moves whole. What was
restated and set aside, and why, is recorded in the Store, under `RECORD_REF`. A set-aside result stays until the owner
retires it, with every other result set aside (`feedbax store retire --set-aside`).

The pass is deterministic, so a conversion stopped part way is run again from the start: what it wrote is written
again with the same bytes, and a ref it already moved names records that state no old id.

Each record is read, parsed and walked once, each request is decoded once, and no output is opened but a dataset's
header, so the cost follows the records of the results converted and the bytes of the datasets restated
(`Conversion.tally`).
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from graphlib import TopologicalSorter
import json
from pathlib import Path
import re
import time
from typing import Any, Literal, Protocol, cast

from feedbax._atomic import write_bytes_atomic
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v1_bytes, canonical_json_v2_bytes
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.contracts.store_collection import COLLECTION_PLANS
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.persistence.array_container import open_array_container, restated_container
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.store_journal import JOURNAL
from feedbax.persistence.store_refs import ref_files
from feedbax.persistence.store_snapshot import RETIRED_REFS, RETIRING_REF
from feedbax.persistence.trash import TRASH

REQUEST_ID = re.compile(r"(train|evaluate|analyze|synthesize|render|report):[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
ATTEMPT_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
"""An attempt id, as a ref's name or an attempt file's path states it."""
STEP_LABEL_VALUE = re.compile(r"members-[0-9a-f]{64}(-[0-9]+)?")
"""A step label's value, which digests the references of the members it names (`store_format._request_id_rule`)."""
RECEIPT_SCHEMA = "feedbax.proof.effective-success.v2"
CHECKPOINT_MANIFEST_SCHEMA = "feedbax.method_checkpoint.v1"
SIDE_RUN_SCHEMA = "feedbax.side_run.v1"
RECORD_REF = "conversions/request-ids"
"""The ref naming the record of each converted request's old and new id, and of each request set aside with why."""
SET_ASIDE_REF = "conversions/set-aside"
"""The closure ref holding every object of the results a conversion set aside."""
SET_ASIDE = "conversions/set-aside"
"""The folder of the Store, beside its refs and attempt files, that holds the refs and attempt files of the results a
conversion set aside, each under its path in the Store."""
_RECORD_SCHEMA = "feedbax.request_id_conversion.v1"
_LARGEST_RECORD = 64 * 2**20
"""No record is this large; an object this large is an output, which is never read."""
_ATTEMPT_FILES = ("checkpoints", "manifests", "references")
"""The Store's folders of files that are not objects: each Train attempt's checkpoint directory and run manifest, and
each manifest reference."""

type Family = Literal["results", "packets", "history", "unfinished", "own"]
"""What the conversion does to a family of refs: restates and moves the results it names (``results``), and also stops
if one is set aside (``packets``, receipts of imported or delivered results, several per ref); reads and changes
nothing of the Store's history (``history``); stops (``unfinished``, a retirement not finished); or skips its own
records (``own``)."""
REF_FAMILIES: dict[str, Family] = {
    "runs/": "results", "attempts/": "results", "jobs/": "results", "held/": "results", "checkpoints/": "results",
    "execution/staged/": "results", "execution/checkpoints/": "results", "side-runs/": "results",
    "packets/": "packets", f"{RETIRED_REFS}/": "history", RETIRING_REF: "unfinished", "conversions/": "own",
}
"""Every family of refs the conversion knows, by the prefix of its refs' names, or a ref's whole name."""
STORE_ENTRIES = frozenset((
    "store.json", "artifacts", "refs", *_ATTEMPT_FILES, TRASH, COLLECTION_PLANS, "conversions", "index", "integrity", JOURNAL,
))
"""Every entry of the Store's folder the conversion knows, apart from dot-files: the objects, the refs and the files of
attempts, which it restates; the trash, which is history, the collection plans kept for review, and its own records, which it does not read; the manifest
index, the damage record and the journal, which state no request id it changes."""

type Json = Any
type KeyMap = dict[str, dict[str, str]]
"""For each role, the new key of each old member key."""


@dataclass(frozen=True)
class Restated:
    """A request object as the new rule states it."""

    data: bytes
    id: str
    keys: KeyMap
    values: tuple[tuple[str, str], ...] = ()
    """Each step-label value the old request states, with the value the new one states for it."""
    decoded: Callable[[], object] = lambda: None
    """The rule's decoding of ``data``, made once when first asked for, which it reads again to recompute what derives
    from the request."""


class RequestRule(Protocol):
    """How one change of the rule for request ids restates a stored request and recomputes what derives from it."""

    def restate(
        self, request: str, stored: bytes, payload: dict, read_document: Callable[[str], bytes],
    ) -> Restated | str:
        """The request ``stored`` of the id ``request`` under the new rule, from ``payload``, which is ``stored`` with
        every producer's new id and digest; or why it is left under its old id."""
        ...

    def effective(self, receipt: dict, request: Restated) -> str:
        """The effective binding id of ``receipt``, whose request and inputs are already restated."""
        ...


@dataclass
class Tally:
    """What a conversion read and wrote, by which its cost is known."""

    seconds: dict[str, float] = field(default_factory=dict)
    """The time of each part: reading the records, restating them, the attempt files, the refs."""
    opened: Counter[str] = field(default_factory=Counter)
    """Records opened and parsed, by schema."""
    parsed: Counter[str] = field(default_factory=Counter)
    """Bytes parsed, by schema."""
    requests: int = 0
    """Requests restated."""
    headers: int = 0
    """Dataset headers read."""
    datasets: int = 0
    """Datasets written again with restated headers."""
    copied: int = 0
    """Bytes of the datasets written again."""

    def report(self) -> dict:
        return {
            "seconds": {name: round(value, 3) for name, value in self.seconds.items()},
            "opened": dict(self.opened.most_common()), "parsed_bytes": dict(self.parsed.most_common()),
            "requests_restated": self.requests, "dataset_headers_read": self.headers,
            "datasets_rewritten": self.datasets, "bytes_copied": self.copied,
        }


@dataclass(frozen=True)
class _Record:
    value: dict
    data: bytes
    strings: frozenset[str]
    """Every string the record states, keys included, collected in the one walk of it."""
    digests: frozenset[str]
    ids: frozenset[str]
    """The request ids it states."""


@dataclass
class Conversion:
    """What a conversion restated: each request's old and new id, and each request left with why."""

    ids: dict[str, str] = field(default_factory=dict)
    left: dict[str, str] = field(default_factory=dict)
    objects: dict[str, ContentObjectRef] = field(default_factory=dict)
    """Each restated record's and dataset's new ref, by its old digest."""
    strings: dict[str, str] = field(default_factory=dict)
    """Each old id, digest and effective binding id a record may state, with its new one."""
    keys: dict[str, KeyMap] = field(default_factory=dict)
    """Each restated request's member keys, by its old id."""
    held: tuple[ContentObjectRef, ...] = ()
    """Every object of the results set aside."""
    retired: frozenset[str] = frozenset()
    """The retirement records the Store held when it was converted, which state the ids before it."""
    at: datetime | None = None
    """When the record was written; nothing for a conversion not yet recorded."""
    tally: Tally = field(default_factory=Tally)


class _Pass:
    def __init__(self, store: ImmutableArtifactBlobProvider, rule: RequestRule, done: Conversion | None = None) -> None:
        self.store = store
        self.rule = rule
        self.records: dict[str, _Record] = {}
        self.seen: set[str] = set()
        self.requests: dict[str, str] = {}
        """Each request id's object digest, from the records that name the object with its id."""
        self.receipts: dict[str, list[str]] = {}
        """Each request id's receipts, one for each attempt."""
        self.effective: dict[str, set[str]] = {}
        """The receipts stating each effective binding id: every attempt of one request with one binding states it."""
        self.states: dict[str, str] = {}
        self.outputs: set[str] = set()
        """Every output a receipt names, made or read, which is never opened as a record."""
        self.restated: dict[str, Restated] = {}
        self.values: dict[str, dict[str, str]] = {}
        """For each restated request, by its old id, the new value of each step-label value its datasets may state."""
        self.olds: dict[str, str] = {}
        self.headers: dict[str, tuple[Json, set[str]] | None] = {}
        self.side_runs: dict[str, str] = {}
        """Each restated side run's new record id, by its old."""
        self.aside: set[str] = set()
        """Every record left under its old id."""
        self.attempts: dict[str, str] = {}
        """Each attempt's request, from its receipts and its Train header."""
        self.done = done or Conversion()

    def object_path(self, digest: str) -> Path:
        return self.store.root / content_object_relative_path(digest)

    def read_document(self, digest: str) -> bytes:
        return self.object_path(digest).read_bytes()

    def record(self, digest: str) -> _Record | None:
        """The record ``digest`` names, read once; nothing for an output, an object that is no record, or one that is
        absent."""
        self.seen.add(digest)
        if digest in self.outputs or (parsed := self._parsed(digest)) is None:
            return None
        data, value = parsed
        strings: set[str] = set()
        named: list[dict] = []
        _scan(value, strings, named)
        found = self.records[digest] = _Record(
            value, data, frozenset(strings),
            frozenset(text for text in strings if _DIGEST.fullmatch(text)),
            frozenset(text for text in strings if REQUEST_ID.fullmatch(text)),
        )
        self._index(digest, found, named)
        return found

    def _parsed(self, digest: str) -> tuple[bytes, dict] | None:
        """The bytes and value of the JSON object ``digest`` names, parsed and tallied; nothing for an object that is
        no JSON object, or that is absent."""
        path = self.object_path(digest)
        try:
            with path.open("rb") as file:
                if file.read(1) != b"{" or path.stat().st_size > _LARGEST_RECORD:
                    return None
                data = b"{" + file.read()
        except FileNotFoundError:
            return None
        try:
            value = strict_json_loads(data)
        except ValueError:
            return None
        kind = value.get("schema_version") or value.get("schema") or "other"
        self.done.tally.opened[kind] += 1
        self.done.tally.parsed[kind] += len(data)
        return data, value

    def _index(self, digest: str, record: _Record, named: list[dict]) -> None:
        value = record.value
        for item in named:
            if REQUEST_ID.fullmatch(item["id"]):
                self.requests[item["id"]] = item["object"][0]
        if value.get("schema_version") == RECEIPT_SCHEMA:
            self.effective.setdefault(value["effective"], set()).add(digest)
            self.receipts.setdefault(value["request"]["id"], []).append(digest)
            for items in (*value["products"].values(), *value["inputs"].values()):
                for item in items:
                    self.outputs.add(item["content"]["sha256"])
                    if (descriptor := item.get("descriptor_object")) is not None:
                        self.outputs.add(descriptor[0])
        if value.get("schema_version") == CHECKPOINT_MANIFEST_SCHEMA:
            self.states[_checkpoint_state(value)] = digest
        if isinstance(attempt := value.get("attempt"), str) and isinstance(request := value.get("request"), dict):
            self.attempts[attempt] = request["id"]

    def reach(self, roots: Iterable[Json]) -> None:
        """Read every record the values in ``roots`` reach, nearest first: a receipt, which a ref names, is read
        before the outputs it names are reached, so none of them is opened."""
        waiting = deque(text for value in roots for text in _strings(value) if _DIGEST.fullmatch(text))
        while waiting:
            digest = waiting.popleft()
            if digest in self.seen:
                continue
            found = self.record(digest)
            if found is not None:
                waiting.extend(found.digests - self.seen)

    def edges(self, record: _Record) -> set[str]:
        """The records ``record`` names: by digest, by request id, by checkpoint state, or, unless it is a receipt,
        which states only its own, by effective binding id."""
        named = {self.states.get(text, text) for text in record.digests}
        named.update(self.requests.get(text, text) for text in record.ids)
        if record.value.get("schema_version") != RECEIPT_SCHEMA:
            for text in record.strings:
                if text in self.effective:
                    named.update(self.effective[text])
        return {item for item in named if item in self.records}

    def run(self) -> None:
        graph = {digest: self.edges(record) - {digest} for digest, record in self.records.items()}
        objects = {object_digest: request for request, object_digest in self.requests.items()}
        for digest in TopologicalSorter(graph).static_order():
            record = self.records[digest]
            if (left := self._left(record.ids)) is not None or not self.aside.isdisjoint(graph[digest]):
                # A record that names a record left, as a Train publication names its attempt's header, is of the
                # same result.
                self.aside.add(digest)
                if digest in objects:
                    self.done.left[objects[digest]] = left or "it reads a record of a result set aside"
                continue
            if digest in objects and _is_request(record.value):
                self._request(digest, objects[digest], record)
            else:
                self._restate(digest, record)

    def _left(self, ids: Iterable[str]) -> str | None:
        """Why a record that states ``ids`` is left: it states a request that is left, or one the Store holds no
        request object of."""
        for text in ids:
            if text in self.done.left:
                return f"it reads {text}, which is left"
            if text not in self.requests:
                return f"it reads {text}, whose request is not in the Store"
        return None

    def _substituted(self, record: _Record) -> Json:
        if record.strings.isdisjoint(self.done.strings) and record.digests.isdisjoint(self.done.objects):
            return record.value
        return _substituted(record.value, self.done)

    def _request(self, digest: str, old: str, record: _Record) -> None:
        restated = self.rule.restate(old, record.data, self._substituted(record), self.read_document)
        if isinstance(restated, str):
            return self._leave(digest, old, restated)
        values = self._values(record, restated)
        if isinstance(values, str):
            return self._leave(digest, old, values)
        changes = any(before != after for before, after in values.items())
        headers = self._headers(old, values) if changes else {}
        if isinstance(headers, str):
            return self._leave(digest, old, headers)
        for (output, descriptor), metadata in headers.items():
            self._rewrite_dataset(output, descriptor, metadata)
        self.done.tally.requests += 1
        self.restated[old] = restated
        self.values[old] = values
        self.olds[restated.id] = old
        self.done.ids[old] = restated.id
        self.done.keys[old] = restated.keys
        self.done.strings[old] = restated.id
        self._write(digest, record, restated.data)

    def _leave(self, digest: str, request: str, why: str) -> None:
        self.done.left[request] = why
        self.aside.add(digest)

    def _values(self, record: _Record, restated: Restated) -> dict[str, str] | str:
        """The new value of each step-label value the outputs of ``record``'s request may state: its own, and those
        of every request it reads."""
        values: dict[str, str] = {}
        pairs = [*restated.values, *(pair for request in record.ids for pair in self.values.get(request, {}).items())]
        for before, after in pairs:
            if values.setdefault(before, after) != after:
                return f"the step-label value {before} it reads has two new values"
        return values

    def _headers(self, request: str, values: dict[str, str]) -> dict[tuple[str, str], Json] | str:
        """Each dataset output of ``request``'s results, by its digest and its descriptor's, whose header states a
        step-label value, with its metadata stating the new values; or why the request is left."""
        restated: dict[tuple[str, str], Json] = {}
        for receipt in self.receipts.get(request, ()):
            for items in self.records[receipt].value["products"].values():
                for item in items:
                    content = item["content"]
                    if content.get("media_type") != DATASET_MEDIA_TYPE or (
                        key := (content["sha256"], item["descriptor"]["descriptor_sha256"])
                    ) in restated:
                        continue
                    if item.get("kept") is False:
                        descriptor = self._parsed(item["descriptor_object"][0])
                        if descriptor is not None and any(
                            values.get(text) != text for text in _strings(descriptor[1])
                            if STEP_LABEL_VALUE.fullmatch(text)
                        ):
                            return f"its output {item['name']} is not kept, and states a step label's value it changes"
                        continue
                    if (header := self._header(*key)) is None:
                        continue
                    metadata, stated = header
                    if missing := sorted(stated - values.keys()):
                        return f"its output {item['name']} states {missing[0]}, which no request it reads gives"
                    restated[key] = _replaced(metadata, values)
        return restated

    def _header(self, output: str, descriptor: str) -> tuple[Json, set[str]] | None:
        """The metadata of the dataset ``output`` and the step-label values it states, read once; nothing when it
        states none or the Store does not hold it."""
        if output not in self.headers:
            self.headers[output] = None
            if (path := self.object_path(output)).exists():
                with open_array_container(path, expected_descriptor_sha256=descriptor) as reader:
                    metadata = reader.descriptor.metadata
                self.done.tally.headers += 1
                if stated := {text for text in _strings(metadata) if STEP_LABEL_VALUE.fullmatch(text)}:
                    self.headers[output] = metadata, stated
        return self.headers[output]

    def _rewrite_dataset(self, output: str, descriptor: str, metadata: Json) -> None:
        with restated_container(self.object_path(output), descriptor, metadata) as (chunks, new_descriptor):
            ref = self.store.store_object(chunks)
        self.done.tally.datasets += 1
        self.done.tally.copied += ref.size_bytes
        self.done.objects[output] = ref
        self.done.strings[output] = ref.sha256
        self.done.strings[descriptor] = new_descriptor

    def _restate(self, digest: str, record: _Record) -> None:
        value = self._substituted(record)
        if value.get("schema_version") == RECEIPT_SCHEMA:
            request = record.value["request"]["id"]
            value = self._receipt_keys(value, self.done.keys.get(request, {}))
            if value != record.value:
                # Equal effective ids state equal requests and inputs, whose restatements are equal.
                old = record.value["effective"]
                if (effective := self.done.strings.get(old)) is None:
                    effective = self.done.strings[old] = self.rule.effective(value, self.restated[request])
                value["effective"] = effective
        elif _is_attempt_header(value):
            value = value | {"inputs": _bound_keys(value["inputs"], self.done.keys.get(record.value["request"]["id"], {}))}
        if value == record.value:
            return
        if value.get("schema_version") == CHECKPOINT_MANIFEST_SCHEMA:
            self.done.strings[_checkpoint_state(record.value)] = _checkpoint_state(value)
        if value.get("schema_version") == SIDE_RUN_SCHEMA:
            from feedbax.contracts.side_run import SideRunRecord

            self.side_runs[SideRunRecord.model_validate(record.value).id] = SideRunRecord.model_validate(value).id
        self._write(digest, record, _encoded_like(record.data, record.value, value))

    def _write(self, digest: str, record: _Record, data: bytes) -> None:
        if data == record.data:
            return
        ref = self.store.store_object(data)
        self.done.objects[digest] = ref
        self.done.strings[digest] = ref.sha256

    def _receipt_keys(self, receipt: dict, keys: KeyMap) -> dict:
        """A receipt with its bound members and its exclusions under the keys their requests' members now have."""
        receipt = receipt | {"inputs": _bound_keys(receipt["inputs"], keys)}
        if excluded := receipt.get("excluded"):
            receipt["excluded"] = {
                role: {keys.get(role, {}).get(key, key): self._excluded(product) for key, product in members.items()}
                for role, members in excluded.items()
            }
        return receipt

    def _excluded(self, product: dict) -> dict:
        cause = product["cause"]
        if cause["kind"] != "empty_input":
            return product
        request = product["request"]["id"]
        keys = self.done.keys.get(self.olds.get(request, request), {}).get(cause["role"], {})
        return product | {"cause": cause | {"members": {
            keys.get(key, key): self._excluded(member) for key, member in cause["members"].items()
        }}}

    def convert(self, *, record: bool) -> Conversion:
        """Restate every result the Store's refs and attempt files reach, then the files and refs; with ``record``,
        record what was converted first. The caller holds the Store's exclusive lock."""
        store, tally = self.store, self.done.tally
        start = time.perf_counter()
        families = _families(store)
        refs = {name: store.read_ref(name) for name, family in families.items() if family in ("results", "packets")}
        self.done.retired = frozenset(
            name.removeprefix(f"{RETIRED_REFS}/") for name, family in families.items() if family == "history"
            and name.startswith(f"{RETIRED_REFS}/")
        )
        files = [(path, data, strict_json_loads(data)) for path, data in _attempt_files(store)]
        self.reach([*refs.values(), *(value for _, _, value in files)])
        tally.seconds["reach"] = time.perf_counter() - start
        start = time.perf_counter()
        self.run()
        aside_refs = {name for name, value in refs.items() if self._set_aside(name.split("/"), value)}
        units = {_unit(store, path) for path, data, value in files if self._set_aside((sha256_bytes(data),), value)}
        aside_files = [(path, value) for path, _, value in files if _unit(store, path) in units]
        for name in sorted(aside_refs):
            self._owned(f"ref {name}", name, [refs[name]])
            if families[name] == "packets":
                raise ValueError(f"The conversion would set aside ref {name}, which names a result it sets aside")
        for unit in sorted(units):
            values = [value for path, value in aside_files if _unit(store, path) == unit]
            self._owned(unit.relative_to(store.root).as_posix(), unit.relative_to(store.root).as_posix(), values)
        self.done.held = self._held([*(refs[name] for name in aside_refs), *(value for _, value in aside_files)])
        tally.seconds["run"] = time.perf_counter() - start
        if record:
            _record(store, self.done)
        start = time.perf_counter()
        for unit in sorted(units):
            target = store.root / SET_ASIDE / unit.relative_to(store.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            unit.replace(target)
        for path, data, value in files:
            if _unit(store, path) not in units:
                self._rewrite_file(path, data, value)
        tally.seconds["files"] = time.perf_counter() - start
        start = time.perf_counter()
        for name, value in refs.items():
            if name in aside_refs:
                self._set_aside_ref(name, value)
            else:
                self._move_ref(name, value)
        tally.seconds["refs"] = time.perf_counter() - start
        return self.done

    def _set_aside(self, texts: Iterable[str], value: Json) -> bool:
        """Whether a ref or attempt file whose name or digest states ``texts`` and whose value is ``value`` is of a
        result set aside: it states a request left, or names a record left."""
        stated = [*texts, *_strings(value)]
        return (
            self._left(text for text in stated if REQUEST_ID.fullmatch(text)) is not None
            or not self.aside.isdisjoint(stated)
        )

    def _owned(self, subject: str, name: str, values: list[Json]) -> None:
        """Refuse to set aside ``subject`` unless a request left owns it: its name states that request or an attempt
        of it, or else every request its value, and each record its value names, states as its own, by id or by
        attempt, is left. A ref that names records of several results would otherwise take those restated out of
        readers' reach."""
        owners = {found[0] for found in REQUEST_ID.finditer(name)}
        owners.update(self.attempts[found] for found in ATTEMPT_ID.findall(name) if found in self.attempts)
        if not owners:
            named = [self.records[text].value for value in values for text in _strings(value) if text in self.records]
            for value in (*values, *named):
                if isinstance(value, dict):
                    if isinstance(request := value.get("request"), dict) and isinstance(request.get("id"), str):
                        owners.add(request["id"])
                    if isinstance(request := value.get("request_id"), str):
                        owners.add(request)
                    for key in ("attempt", "run_id"):
                        if isinstance(attempt := value.get(key), str) and attempt in self.attempts:
                            owners.add(self.attempts[attempt])
        if not owners or any(self._left((owner,)) is None for owner in owners):
            raise ValueError(f"The conversion would set aside {subject}, which no request it leaves owns")

    def _held(self, roots: Iterable[Json]) -> tuple[ContentObjectRef, ...]:
        """Every object the Store holds that ``roots`` reach, through the records that name them."""
        waiting = deque(text for value in roots for text in _strings(value) if _DIGEST.fullmatch(text))
        seen: set[str] = set()
        held: list[ContentObjectRef] = []
        while waiting:
            digest = waiting.popleft()
            if digest in seen:
                continue
            seen.add(digest)
            if (record := self.records.get(digest)) is not None:
                held.append(ContentObjectRef((digest, len(record.data))))
                waiting.extend((record.digests | self.edges(record)) - seen)
            elif (path := self.object_path(digest)).is_file():
                held.append(ContentObjectRef((digest, path.stat().st_size)))
        return tuple(sorted(held, key=lambda ref: ref.sha256))

    def _set_aside_ref(self, name: str, value: Json) -> None:
        target = self.store.root / SET_ASIDE / "refs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(target, self.store._ref_path(name).read_bytes())
        if not self.store.compare_and_swap_ref(name, expected=value, replacement=None):
            raise ValueError(f"The Store ref {name} changed during its conversion")

    def _rewrite_file(self, path: Path, data: bytes, value: Json) -> None:
        """Rewrite a file kept outside the objects: as its object's restatement when it is a copy of one, else with
        each old id and digest it states replaced."""
        if (ref := self.done.objects.get(sha256_bytes(data))) is not None:
            replacement = self.store.get_object(ref)
        else:
            replacement = _encoded_like(data, value, _substituted(value, self.done))
        if replacement != data:
            write_bytes_atomic(path, replacement)

    def _move_ref(self, name: str, value: Json) -> None:
        store, done = self.store, self.done
        replacement = _substituted(value, done)
        renamed = "/".join(done.ids.get(part, self.side_runs.get(part, part)) for part in name.split("/"))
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


def restate_requests(store: ImmutableArtifactBlobProvider, rule: RequestRule) -> Conversion:
    """Restate every result of ``store`` by ``rule``, record what was converted, and move every ref to the restated
    records. The caller holds the Store's exclusive lock."""
    return _Pass(store, rule).convert(record=True)


def restate_objects(
    store: ImmutableArtifactBlobProvider, rule: RequestRule, objects: Mapping[str, ContentObjectRef],
    strings: Mapping[str, str],
) -> Conversion:
    """Restate every record that names an object in ``objects`` or a string in ``strings`` to name its replacement,
    and move the files and refs that name them, recording nothing. The caller holds the Store's exclusive lock."""
    done = Conversion(objects=dict(objects), strings={old: ref.sha256 for old, ref in objects.items()} | dict(strings))
    return _Pass(store, rule, done).convert(record=False)


def _record(store: ImmutableArtifactBlobProvider, done: Conversion) -> None:
    """Write the record of what was converted, and hold every object of the results set aside, with what an earlier
    run of the conversion recorded and held."""
    previous = store.read_ref(RECORD_REF)
    earlier = read_conversion(store)
    if held := tuple(sorted({ref.sha256: ref for ref in (*earlier.held, *done.held)}.values(), key=lambda ref: ref.sha256)):
        store.compare_and_swap_ref(
            SET_ASIDE_REF, expected=store.read_ref(SET_ASIDE_REF),
            replacement=StoreClosureRef(roots=held).model_dump(mode="json"),
        )
    converted = earlier.ids | done.ids
    left = {request: reason for request, reason in (earlier.left | done.left).items() if request not in converted}
    retired = earlier.retired | done.retired
    ref = store.store_object(canonical_json_v2_bytes({
        "schema_version": _RECORD_SCHEMA,
        "converted": [{"old": old, "new": new} for old, new in sorted(converted.items())],
        "left": [{"request": request, "reason": reason} for request, reason in sorted(left.items())],
        **({"retired": sorted(retired)} if retired else {}),
        "at": datetime.now(UTC).isoformat(),
    }))
    store.compare_and_swap_ref(
        RECORD_REF, expected=previous, replacement=StoreClosureRef(roots=(ref,)).model_dump(mode="json"),
    )


def read_conversion(store: ImmutableArtifactBlobProvider) -> Conversion:
    """What the Store's record states was converted: each request's new id by its old, each request left with why,
    every object of the results set aside, the retirement records made before the conversion, and when the record was
    written."""
    value, aside = store.read_ref(RECORD_REF), store.read_ref(SET_ASIDE_REF)
    held = () if aside is None else cast(tuple[ContentObjectRef, ...], StoreClosureRef.model_validate(aside).roots)
    if value is None:
        return Conversion(held=held)
    record = strict_json_loads(store.get_object(StoreClosureRef.model_validate(value).roots[0]))
    return Conversion(
        ids={item["old"]: item["new"] for item in record["converted"]},
        left={item["request"]: item["reason"] for item in record["left"]},
        held=held,
        retired=frozenset(record.get("retired", ())),
        at=datetime.fromisoformat(record["at"]),
    )


def stating(store: ImmutableArtifactBlobProvider, requests: Collection[str]) -> list[str]:
    """Each ref and attempt file of ``store`` that states one of ``requests``, in its name or its value: none after
    a conversion, of the requests it restated under another id or set aside."""
    found = [
        f"refs/{name}" for name, family in _families(store).items() if family in ("results", "packets")
        and _states(f"{name} {store._ref_path(name).read_text()}", requests)
    ]
    found += [path.relative_to(store.root).as_posix() for path, data in _attempt_files(store) if _states(data.decode(), requests)]
    return found


def _families(store: ImmutableArtifactBlobProvider) -> dict[str, Family]:
    """The family of each ref of ``store``; raises, before anything is written, for an entry of the Store's folder or
    a ref of a family the conversion does not know, and for an unfinished retirement."""
    unknown = sorted(
        entry.name for entry in store.root.iterdir() if entry.name[:1] != "." and entry.name not in STORE_ENTRIES
    )
    if unknown:
        raise ValueError(f"The Store holds {unknown[0]}, which its conversion does not know")
    families: dict[str, Family] = {}
    for name, _ in ref_files(store):
        family = next((family for prefix, family in REF_FAMILIES.items() if name == prefix or (
            prefix.endswith("/") and name.startswith(prefix)
        )), None)
        if family is None:
            raise ValueError(f"The Store holds ref {name}, of a family its conversion does not know")
        if family == "unfinished":
            raise ValueError("A retirement of the Store is unfinished; finish it before the Store is converted")
        families[name] = family
    return families


def _states(text: str, requests: Collection[str]) -> bool:
    return any(found[0] in requests for found in REQUEST_ID.finditer(text))


def _unit(store: ImmutableArtifactBlobProvider, path: Path) -> Path:
    """What moves with the attempt file at ``path`` when it is set aside: its Train attempt's checkpoint directory, or
    the file alone."""
    parts = path.relative_to(store.root).parts
    return store.root / parts[0] / parts[1] if parts[0] == "checkpoints" else path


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


def _attempt_files(store: ImmutableArtifactBlobProvider) -> Iterator[tuple[Path, bytes]]:
    for folder in _ATTEMPT_FILES:
        for path in sorted((store.root / folder).rglob("*")) if (store.root / folder).is_dir() else ():
            if path.is_file() and path.name[:1] != "." and path.suffix in ("", ".json"):
                data = path.read_bytes()
                if data[:1] == b"{":
                    yield path, data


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


def _replaced(value: Json, strings: Mapping[str, str]) -> Json:
    """``value`` with each string in ``strings`` replaced."""
    if isinstance(value, str):
        return strings.get(value, value)
    if isinstance(value, list):
        return [_replaced(item, strings) for item in value]
    if isinstance(value, dict):
        return {key: _replaced(item, strings) for key, item in value.items()}
    return value


def _bound_keys(inputs: dict, keys: KeyMap) -> dict:
    """Bound members under the keys their request's members now have."""
    return {
        role: [item | {"key": keys.get(role, {}).get(item["key"], item["key"])} for item in items]
        for role, items in inputs.items()
    }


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


def _scan(value: Json, strings: set[str], named: list[dict]) -> None:
    """Collect every string ``value`` states, keys included, and each request it names with its object."""
    if isinstance(value, str):
        strings.add(value)
    elif isinstance(value, list):
        for item in value:
            _scan(item, strings, named)
    elif isinstance(value, dict):
        if value.keys() == {"id", "object", "documents"} and isinstance(value["id"], str):
            named.append(value)
        for key, item in value.items():
            strings.add(key)
            _scan(item, strings, named)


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
