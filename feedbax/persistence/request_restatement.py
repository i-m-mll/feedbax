"""Restating a Store's results under new request ids, for a conversion of the Store's format that changes what a
request states (Store format 6).

A request id is stated in its request object, in the records of its results (receipts, a Train's attempt header and
publications, its checkpoint manifests and binding, an Evaluate's manifest), in the records of every reader and in the
names of refs; and a request's step labels are stated in the headers of the datasets its run made. Every record is
filed under the digest of its bytes, so a record that states an old id, or names a restated record, is itself
restated: written again with the new id and the new digests, which changes its own digest in turn. The conversion
reads the records the Store's refs reach once, keeps them in memory, and goes over them twice, producers first.

`Restatement.plan` writes nothing. It restates each request by the conversion's rule (`RequestRule`), reads the header
of each dataset output of a request that numbers step labels, decides what is set aside and why, and adds up the bytes
the conversion will write. The conversion then refuses to start unless the disk has room for them.

`Restatement.apply` writes:

- each dataset whose header changes, with its arrays' bytes copied and not decoded;
- each restated request object;
- a receipt whose request, inputs or outputs changed, with its effective binding id recomputed;
- a Train checkpoint manifest, with its state digest, which its pointer states, recomputed;
- every other record that states an old id or digest, with each replaced.

No other output is opened: the rule leaves a figure or Report whose request id changes, since what it states of its
inputs is drawn, and cannot be read. A not-kept dataset's descriptor object is read only when its request numbers step
labels, and its result is left if the descriptor would change, since its bytes are gone. The files an attempt keeps
outside the objects (its checkpoint directory, its run manifest, a manifest reference) are rewritten in place the same
way, and then every ref: a run ref moves to its new request's name, and a side run's ref to its record's new id.

The conversion declares every family of refs and every entry of the Store's folder it knows, with what it does to each
(`REF_FAMILIES`, `STORE_ENTRIES`); one it does not know stops it before it writes anything. The Store's history (its
retirement records and its trash) is not read and not changed: a retirement record keeps the ids its results had, and
the conversion's record names each retirement made before it, which is then never restored. An unfinished retirement
stops the conversion.

A request the rule leaves, one whose producer's request is not in the Store, and every record that states either, is set aside whole under its old id: each ref and attempt
file that states it, or names one of its records, moves under `SET_ASIDE` in the Store's folder, where no reader of
results looks, and every object of those results is held by the closure ref `SET_ASIDE_REF`, a plain list that the
Store's liveness walk reads without decoding a request. A Train attempt's checkpoint directory moves whole. What was
restated and set aside, and why, is recorded in the Store, under `RECORD_REF`. A set-aside result stays until the owner
retires it, with every other result set aside (`feedbax store retire --set-aside`).

The pass is deterministic, so a conversion stopped part way is run again from the start: what it wrote is written
again with the same bytes, and a ref it already moved names records that state no old id.

Each record is read, parsed and walked once, each request is decoded once, and no output is opened but a dataset's
header, once, so the cost follows the records of the results converted and the bytes of the datasets restated
(`Conversion.tally`).
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from graphlib import TopologicalSorter
import json
from pathlib import Path
import re
import shutil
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
from feedbax.persistence.array_container import ContainerHeader, RestatedHeader, read_container_header, restated_container
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.store_journal import JOURNAL
from feedbax.persistence.store_refs import ref_files
from feedbax.persistence.store_snapshot import RETIRED_REFS, RETIRING_REF
from feedbax.persistence.trash import TRASH

REQUEST_ID = re.compile(r"(train|evaluate|analyze|synthesize|render|report):[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
ATTEMPT_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
"""An attempt id, as a ref's name or an attempt file's path states it."""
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
_BLOCK = 4096
"""What a file's size is rounded up to when the bytes it takes on the disk are added up."""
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


class NoRoom(ValueError):
    """The disk has too few bytes free for what the conversion writes; nothing was changed."""


@dataclass(frozen=True)
class Restated:
    """A request object as the new rule states it."""

    data: bytes
    id: str
    values: Mapping[Any, Any] | None = None
    """The new value of each step-label value the request numbers, which its outputs' headers can state; nothing for a
    request the rule left as it was without reading its labels."""
    decoded: Callable[[], Any] = lambda: None
    """The rule's decoding of ``data``, made once when first asked for, which it reads again to recompute what derives
    from the request."""


class RequestRule(Protocol):
    """How one change of what a request states restates a stored request and recomputes what derives from it."""

    def restate(
        self, request: str, stored: bytes, payload: dict, made: Callable[[str], Restated],
        read_document: Callable[[str], bytes],
    ) -> Restated | str:
        """The request ``stored`` of the id ``request`` under the new rule, from ``payload``, which is ``stored`` with
        every producer's new id; or why it is left under its old id. ``made`` gives a producer's restatement by its
        new id."""
        ...

    def header(self, metadata: dict, values: Any, /) -> dict | str:
        """The metadata of a dataset output of a request with ``values`` under the new rule, equal to ``metadata`` when
        it states none of them; or why the dataset cannot be restated."""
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
    """Requests whose bytes change."""
    headers: int = 0
    """Dataset headers read."""
    datasets: int = 0
    """Datasets written again with restated headers."""
    copied: int = 0
    """Bytes of the datasets written again."""
    writes: int = 0
    """Bytes of every object the conversion writes, as planned, which a record's changed sizes can make a few fewer."""
    room: int = 0
    """Bytes the disk needs free: ``writes`` in whole blocks, and a block for each ref and attempt file."""

    def report(self) -> dict:
        return {
            "seconds": {name: round(value, 3) for name, value in self.seconds.items()},
            "opened": dict(self.opened.most_common()), "parsed_bytes": dict(self.parsed.most_common()),
            "requests_restated": self.requests, "dataset_headers_read": self.headers,
            "datasets_rewritten": self.datasets, "bytes_copied": self.copied,
            "bytes_to_write": self.writes, "bytes_needed_free": self.room,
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
    held: tuple[ContentObjectRef, ...] = ()
    """Every object of the results set aside."""
    retired: frozenset[str] = frozenset()
    """The retirement records the Store held when it was converted, which state the ids before it."""
    at: datetime | None = None
    """When the record was written; nothing for a conversion not yet recorded."""
    tally: Tally = field(default_factory=Tally)


class Restatement:
    """One conversion of ``store`` by ``rule``: `plan`, then `apply`. The caller of `apply` holds the Store's exclusive
    lock from before `plan`."""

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
        """Each restated request, by its old id."""
        self.made: dict[str, Restated] = {}
        """Each restated request, by its new id."""
        self.headers: dict[str, ContainerHeader | None] = {}
        """The header of each dataset read, by its digest; nothing for one the Store does not hold."""
        self.rewrites: dict[str, tuple[str, RestatedHeader]] = {}
        """Each dataset to write again, by its digest: its descriptor's digest and its new header."""
        self.order: tuple[str, ...] = ()
        """The records, producers first."""
        self.changing: set[str] = set()
        """The records to write again."""
        self.side_runs: dict[str, str] = {}
        """Each restated side run's new record id, by its old."""
        self.aside: set[str] = set()
        """Every record left under its old id."""
        self.attempts: dict[str, str] = {}
        """Each attempt's request, from its receipts and its Train header."""
        self.done = done or Conversion()
        self.changed = self.done.strings.keys() | self.done.objects.keys()
        """Every string a record may state that the conversion replaces."""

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
        waiting = deque(text for value in roots for text in strings(value) if _DIGEST.fullmatch(text))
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

    def _decide(self) -> None:
        """Restate every request, set aside what cannot be restated, and find each record and dataset to write."""
        graph = {digest: sorted(self.edges(record) - {digest}) for digest, record in sorted(self.records.items())}
        objects = {object_digest: request for request, object_digest in self.requests.items()}
        self.order = tuple(TopologicalSorter(graph).static_order())
        for digest in self.order:
            record = self.records[digest]
            if (left := self._left(record.ids)) is not None or not self.aside.isdisjoint(graph[digest]):
                # A record that names a record left, as a Train publication names its attempt's header, is of the
                # same result.
                self.aside.add(digest)
                if digest in objects:
                    self.done.left[objects[digest]] = left or "it reads a record of a result set aside"
            elif digest in objects and _is_request(record.value):
                self._request(digest, objects[digest], record)
            elif not self.changed.isdisjoint(record.strings) or not self.changing.isdisjoint(graph[digest]):
                self.changing.add(digest)

    def _left(self, ids: Iterable[str]) -> str | None:
        """Why a record that states ``ids`` is left: it states a request that is left, or one the Store holds no
        request object of. Every request a record states is decided before it."""
        for text in sorted(ids):
            if text in self.done.left:
                return f"it reads {text}, which is set aside"
            if text not in self.done.ids:
                return f"it reads {text}, {self._unresolved(text)}"
        return None

    def _unresolved(self, request: str) -> str:
        """Why ``request``, which a record states, cannot be restated."""
        found = "no record names its request object" if request not in self.requests else (
            "its request object is not in the Store" if not self.object_path(self.requests[request]).exists()
            else "its request object is not a request"
        )
        return f"whose request cannot be resolved: {found}{self.removals.get(request, '')}"

    @cached_property
    def removals(self) -> dict[str, str]:
        """When the Store's history says each request left it. Read only for a producer that cannot be resolved."""
        found: dict[str, str] = {}
        for name, _ in ref_files(self.store):
            if name.startswith(f"{RETIRED_REFS}/") and (value := self.store.read_ref(name)) is not None:
                record = strict_json_loads(self.store.get_object(StoreClosureRef.model_validate(value).roots[0]))
                plan = record["plan"]
                removed = [item.get("request") for item in plan.get("attempts", ())]
                removed += (plan.get("set_aside") or {}).get("requests", ())
                found |= {request: f"; a retirement removed it at {record['retired_at']}" for request in removed if request}
        return found

    def _substituted(self, record: _Record) -> Json:
        if record.strings.isdisjoint(self.done.strings) and record.digests.isdisjoint(self.done.objects):
            return record.value
        return _substituted(record.value, self.done)

    def _request(self, digest: str, old: str, record: _Record) -> None:
        if named := sorted(text for text in record.digests if text in self.changing or text in self.rewrites):
            raise ValueError(f"The request {old} names {named[0]} by its digest, which its conversion changes")
        restated = self.rule.restate(
            old, record.data, self._substituted(record), self.made.__getitem__, self.read_document,
        )
        if isinstance(restated, str):
            return self._leave(digest, old, restated)
        headers = self._headers(old, restated.values) if restated.values else {}
        if isinstance(headers, str):
            return self._leave(digest, old, headers)
        for output, (descriptor, header) in headers.items():
            self.rewrites[output] = descriptor, header
            self.changed |= {output, descriptor}
        self.restated[old] = restated
        if restated.values is not None or restated.id not in self.made:
            # A conversion stopped part way leaves a request beside its restatement, whose values it cannot give.
            self.made[restated.id] = restated
        self.done.ids[old] = restated.id
        if restated.data != record.data:
            self.done.tally.requests += 1
            self.changing.add(digest)
        if restated.id != old:
            self.changed.add(old)
            self.done.strings[old] = restated.id

    def _leave(self, digest: str, request: str, why: str) -> None:
        self.done.left[request] = why
        self.aside.add(digest)

    def _headers(self, request: str, values: Mapping[Any, Any]) -> dict[str, tuple[str, RestatedHeader]] | str:
        """Each dataset output of ``request``'s results whose header states a step label, by its digest, with its
        descriptor's digest and its new header; or why the request is left."""
        restated: dict[str, tuple[str, RestatedHeader]] = {}
        seen: set[str] = set()
        for receipt in self.receipts.get(request, ()):
            for items in self.records[receipt].value["products"].values():
                for item in items:
                    content = item["content"]
                    output, descriptor = content["sha256"], item.get("descriptor")
                    if content.get("media_type") != DATASET_MEDIA_TYPE or output in seen:
                        continue
                    seen.add(output)
                    if item.get("kept") is False:
                        parsed = self._parsed(item["descriptor_object"][0])
                        if parsed is None:
                            continue
                        metadata = parsed[1].get("metadata", {})
                        if (new := self.rule.header(metadata, values)) != metadata:
                            return f"its output {item['name']} is not kept, and " + (
                                new if isinstance(new, str) else "states a step label's old value in its header"
                            )
                        continue
                    if (header := self._header(output, descriptor["descriptor_sha256"])) is None:
                        continue
                    metadata = header.payload["metadata"]
                    assert isinstance(metadata, dict)
                    new = self.rule.header(metadata, values)
                    if isinstance(new, str):
                        return f"its output {item['name']} {new}"
                    if new == metadata:
                        continue
                    restated[output] = descriptor["descriptor_sha256"], header.restated(new)
                    if self.rewrites.get(output, restated[output]) != restated[output]:
                        return f"its output {item['name']} is also an output of a request that numbers it otherwise"
        return restated

    def _header(self, output: str, descriptor: str) -> ContainerHeader | None:
        """The header of the dataset ``output``, read once; nothing when the Store does not hold it."""
        if output not in self.headers:
            self.headers[output] = None
            if (path := self.object_path(output)).exists():
                self.headers[output] = read_container_header(path, descriptor)
                self.done.tally.headers += 1
        return self.headers[output]

    def _write_objects(self) -> None:
        """Write each restated dataset and then each restated record, producers first."""
        for output, (descriptor, header) in self.rewrites.items():
            with restated_container(self.object_path(output), header) as chunks:
                ref = self.store.store_object(chunks)
            self.done.objects[output] = ref
            self.done.strings[output] = ref.sha256
            self.done.strings[descriptor] = header.descriptor_sha256
        requests = {self.requests[request]: restated for request, restated in self.restated.items()}
        for digest in self.order:
            if digest in self.changing:
                if digest in requests:
                    self._write(digest, self.records[digest], requests[digest].data)
                else:
                    self._restate(digest, self.records[digest])

    def _restate(self, digest: str, record: _Record) -> None:
        value = self._substituted(record)
        if value == record.value:
            return
        if value.get("schema_version") == RECEIPT_SCHEMA:
            # Equal effective ids state equal requests and inputs, whose restatements are equal.
            old = record.value["effective"]
            if (effective := self.done.strings.get(old)) is None:
                request = self.restated[record.value["request"]["id"]]
                effective = self.done.strings[old] = self.rule.effective(value, request)
            value["effective"] = effective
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

    def plan(self) -> Conversion:
        """Read every result the Store's refs and attempt files reach, and decide what the conversion restates and sets
        aside and how many bytes it writes. It writes nothing."""
        store, tally = self.store, self.done.tally
        start = time.perf_counter()
        families = _families(store)
        self.refs = {name: store.read_ref(name) for name, family in families.items() if family in ("results", "packets")}
        self.done.retired = frozenset(
            name.removeprefix(f"{RETIRED_REFS}/") for name, family in families.items() if family == "history"
            and name.startswith(f"{RETIRED_REFS}/")
        )
        self.files = [(path, data, strict_json_loads(data)) for path, data in _attempt_files(store)]
        self.reach([*self.refs.values(), *(value for _, _, value in self.files)])
        tally.seconds["reach"] = time.perf_counter() - start
        start = time.perf_counter()
        self._decide()
        self.aside_refs = {name for name, value in self.refs.items() if self._set_aside(name.split("/"), value)}
        self.units = {
            _unit(store, path) for path, data, value in self.files if self._set_aside((sha256_bytes(data),), value)
        }
        aside_files = [(path, value) for path, _, value in self.files if _unit(store, path) in self.units]
        for name in sorted(self.aside_refs):
            self._owned(f"ref {name}", name, [self.refs[name]])
            if families[name] == "packets":
                raise ValueError(f"The conversion would set aside ref {name}, which names a result it sets aside")
        for unit in sorted(self.units):
            values = [value for path, value in aside_files if _unit(store, path) == unit]
            self._owned(unit.relative_to(store.root).as_posix(), unit.relative_to(store.root).as_posix(), values)
        self.done.held = self._held([*(self.refs[name] for name in self.aside_refs), *(value for _, value in aside_files)])
        requests = {self.requests[request]: restated for request, restated in self.restated.items()}
        sizes = [header.size for _, header in self.rewrites.values()]
        tally.datasets, tally.copied = len(sizes), sum(sizes)
        sizes += [len(requests[digest].data if digest in requests else self.records[digest].data) for digest in self.changing]
        sizes.append(len(_record_data(store, self.done)))
        tally.writes = sum(sizes)
        tally.room = sum(-(-size // _BLOCK) * _BLOCK for size in sizes) + _BLOCK * (len(self.refs) + len(self.files))
        tally.seconds["plan"] = time.perf_counter() - start
        return self.done

    def apply(self, *, record: bool) -> Conversion:
        """Write what `plan` decided, then move the files and refs; with ``record``, record what was converted first."""
        store, tally = self.store, self.done.tally
        start = time.perf_counter()
        self._write_objects()
        tally.seconds["objects"] = time.perf_counter() - start
        if record:
            _record(store, self.done)
        start = time.perf_counter()
        for unit in sorted(self.units):
            target = store.root / SET_ASIDE / unit.relative_to(store.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            unit.replace(target)
        for path, data, value in self.files:
            if _unit(store, path) not in self.units:
                self._rewrite_file(path, data, value)
        tally.seconds["files"] = time.perf_counter() - start
        start = time.perf_counter()
        for name, value in self.refs.items():
            if name in self.aside_refs:
                self._set_aside_ref(name, value)
            else:
                self._move_ref(name, value)
        tally.seconds["refs"] = time.perf_counter() - start
        return self.done

    def _set_aside(self, texts: Iterable[str], value: Json) -> bool:
        """Whether a ref or attempt file whose name or digest states ``texts`` and whose value is ``value`` is of a
        result set aside: it states a request left, or names a record left."""
        stated = [*texts, *strings(value)]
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
            named = [self.records[text].value for value in values for text in strings(value) if text in self.records]
            for value in (*values, *named):
                if isinstance(value, dict):
                    if isinstance(request := value.get("request"), dict) and isinstance(request.get("id"), str):
                        owners.add(request["id"])
                    if isinstance(request := value.get("request_id"), str):
                        owners.add(request)
                    for key in ("attempt", "run_id", "id"):
                        # An Evaluate's manifest states its attempt in its id.
                        owners.update(
                            self.attempts[attempt] for attempt in ATTEMPT_ID.findall(str(value.get(key)))
                            if attempt in self.attempts
                        )
        if not owners or any(self._left((owner,)) is None for owner in owners):
            raise ValueError(f"The conversion would set aside {subject}, which no request it leaves owns")
        for owner in owners - self.done.left.keys():
            self.done.left[owner] = f"it is a result {self._unresolved(owner)}"

    def _held(self, roots: Iterable[Json]) -> tuple[ContentObjectRef, ...]:
        """Every object the Store holds that ``roots`` reach, through the records that name them."""
        waiting = deque(text for value in roots for text in strings(value) if _DIGEST.fullmatch(text))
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
    records; refused before anything is written when the disk lacks the room. The caller holds the Store's exclusive
    lock."""
    restatement = Restatement(store, rule)
    needed, free = restatement.plan().tally.room, shutil.disk_usage(store.root).free
    if needed > free:
        raise NoRoom(
            f"Converting the Store at {store.root} writes {needed:,} bytes, and its disk has {free:,} free; nothing was "
            "changed."
        )
    return restatement.apply(record=True)


def restate_objects(
    store: ImmutableArtifactBlobProvider, rule: RequestRule, objects: Mapping[str, ContentObjectRef],
    strings: Mapping[str, str],
) -> Conversion:
    """Restate every record that names an object in ``objects`` or a string in ``strings`` to name its replacement,
    and move the files and refs that name them, recording nothing. The caller holds the Store's exclusive lock."""
    done = Conversion(objects=dict(objects), strings={old: ref.sha256 for old, ref in objects.items()} | dict(strings))
    restatement = Restatement(store, rule, done)
    restatement.plan()
    return restatement.apply(record=False)


def _record(store: ImmutableArtifactBlobProvider, done: Conversion) -> None:
    """Write the record of what was converted, and hold every object of the results set aside, with what an earlier
    run of the conversion recorded and held."""
    previous = store.read_ref(RECORD_REF)
    data = _record_data(store, done)
    if held := tuple(sorted({
        ref.sha256: ref for ref in (*read_conversion(store).held, *done.held)
    }.values(), key=lambda ref: ref.sha256)):
        store.compare_and_swap_ref(
            SET_ASIDE_REF, expected=store.read_ref(SET_ASIDE_REF),
            replacement=StoreClosureRef(roots=held).model_dump(mode="json"),
        )
    ref = store.store_object(data)
    store.compare_and_swap_ref(
        RECORD_REF, expected=previous, replacement=StoreClosureRef(roots=(ref,)).model_dump(mode="json"),
    )


def _record_data(store: ImmutableArtifactBlobProvider, done: Conversion) -> bytes:
    """The record of ``done`` with what the Store's record states already: the ids an earlier conversion, or an earlier
    run of this one, restated, and the results it set aside that the Store still holds."""
    earlier = read_conversion(store)
    converted = earlier.ids | done.ids
    left = (earlier.left if earlier.held else {}) | done.left
    retired = earlier.retired | done.retired
    return canonical_json_v2_bytes({
        "schema_version": _RECORD_SCHEMA,
        "converted": [{"old": old, "new": new} for old, new in sorted(converted.items())],
        "left": [{"request": request, "reason": reason} for request, reason in sorted(left.items()) if request not in converted],
        **({"retired": sorted(retired)} if retired else {}),
        "at": datetime.now(UTC).isoformat(),
    })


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


def strings(value: Json) -> Iterator[str]:
    """Every string ``value`` states, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)
