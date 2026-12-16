"""Canonical request identity and stored-object codec for M2."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from functools import cache
from importlib.resources import files
from hashlib import sha256
from typing import Any, cast

from pydantic import BaseModel, JsonValue, TypeAdapter
from pydantic_core import from_json, to_json

from feedbax._recent import Recent
from feedbax.contracts._request_codec import (
    PinnedFields,
    decode,
    describe_models,
    encode,
    same_typed_value,
)
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.identity import Identified, content_digest, freeze_json
from feedbax.contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_v2_bytes,
    validate_canonical_json_v2,
)
from feedbax.contracts.model_document import omit_model_presentation, restore_model_display_names
from feedbax.contracts.request_refs import (
    ContentRef,
    EffectiveBindingId,
    EffectiveInputs,
    by_member,
    given,
    InputMember,
    ProductRef,
    RequestId,
    RequestInputs,
    RequestKind,
)
from feedbax.contracts.request_specs import (
    AnalysisRequestSpec,
    DocumentTrainingRequestSpec,
    EvaluationRequestSpec,
    RenderRequestSpec,
    ReportRequestSpec,
    RequestSpec,
    SynthesisRequestSpec,
)
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.task_document import PythonTaskSelection
from feedbax.contracts.training import TrialDocuments

_IDENTITY = "feedbax.identity.request.v2"
_STORAGE_SCHEMA = "feedbax.request.v2"
_DOCUMENT_TRAIN_STORAGE_SCHEMA = "feedbax.request.train.documents.v4"
_EFFECTIVE_IDENTITY = "feedbax.identity.effective-binding.v2"
_INPUTS = TypeAdapter(RequestInputs)


@dataclass(frozen=True)
class RequestDescriptor:
    spec_type: type[RequestSpec]
    documents: tuple[str, ...] = ()
    storage_schema: str = _STORAGE_SCHEMA


DOCUMENT_TRAIN_REQUEST = RequestDescriptor(
    DocumentTrainingRequestSpec, ("settings",), _DOCUMENT_TRAIN_STORAGE_SCHEMA
)

REQUEST_KINDS: Mapping[RequestKind, RequestDescriptor] = {
    "train": DOCUMENT_TRAIN_REQUEST,
    "synthesize": RequestDescriptor(SynthesisRequestSpec, ("settings",)),
    "evaluate": RequestDescriptor(EvaluationRequestSpec),
    "analyze": RequestDescriptor(AnalysisRequestSpec),
    "render": RequestDescriptor(RenderRequestSpec),
    "report": RequestDescriptor(ReportRequestSpec),
}


def stored_request_descriptor(schema: str, kind: RequestKind) -> RequestDescriptor:
    for request_kind, descriptor in REQUEST_KINDS.items():
        if request_kind == kind and descriptor.storage_schema == schema:
            return descriptor
    raise ValueError("Unsupported stored request envelope")


@dataclass(frozen=True)
class EncodedTrainTask:
    """Task projection from a locally encoded Train request."""

    python_selection: bytes | None


@dataclass(frozen=True)
class EncodedRequest:
    """A request ID, its stored bytes, and the named bytes it references."""

    id: RequestId
    data: bytes
    documents: Mapping[str, bytes]
    train_task: EncodedTrainTask | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class DecodedRequest:
    kind: RequestKind
    spec: RequestSpec
    inputs: RequestInputs
    id: RequestId


@dataclass(frozen=True)
class _FactoredDocument:
    value: Any
    projection: Any
    digest: str
    data: bytes


@dataclass(frozen=True)
class _EncodedMember:
    """A spec member's canonical bytes, and for a Train's `trial_documents` the Task projection captured from them."""

    data: bytes
    task: EncodedTrainTask | None = None


class RequestDocumentMemo:
    """Reuse verified documents and encoded spec members under one codec authority."""

    def __init__(self) -> None:
        self._entries: dict[tuple[type[RequestSpec], str], _FactoredDocument] = {}
        self._members: dict[tuple[type[RequestSpec], str, str], _EncodedMember] = {}
        self._previous_members: Mapping[tuple[type[RequestSpec], str, str], _EncodedMember] = {}

    def fork(self) -> RequestDocumentMemo:
        """A memo for the next compile: it keeps the members this one encoded only while the next one uses them."""
        work = RequestDocumentMemo()
        work._entries.update(self._entries)
        work._previous_members = self._members
        return work

    def member(self, key: tuple[type[RequestSpec], str, str]) -> _EncodedMember | None:
        if (found := self._members.get(key)) is None and (found := self._previous_members.get(key)) is not None:
            self._members[key] = found
        return found

    def lookup(self, spec: RequestSpec, name: str) -> _FactoredDocument | None:
        entry = self._entries.get((type(spec), name))
        if entry is not None and same_typed_value(getattr(spec, name), entry.value):
            return entry
        return None

    def remember(
        self, spec: RequestSpec, name: str, projection: Any, digest: str, data: bytes
    ) -> None:
        self._entries[type(spec), name] = _FactoredDocument(
            getattr(spec, name), projection, digest, data
        )


@cache
def _identity_contract() -> dict[str, Any]:
    data = files("feedbax.contracts").joinpath("request_identity_contract.json").read_bytes()
    return strict_json_loads(data)


@cache
def _pins() -> PinnedFields:
    """The identity contract's pinned fields, with the absent projections every encode in the process verifies."""
    return PinnedFields(_identity_contract()["fields"])


def identity_contract() -> dict[str, Any]:
    """Return a copy of the checked-in field and retirement table."""
    return deepcopy(_identity_contract())


def request_codec_authority() -> tuple[object, ...]:
    """Identify the loaded request descriptors, validators and identity pins."""
    return (
        encode_request,
        encode,
        tuple(
            (kind, descriptor, descriptor.spec_type.__pydantic_validator__)
            for kind, descriptor in REQUEST_KINDS.items()
        ),
        sha256_bytes(to_json(_identity_contract())),
    )


def generate_identity_fields() -> dict[str, Any]:
    roots = [InputMember]
    for _, descriptor in REQUEST_KINDS.items():
        for name in descriptor.documents:
            if not descriptor.spec_type.model_fields[name].is_required():
                raise ValueError(
                    f"Factored request document must be present: {descriptor.spec_type.__name__}.{name}"
                )
        roots.append(descriptor.spec_type)
    return describe_models(roots)


def _validated_inputs(kind: RequestKind, inputs: RequestInputs) -> RequestInputs:
    groups = _INPUTS.validate_python(inputs)
    for role, members in groups.items():
        if not members:
            raise ValueError(f"Input role {role!r} must have at least one member")
        if len({member.key for member in members}) != len(members):
            raise ValueError(f"Duplicate input key in role {role!r}")
        if given(kind, members) != members:
            raise ValueError(f"Input role {role!r} states more than its reader is given")
    return groups


def _member_identity(member: InputMember) -> dict[str, Any]:
    """A member's key, unless it is read alone, and its labels, which decide how a stacked input is laid out and so
    are part of what is computed, and the numbers it gives its dataset's step labels."""
    return member.model_dump(mode="json", include={"key", "labels", "numbers"})


def _request_preimage(
    kind: RequestKind, spec: dict[str, Any], inputs: RequestInputs, storage_schema: str,
) -> dict[str, Any]:
    pins = _pins()
    references = {
        role: [
            {
                "reference": (
                    (
                        {"sha256": member.reference.sha256, "tree": True}
                        if member.reference.tree
                        else {"sha256": member.reference.sha256}
                    )
                    if isinstance(member.reference, ContentRef)
                    else encode(member.reference, type(member.reference), pins)
                ),
                **_member_identity(member),
            }
            for member in members
        ]
        for role, members in _validated_inputs(kind, inputs).items()
    }
    preimage = {"identity": _IDENTITY, "kind": kind, "spec": spec, "inputs": references}
    if storage_schema != _STORAGE_SCHEMA:
        preimage["schema"] = storage_schema
    return preimage


def _append_spec(outer: bytes, canonical_spec: bytes) -> bytes:
    """Append the final JCS key to the fixed request envelope fields."""
    return outer[:-1] + b',"spec":' + canonical_spec + b"}"


def _may_spell_unsafe_integer(value: Any) -> bool:
    # A wide float can serialize as an integer token the stored reader refuses.
    if type(value) is float:
        return abs(value) >= 2**53
    if isinstance(value, dict):
        return any(map(_may_spell_unsafe_integer, value.values()))
    if isinstance(value, list):
        return any(map(_may_spell_unsafe_integer, value))
    return False


def _encoded_train_task(projection: dict[str, Any]) -> EncodedTrainTask | None:
    if _may_spell_unsafe_integer(projection):
        return None
    selection = projection["trial_documents"].get("python_task")
    return EncodedTrainTask(canonical_json_v2_bytes(selection) if selection is not None else None)


def _member_placeholder(path: str, digest: str) -> str:
    """A string the canonical spec carries in place of a reused member, replaced by the member's bytes."""
    return f"feedbax.encoded-member:{path}:{digest}"


def _splice(data: bytes, members: Mapping[str, bytes]) -> bytes:
    for placeholder, member in members.items():
        spelled = canonical_json_v2_bytes(placeholder)
        assert data.count(spelled) == 1
        data = data.replace(spelled, member)
    return data


def decode_python_task_selection(selection: bytes) -> PythonTaskSelection:
    """Rehydrate a Python Task subtree captured by the local request encoder."""
    spec = decode(strict_json_loads(selection), PythonTaskSelection, _identity_contract()["fields"])
    return PythonTaskSelection.model_validate_json(json.dumps(spec))


def canonical_python_task_selection(selection: PythonTaskSelection) -> PythonTaskSelection:
    """The selection as a Train request carries it, after the request codec's round trip."""
    projection = encode(selection, PythonTaskSelection, _pins())
    return decode_python_task_selection(canonical_json_v2_bytes(projection))


def _trial_model_projections(spec: dict[str, Any]) -> Iterator[dict[str, Any]]:
    documents = spec["trial_documents"]
    yield documents["model"]
    if (unplaced := documents.get("unplaced")) is not None:
        yield unplaced["model"]


def encode_request(
    spec: RequestSpec, inputs: RequestInputs, *, document_memo: RequestDocumentMemo | None = None,
    capture_train_task: bool = False, params_from: Mapping[str, Identified] = MappingProxyType({}),
) -> EncodedRequest:
    """Encode a typed, validated author request and compute its identity.

    With ``document_memo``, a spec member the memo has encoded is not encoded again: a Train's or Synthesize's
    `trial_documents`, and each member of `params` named in ``params_from``, which maps it to the typed value it was
    dumped from. Members are known by their content digest.
    """
    match = next(
        ((kind, descriptor) for kind, descriptor in REQUEST_KINDS.items()
         if descriptor.spec_type is type(spec)),
        None,
    )
    if match is None:
        raise ValueError(f"Unknown request spec model: {type(spec).__name__}")
    kind, descriptor = match
    keyed: dict[tuple[str, ...], tuple[type[RequestSpec], str, str]] = {}
    refused = False

    def key(path: tuple[str, ...], value: Identified) -> None:
        nonlocal refused
        try:
            keyed[path] = type(spec), ".".join(path), content_digest(value)
        except CanonicalJsonError:
            # The codec refuses the same value below, with the error and path a request without a memo gets.
            refused = True

    if document_memo is not None:
        if isinstance(spec, (DocumentTrainingRequestSpec, SynthesisRequestSpec)):
            key(("trial_documents",), spec.trial_documents)
        for name, value in params_from.items():
            key(("params", name), value)
    if isinstance(spec, (DocumentTrainingRequestSpec, SynthesisRequestSpec)):
        canonical_trial = spec.trial_documents.without_task_labels()
        if canonical_trial is not spec.trial_documents:
            spec = spec.model_copy(update={"trial_documents": canonical_trial})
    inputs = _validated_inputs(kind, inputs)
    pins = _pins()
    reused = {}
    reused_members: dict[tuple[str, ...], _EncodedMember] = {}
    if document_memo is not None:
        reused = {
            name: entry
            for name in descriptor.documents
            if (entry := document_memo.lookup(spec, name)) is not None
        }
        reused_members = {path: entry for path, key in keyed.items() if (entry := document_memo.member(key)) is not None}
    placeholders = {path: _member_placeholder(key[1], key[2]) for path, key in keyed.items()}
    projected_fields = {name: entry.projection for name, entry in reused.items()}
    trial = reused_members.get(("trial_documents",))
    if trial is not None:
        projected_fields["trial_documents"] = placeholders["trial_documents",]
    if reused_params := {path[1]: placeholders[path] for path in reused_members if path[0] == "params"}:
        spec = spec.model_copy(update={"params": spec.params | reused_params})  # type: ignore[union-attr]
    projection = encode(
        spec, descriptor.spec_type, pins, projected_fields=projected_fields,
    )
    train_task = None
    if isinstance(spec, (DocumentTrainingRequestSpec, SynthesisRequestSpec)) and trial is None:
        for model in _trial_model_projections(projection):
            omit_model_presentation(model, keyed_root_ports=True)
    if descriptor is DOCUMENT_TRAIN_REQUEST:
        if capture_train_task:
            train_task = _encoded_train_task(projection) if trial is None else (
                trial.task if not _may_spell_unsafe_integer(projection) else None
            )
    documents = {}
    for name in descriptor.documents:
        if name in reused:
            digest, data = reused[name].digest, reused[name].data
        else:
            data = canonical_json_v2_bytes(projection[name])
            digest = sha256_bytes(data)
            if document_memo is not None:
                document_memo.remember(spec, name, projection[name], digest, data)
        projection[name] = digest
        documents[digest] = data

    envelope = {
        "schema": descriptor.storage_schema,
        "kind": kind,
        "inputs": {
            role: [encode(member, InputMember, pins) for member in members]
            for role, members in inputs.items()
        },
    }
    if train_task is not None and _may_spell_unsafe_integer(envelope["inputs"]):
        train_task = None
    preimage = _request_preimage(kind, projection, inputs, descriptor.storage_schema)
    validate_canonical_json_v2(preimage)
    assert not refused, "the request codec accepted a value that content_digest refuses"
    del preimage["spec"]
    identity_fields = canonical_json_v2_bytes(preimage)
    members = {}
    for path, key in keyed.items():
        if (entry := reused_members.get(path)) is None:
            *parents, name = path
            owner = projection
            for parent in parents:
                owner = owner[parent]
            value, owner[name] = owner[name], placeholders[path]
            entry = _EncodedMember(canonical_json_v2_bytes(value), _encoded_train_task({"trial_documents": value})
                                   if path == ("trial_documents",) and descriptor is DOCUMENT_TRAIN_REQUEST else None)
            assert document_memo is not None
            document_memo._members[key] = entry
        members[placeholders[path]] = entry.data
    canonical_spec = _splice(canonical_json_v2_bytes(projection), members)
    return EncodedRequest(
        id=kind + ":" + sha256_bytes(_append_spec(identity_fields, canonical_spec)),
        data=_append_spec(canonical_json_v2_bytes(envelope), canonical_spec),
        documents=documents,
        train_task=train_task,
    )


def _read_object(data: bytes, *, nullable: bool = False) -> dict | None:
    value = strict_json_loads(data)
    if value is None and nullable and data == b"null":
        return None
    if not isinstance(value, dict) or canonical_json_v2_bytes(value) != data:
        raise ValueError("Expected a canonical request object")
    return value


def decode_request(data: bytes, read_document: Callable[[str], bytes]) -> DecodedRequest:
    """Verify stored bytes and fill pinned values before validating the request."""
    kind, spec, inputs = _restore_request(_read_object(data), read_document)
    encoded = encode_request(spec, inputs)
    if encoded.data != data:
        raise ValueError("Stored request object is not minimal or did not round-trip")
    return DecodedRequest(kind=kind, spec=spec, inputs=inputs, id=encoded.id)


def restore_request(request_id: RequestId, data: bytes, read_document: Callable[[str], bytes]) -> DecodedRequest:
    """The decoded request that Plan encoded as ``data`` under ``request_id``, not encoded again to check it.

    Stored bytes need `decode_request`.
    """
    kind, spec, inputs = _restore_request(from_json(data), read_document)
    return DecodedRequest(kind=kind, spec=spec, inputs=inputs, id=request_id)


def restore_encoded_spec(data: bytes, read_document: Callable[[str], bytes]) -> RequestSpec:
    """Return the spec that decoding a request gives, for bytes that Plan encoded.

    It differs from the spec that was encoded, for example in a Model's names. Stored bytes need `decode_request`, which
    also checks that they encode the spec they give. Specs decoded with equal `trial_documents` share them, and equal
    documents within them are one object; so are equal members of `params`, and equal items of those.
    """
    return _restore_request(from_json(data), read_document)[1]


def _restore_request(
    payload: dict, read_document: Callable[[str], bytes],
) -> tuple[RequestKind, RequestSpec, RequestInputs]:
    if payload.keys() != {"schema", "kind", "spec", "inputs"}:
        raise ValueError("Unsupported stored request envelope")
    kind = payload["kind"]
    if (
        not isinstance(kind, str)
        or kind not in REQUEST_KINDS
        or not isinstance(payload["spec"], dict)
    ):
        raise ValueError("Unknown request kind or invalid stored request spec")
    descriptor = stored_request_descriptor(payload["schema"], kind)
    spec_payload = dict(payload["spec"])
    fields = _identity_contract()["fields"]
    input_groups = payload["inputs"]
    if not isinstance(input_groups, dict) or not all(
        isinstance(group, list) for group in input_groups.values()
    ):
        raise ValueError("Invalid stored request input groups")
    inputs = _validated_inputs(
        kind,
        {
            role: tuple(decode(member, InputMember, fields) for member in group)
            for role, group in input_groups.items()
        }
    )
    for name in descriptor.documents:
        digest = spec_payload.get(name)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(f"Invalid request document digest for {name}")
        document = read_document(digest)
        if sha256_bytes(document) != digest:
            raise ValueError(f"Invalid request document bytes for {name}")
        spec_payload[name] = _read_object(document)
    if descriptor.spec_type in (EvaluationRequestSpec, AnalysisRequestSpec):
        params = spec_payload.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("Invalid stored request params")
        restored = decode(spec_payload | {"params": {}}, descriptor.spec_type, fields)
        spec = descriptor.spec_type.model_validate_json(json.dumps(restored))
        return kind, spec.model_copy(update={"params": freeze_json({
            name: _shared_parameter(value) for name, value in params.items()
        })}), inputs
    if descriptor.spec_type not in (DocumentTrainingRequestSpec, SynthesisRequestSpec):
        restored = decode(spec_payload, descriptor.spec_type, fields)
        return kind, descriptor.spec_type.model_validate_json(json.dumps(restored)), inputs
    trial_key = descriptor.spec_type, sha256(to_json(spec_payload.get("trial_documents"))).digest()
    if (trial := _RESTORED_TRIALS.get(trial_key)) is not None:
        restored = decode(spec_payload | {"trial_documents": None}, descriptor.spec_type, fields)
        restored["trial_documents"] = trial.projection
        spec = descriptor.spec_type.model_validate_json(json.dumps(restored))
        return kind, spec.model_copy(update={"trial_documents": trial.documents}), inputs
    try:
        for model in _trial_model_projections(spec_payload):
            restore_model_display_names(model, keyed_root_ports=True)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Invalid stored managed model projection") from error
    restored = decode(spec_payload, descriptor.spec_type, fields)
    spec = descriptor.spec_type.model_validate_json(json.dumps(restored))
    assert isinstance(spec, (DocumentTrainingRequestSpec, SynthesisRequestSpec))
    projection = restored["trial_documents"]
    trial = _RestoredTrial(freeze_json(projection), _shared_trial_documents(spec.trial_documents, projection))
    _RESTORED_TRIALS.put(trial_key, trial)
    return kind, spec.model_copy(update={"trial_documents": trial.documents}), inputs


_PARAMETERS: Recent[bytes, list | dict] = Recent(4096)
"""Lists and mappings in the `params` of decoded Evaluate and Analyze requests, by the digest of their JSON."""


def _shared_parameter(value: JsonValue) -> JsonValue:
    """``value``, a member of a stored request's `params`, or an equal one decoded before; its items are shared too.

    Stored `params` are plain JSON: they hold no pinned model to fill, so their stored form is the decoded one.
    """
    if not isinstance(value, (list, dict)):
        return value
    digest = sha256(to_json(value)).digest()
    if (found := _PARAMETERS.get(digest)) is None:
        found = freeze_json(list(map(_shared_item, value)) if isinstance(value, list) else {
            name: _shared_item(item) for name, item in value.items()
        })
        _PARAMETERS.put(digest, found)
    return found


def _shared_item(item: JsonValue) -> JsonValue:
    if not isinstance(item, (list, dict)):
        return item
    digest = sha256(to_json(item)).digest()
    if (found := _PARAMETERS.get(digest)) is None:
        _PARAMETERS.put(digest, found := freeze_json(item))
    return found


@dataclass(frozen=True)
class _RestoredTrial:
    """A request's `trial_documents` as decoding restores it: the projection validated, and the documents."""

    projection: Any
    documents: TrialDocuments


_RESTORED_TRIALS: Recent[tuple[type[RequestSpec], bytes], _RestoredTrial] = Recent(256)
"""By spec type and the stored projection's bytes; requests that store equal `trial_documents` share one."""

_TRIAL_MEMBERS: Recent[tuple[type[BaseModel], bytes], BaseModel] = Recent(1024)
"""Documents of decoded `trial_documents`, by type and validated projection: equal documents are one object."""


def _shared_trial_documents(documents: TrialDocuments, projection: dict[str, Any]) -> TrialDocuments:
    """``documents`` with each Model, Task and Objective replaced by an equal one decoded before, if any."""

    def shared[T: BaseModel](value: T, member: Any) -> T:
        key = type(value), sha256(to_json(member)).digest()
        if (found := _TRIAL_MEMBERS.get(key)) is None:
            _TRIAL_MEMBERS.put(key, found := value)
        return cast(T, found)

    update: dict[str, Any] = {"model": shared(documents.model, projection["model"])}
    if documents.task is not None:
        update["task"] = shared(documents.task, projection["task"])
    update["objective"] = shared(documents.objective, projection["objective"])
    if (unplaced := documents.unplaced) is not None:
        update["unplaced"] = unplaced.model_copy(update={
            "model": shared(unplaced.model, projection["unplaced"]["model"]),
            "task": shared(unplaced.task, projection["unplaced"]["task"]),
        })
    return documents.model_copy(update=update)


def retained_request_inputs(
    request: DecodedRequest, excluded: Mapping[str, Collection[str]],
) -> RequestInputs:
    """Keep authored order while projecting a proved absence out of a gathered input."""
    if not excluded.keys() <= request.inputs.keys():
        raise ValueError("Excluded inputs must name authored roles")
    retained = {}
    for role, members in request.inputs.items():
        absent = set(excluded.get(role, ()))
        if not absent <= {member.key for member in members if isinstance(member.reference, ProductRef)}:
            raise ValueError(f"Excluded members must name producer products for {role!r}")
        retained[role] = tuple(member for member in members if member.key not in absent)
    return retained


def effective_binding_id(
    request: DecodedRequest, inputs: EffectiveInputs, *, excluded: Mapping[str, Collection[str]] | None = None,
) -> EffectiveBindingId:
    """Project verified bindings to a separately scoped successful-result lookup key."""
    retained = retained_request_inputs(request, excluded) if excluded else request.inputs
    if inputs.keys() != retained.keys():
        raise ValueError("Effective inputs must cover the authored input roles")
    sources = {}
    for role, members in inputs.items():
        authored = retained[role]
        grouped = by_member(members)
        if tuple(grouped) != tuple(member.key for member in authored):
            raise ValueError(f"Effective inputs must preserve authored member order for {role!r}")
        for items, source in zip(grouped.values(), authored, strict=True):
            if isinstance(source.reference, ContentRef) and (items[0].content != source.reference or len(items) != 1):
                raise ValueError(f"Effective input differs from frozen content for {role}.{source.key}")
        sources[role] = {source.key: source for source in authored}
    encoded = encode_request(request.spec, request.inputs)
    if encoded.id != request.id:
        raise ValueError("Effective binding requires an authenticated authored request")
    normalized = json.loads(encoded.data)
    preimage = {
        "identity": _EFFECTIVE_IDENTITY,
        "kind": normalized["kind"],
        "spec": normalized["spec"],
        "inputs": {
            role: [
                {
                    "key": member.key,
                    "content": member.content.model_dump(mode="json"),
                    "descriptor": member.descriptor,
                    **sources[role][member.key].model_dump(mode="json", include={"labels", "numbers"}),
                }
                for member in members
            ]
            for role, members in inputs.items()
        },
    }
    if normalized["schema"] != _STORAGE_SCHEMA:
        preimage["schema"] = normalized["schema"]
    return f"effective:{sha256_bytes(canonical_json_v2_bytes(preimage))}"
