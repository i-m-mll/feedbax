"""Model-driven codec for the kernel's minimal request documents."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from operator import or_
from enum import Enum
from functools import cache, reduce
from types import UnionType
from typing import Annotated, Any, ForwardRef, Literal, TypeAliasType, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, TypeAdapter

from feedbax.contracts.acausal import AcausalGraphSpec
from feedbax.contracts.array_values import (
    ARRAY_VALUE_SCHEMA_ID,
    ARRAY_VALUE_SCHEMA_VERSION,
    ConstantArrayValueSpec,
    SparseCooArrayValueSpec,
    _parse_array_value_payload,
)
from feedbax.contracts.canonical_json import canonical_json_v2_bytes, validate_canonical_json_v2
from feedbax.contracts.graph import (
    ComponentSpec,
    GraphSpec,
    RetainedObservableSpec,
)
from feedbax.contracts.objective_document import ObjectiveTerm
from feedbax.contracts.request_identity_guard import (
    IdentityAbsent, IdentityAuthoredAlternative, IdentityUntaggedFamily, IdentityWideInteger,
)
from feedbax.contracts.request_refs import ReferenceValue
from feedbax.contracts.task_document import Variable


_SAFE_INT = (1 << 53) - 1
_SCALARS = frozenset({str, int, float, bool})
_WIRE_FIELDS = frozenset({"schema_id", "schema_version"})
_FAMILY = "$family"
_OPAQUE = "$json"
_PRESENTATION = {(GraphSpec, "metadata"), (AcausalGraphSpec, "metadata"), (ObjectiveTerm, "name"), (Variable, "marker")}
_REQUIRED_STORED = {(RetainedObservableSpec, "id")}


def _annotation(annotation: Any) -> Any:
    while True:
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
        else:
            return annotation


@cache
def _model_choices(annotation: Any) -> tuple[type[BaseModel], ...]:
    annotation = _annotation(annotation)
    if get_origin(annotation) in (Union, UnionType):
        return tuple(model for part in get_args(annotation) for model in _model_choices(part))
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return (annotation,)
    return ()


def _opaque_mapping(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, UnionType) and any(
        part is Any or get_origin(part) is dict for part in get_args(annotation)
    )


def _tagged(annotation: Any) -> bool:
    choices = _model_choices(annotation)
    return len(choices) > 1 or bool(choices) and _opaque_mapping(annotation)


def _wire(model: type[BaseModel], name: str) -> bool:
    field = model.model_fields[name]
    return name in _WIRE_FIELDS and isinstance(field.default, str)


def _omitted(model: type[BaseModel], name: str) -> bool:
    return _wire(model, name) or (model, name) in _PRESENTATION


def _model_key(model: type[BaseModel]) -> str:
    return f"{model.__module__}.{model.__qualname__}"


def _family(model: type[BaseModel]) -> str:
    if issubclass(model, ReferenceValue):
        if name := getattr(model, "identity_family", None):
            return name
        if kind := model.model_fields.get("kind"):
            return kind.default
    field = model.model_fields.get("schema_id")
    return (
        field.default if field is not None and isinstance(field.default, str) else _model_key(model)
    )


def _sequence_annotation(annotation: Any, index: int) -> Any:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is tuple and args and args[-1] is not Ellipsis:
        return args[index] if index < len(args) else Any
    return args[0] if origin in (list, tuple) and args else Any


def _mapping_annotation(annotation: Any) -> Any:
    args = get_args(annotation)
    return args[1] if get_origin(annotation) is dict and args else Any


def _container_annotation(annotation: Any, origin: type) -> Any:
    if get_origin(annotation) in (Union, UnionType):
        choices = [shape for part in get_args(annotation) if get_origin(shape := _annotation(part)) is origin]
        if len(choices) == 1:
            return choices[0]
    return annotation


def _array_parameters(value: Any, *, decode: bool) -> Any:
    if isinstance(value, list):
        return [_array_parameters(item, decode=decode) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("schema_id") != ARRAY_VALUE_SCHEMA_ID:
        return {key: _array_parameters(item, decode=decode) for key, item in value.items()}

    if decode:
        encoded = {**value, "schema_version": ARRAY_VALUE_SCHEMA_VERSION}
        if encoded["dtype"] in {"int64", "uint64"}:
            if encoded["encoding"] == "constant":
                encoded["value"] = int(encoded["value"])
            else:
                encoded["fill"] = int(encoded["fill"])
                encoded["entries"] = [
                    {**entry, "value": int(entry["value"])} for entry in encoded["entries"]
                ]
        return encoded

    array = _parse_array_value_payload(value)
    assert array is not None
    result = array.model_dump(mode="json", exclude={"schema_version"})
    if array.dtype in {"int64", "uint64"}:
        if isinstance(array, ConstantArrayValueSpec):
            result["value"] = str(array.value)
        elif isinstance(array, SparseCooArrayValueSpec):
            result["fill"] = str(array.fill)
            result["entries"] = [
                {**entry, "value": str(entry["value"])} for entry in result["entries"]
            ]
    return result


def _wide_integer(model: type[BaseModel], name: str) -> bool:
    return any(isinstance(item, IdentityWideInteger) for item in model.model_fields[name].metadata)


@cache
def _authored_alternative(model: type[BaseModel], name: str) -> type | None:
    return next(
        (item.value_type for item in model.model_fields[name].metadata if isinstance(item, IdentityAuthoredAlternative)),
        None,
    )


@cache
def _untagged_family(model: type[BaseModel], name: str) -> type[BaseModel] | None:
    return next(
        (item.model for item in model.model_fields[name].metadata if isinstance(item, IdentityUntaggedFamily)),
        None,
    )


@cache
def _field_annotation(model: type[BaseModel], name: str) -> Any:
    annotation = model.model_fields[name].annotation
    if isinstance(annotation, ForwardRef):
        annotation = get_type_hints(model, include_extras=True)[name]
    if (authored := _authored_alternative(model, name)) is not None:
        choices = get_args(annotation)
        if get_origin(annotation) not in (Union, UnionType) or authored not in choices:
            raise ValueError(f"Missing authored alternative in {model.__name__}.{name}")
        return reduce(or_, (part for part in choices if part is not authored))
    return annotation


def same_typed_value(left: Any, right: Any) -> bool:
    """Check exact value types before comparing structurally."""
    if left is right:
        return True
    value_type = type(left)
    if value_type is not type(right):
        return False
    if value_type in _SCALARS:
        return left == right
    if isinstance(left, Enum):
        return False
    if isinstance(left, BaseModel):
        for name in value_type.model_fields:
            if not same_typed_value(getattr(left, name), getattr(right, name)):
                return False
        return True
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        for key, value in left.items():
            if type(key) is not str or not same_typed_value(value, right[key]):
                return False
        return True
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return False
        for a, b in zip(left, right):
            if not same_typed_value(a, b):
                return False
        return True
    return False


@dataclass(slots=True)
class _EncodingField:
    name: str
    annotation: Any
    wire_default: str | None
    wide_integer: bool
    array_parameters: bool
    authored_alternative: type | None
    untagged_family: type[BaseModel] | None
    absent: Any
    projected_absence: tuple[Any, bytes] | None = None


_NO_ABSENCE = object()


def _encoding_field(
    model: type[BaseModel], name: str, *, absent: Any = _NO_ABSENCE,
) -> _EncodingField:
    return _EncodingField(
        name,
        _field_annotation(model, name),
        model.model_fields[name].default if _wire(model, name) else None,
        _wide_integer(model, name),
        model is ComponentSpec and name == "params",
        _authored_alternative(model, name),
        _untagged_family(model, name),
        absent,
    )


def _encoding_fields(model: type[BaseModel], rows: Mapping) -> tuple[_EncodingField, ...]:
    return tuple(
        _encoding_field(model, name, absent=rows.get(name, {}).get("absent", _NO_ABSENCE))
        for name in model.model_fields
        if (model, name) not in _PRESENTATION
    )


class PinnedFields:
    """Reuse verified absent projections. A model whose validator is rebuilt has its fields read again."""

    def __init__(self, fields: Mapping) -> None:
        self.fields = fields
        self._annotations: dict[int, tuple[Any, Any]] = {}
        self._model_fields: dict[type[BaseModel], tuple[object, tuple[_EncodingField, ...]]] = {}

    def annotation(self, annotation: Any) -> Any:
        key = id(annotation)
        entry = self._annotations.get(key)
        if entry is None:
            entry = self._annotations[key] = (annotation, _annotation(annotation))
        return entry[1]

    def encoding_fields(self, model: type[BaseModel]) -> tuple[_EncodingField, ...]:
        validator = model.__pydantic_validator__
        cached = self._model_fields.get(model)
        if cached is not None and cached[0] is validator:
            return cached[1]
        fields = _encoding_fields(model, self.fields[_model_key(model)])
        self._model_fields[model] = (validator, fields)
        return fields

    def is_absent(self, field: _EncodingField, projected: Any) -> bool:
        if field.projected_absence is None:
            absent = _project_absent(field, self)
            field.projected_absence = (absent, canonical_json_v2_bytes(absent))
        absent, data = field.projected_absence
        if same_typed_value(projected, absent):
            return True

        # Only numbers can have the same canonical bytes across distinct JSON types.
        actual_type, absent_type = type(projected), type(absent)
        if actual_type is str and absent_type is str:
            # A string the request refuses is refused where its path is known.
            return False
        if actual_type in (int, float) and absent_type in (int, float):
            validate_canonical_json_v2(projected)
            return projected == absent
        if (
            actual_type is not absent_type
            or actual_type not in (dict, list)
            or (actual_type is dict and projected.keys() != absent.keys())
            or (actual_type is list and len(projected) != len(absent))
        ):
            validate_canonical_json_v2(projected)
            return False
        return canonical_json_v2_bytes(projected) == data


def _encode_field(
    field: _EncodingField, value: Any, pins: PinnedFields | None, *, explicit: bool = False
) -> Any:
    if field.authored_alternative is not None and isinstance(value, field.authored_alternative):
        raise ValueError(f"{field.name} contains unresolved authored text")
    if value is not None and field.wide_integer:
        return str(value) if abs(value) > _SAFE_INT else value
    if field.array_parameters:
        return _array_parameters(value, decode=False)
    return encode(value, field.annotation, pins, explicit=explicit, untagged_family=field.untagged_family)


def encode(
    value: Any,
    annotation: Any,
    pins: PinnedFields | None = None,
    *,
    explicit: bool = False,
    projected_fields: Mapping[str, Any] | None = None,
    untagged_family: type[BaseModel] | None = None,
) -> Any:
    """Project a typed value into JSON. With pins, omit equal absent values."""
    if value is None or type(value) in _SCALARS:
        return value
    annotation = _annotation(annotation) if pins is None else pins.annotation(annotation)
    if isinstance(value, BaseModel):
        model = type(value)
        fields = _encoding_fields(model, {}) if pins is None else pins.encoding_fields(model)
        result = {}
        if model is not untagged_family and _tagged(annotation):
            result[_FAMILY] = _family(model)
        for field in fields:
            name = field.name
            item = getattr(value, name)
            if field.wire_default is not None:
                if item != field.wire_default:
                    raise ValueError(
                        f"Normalize the wire version before encoding {model.__name__}.{name}"
                    )
                continue
            if explicit and name not in value.model_fields_set:
                continue
            projected = (
                projected_fields[name]
                if projected_fields is not None and name in projected_fields
                else _encode_field(field, item, pins, explicit=explicit)
            )
            if pins is not None and field.absent is not _NO_ABSENCE and pins.is_absent(field, projected):
                continue
            result[name] = projected
        return result
    if isinstance(value, dict):
        if _model_choices(annotation) and _opaque_mapping(annotation):
            return {_FAMILY: _OPAQUE, "value": encode(value, Any, pins, explicit=explicit)}
        member = _mapping_annotation(_container_annotation(annotation, dict))
        return {key: encode(item, member, pins, explicit=explicit) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        shape = _container_annotation(annotation, type(value))
        return [
            encode(item, _sequence_annotation(shape, index), pins, explicit=explicit, untagged_family=untagged_family)
            for index, item in enumerate(value)
        ]
    if isinstance(value, Enum):
        return value.value
    return value


def _project_absent(field: _EncodingField, pins: PinnedFields) -> Any:
    annotation = field.annotation
    value = field.absent
    if not isinstance(value, (dict, list)) or not value and not _model_choices(annotation):
        return value
    restored = decode(value, annotation, pins.fields, untagged_family=field.untagged_family)
    validated = TypeAdapter(annotation).validate_json(json.dumps(restored))
    return _encode_field(field, validated, pins)


def _decode_model(model: type[BaseModel], value: dict, pins: Mapping) -> dict:
    rows = pins[_model_key(model)]
    fields = model.model_fields
    if unexpected := value.keys() - rows.keys():
        raise ValueError(f"Unknown stored fields for {model.__name__}: {sorted(unexpected)}")
    result = {}
    for name, row in rows.items():
        if name in value:
            item = value[name]
        elif "absent" in row:
            item = row["absent"]
        else:
            raise ValueError(f"Missing required stored field: {model.__name__}.{name}")
        if isinstance(item, str) and _wide_integer(model, name):
            item = int(item)
        if model is ComponentSpec and name == "params":
            item = _array_parameters(item, decode=True)
        result[fields[name].alias or name] = decode(
            item, _field_annotation(model, name), pins, untagged_family=_untagged_family(model, name),
        )
    for name in fields:
        if _wire(model, name):
            result[fields[name].alias or name] = fields[name].default
    return result


def decode(
    value: Any, annotation: Any, pins: Mapping, *, untagged_family: type[BaseModel] | None = None,
) -> Any:
    """Fill pinned values recursively before model validation can apply author defaults."""
    annotation = _annotation(annotation)
    choices = _model_choices(annotation)
    if isinstance(value, dict) and choices:
        if not _tagged(annotation):
            return _decode_model(choices[0], value, pins)
        if _FAMILY not in value and untagged_family is not None:
            return _decode_model(untagged_family, value, pins)
        family = value.get(_FAMILY)
        if family == _OPAQUE and _opaque_mapping(annotation):
            if value.keys() != {_FAMILY, "value"} or not isinstance(value["value"], dict):
                raise ValueError("Invalid opaque value in stored request")
            return value["value"]
        for model in choices:
            if model is not untagged_family and _family(model) == family:
                return _decode_model(
                    model, {key: item for key, item in value.items() if key != _FAMILY}, pins
                )
        raise ValueError(f"Unknown stored model family: {family!r}")
    if isinstance(value, dict):
        member = _mapping_annotation(_container_annotation(annotation, dict))
        return {key: decode(item, member, pins) for key, item in value.items()}
    if isinstance(value, list):
        shape = _container_annotation(annotation, list)
        if get_origin(shape) is not list:
            shape = _container_annotation(annotation, tuple)
        return [
            decode(item, _sequence_annotation(shape, index), pins, untagged_family=untagged_family)
            for index, item in enumerate(value)
        ]
    return value


def _enumerated_values(annotation: Any) -> list[Any]:
    annotation = _annotation(annotation)
    if get_origin(annotation) is Literal:
        return list(get_args(annotation))
    if get_origin(annotation) in (Union, UnionType):
        return [value for part in get_args(annotation) for value in _enumerated_values(part)]
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return [member.value for member in annotation]
    return []


def _union_families(annotation: Any, aliases: frozenset[Any] = frozenset()) -> set[str]:
    if isinstance(annotation, TypeAliasType):
        if annotation in aliases:
            return set()
        aliases = aliases | {annotation}
    annotation = _annotation(annotation)
    choices = _model_choices(annotation)
    if _tagged(annotation):
        names = {_family(model) for model in choices}
        if len(names) != len(choices) or _OPAQUE in names:
            raise ValueError(f"Ambiguous model families in request annotation: {annotation}")
        if _opaque_mapping(annotation):
            names.add(_OPAQUE)
        return names
    return {family for child in get_args(annotation) for family in _union_families(child, aliases)}


def describe_models(roots: Iterable[type[BaseModel]]) -> dict[str, Any]:
    """Generate typed absent values and enumerated spellings for reachable models."""
    descriptions: dict[str, Any] = {}
    visited_aliases: set[TypeAliasType] = set()

    def visit(annotation: Any) -> None:
        if isinstance(annotation, TypeAliasType):
            if annotation in visited_aliases:
                return
            visited_aliases.add(annotation)
        annotation = _annotation(annotation)
        if not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
            if get_origin(annotation) is not Literal:
                for member in get_args(annotation):
                    visit(member)
            return
        key = _model_key(annotation)
        if key in descriptions:
            return
        fields: dict[str, Any] = {}
        descriptions[key] = fields
        for name, field in annotation.model_fields.items():
            member = _field_annotation(annotation, name)
            if _omitted(annotation, name):
                continue
            row: dict[str, Any] = {}
            if families := _union_families(member):
                row["families"] = sorted(families)
            if (untagged := _untagged_family(annotation, name)) is not None:
                if _family(untagged) not in families:
                    raise ValueError(f"Unknown untagged family in {annotation.__name__}.{name}")
                row["untagged_family"] = _family(untagged)
            if values := _enumerated_values(member):
                row["values"] = sorted(values, key=canonical_json_v2_bytes)
            if not field.is_required() and (annotation, name) not in _REQUIRED_STORED:
                encoding_field = _encoding_field(annotation, name)
                absence = next(
                    (item for item in field.metadata if isinstance(item, IdentityAbsent)), None
                )
                if absence is None:
                    default = field.get_default(call_default_factory=True)
                    second = field.get_default(call_default_factory=True)
                    if canonical_json_v2_bytes(_encode_field(encoding_field, default, None)) != (
                        canonical_json_v2_bytes(_encode_field(encoding_field, second, None))
                    ):
                        raise ValueError(
                            f"Non-deterministic default needs a pinned absent value: {key}.{name}"
                        )
                else:
                    default = absence.value
                row["absent"] = _encode_field(encoding_field, default, None, explicit=True)
            fields[name] = row
            visit(member)

    for root in roots:
        visit(root)
    return descriptions
