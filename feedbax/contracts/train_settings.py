"""Resolve and normalize the settings of one installed Train method."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from functools import cache, partial
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, TypeAliasType, Union, get_args, get_origin

from pydantic import (
    BaseModel, JsonValue, ValidationError, ValidationInfo, ValidatorFunctionWrapHandler,
    WithJsonSchema, WrapValidator, create_model,
)

from feedbax.contracts.base import validation_failures
from feedbax.contracts.combinations import DEFAULT_COMBINATION_LIMIT
from feedbax.contracts.expression_sequence import sequence_definition
from feedbax.contracts.expression_text import parse_sequence_rule

if TYPE_CHECKING:
    from feedbax.contracts.request_specs import DocumentTrainingRequestSpec


class TrainMethodSettings(Protocol):
    @property
    def key(self) -> str: ...

    @property
    def settings_model(self) -> type[BaseModel]: ...


class TrainSettingsResolver[MethodT: TrainMethodSettings](Protocol):
    def resolve(self, key: str) -> MethodT: ...


_SEQUENCE_FORMAT = "feedbax-sequence"
_RuleText = Annotated[str, WithJsonSchema({"type": "string", "format": _SEQUENCE_FORMAT})]
_LOWER_SEQUENCE_RULES = {"lower_sequence_rules": True}


def _lower_sequence(value, validate: ValidatorFunctionWrapHandler, info: ValidationInfo, *, tuple_type: bool):
    if not isinstance(value, str) or info.context is not _LOWER_SEQUENCE_RULES:
        return validate(tuple(value) if tuple_type and isinstance(value, list) else value)
    parsed = parse_sequence_rule(value)
    if isinstance(parsed, tuple):
        raise ValueError(parsed[0].reason)
    sequence = sequence_definition(parsed.value)
    if sequence.unit is not None:
        raise ValueError("A number sequence in Train settings has no units.")
    if sequence.count > DEFAULT_COMBINATION_LIMIT:
        raise ValueError(f"A sequence rule may generate at most {DEFAULT_COMBINATION_LIMIT:,} numbers.")
    expanded = tuple(sequence.numbers()) if tuple_type else list(sequence.numbers())
    try:
        return validate(expanded)
    except ValidationError as error:
        raise ValueError(validation_failures(error)[0].message) from error


def _bare(annotation):
    while isinstance(annotation, TypeAliasType) or get_origin(annotation) is Annotated:
        annotation = annotation.__value__ if isinstance(annotation, TypeAliasType) else get_args(annotation)[0]
    return annotation


def _number(annotation) -> bool:
    annotation = _bare(annotation)
    if get_origin(annotation) in (Union, UnionType):
        return all(_number(member) for member in get_args(annotation))
    return annotation in (int, float)


def _number_sequence(annotation) -> bool:
    annotation = _bare(annotation)
    members = tuple(member for member in get_args(annotation) if member is not Ellipsis)
    return get_origin(annotation) in (list, tuple, Sequence) and bool(members) and all(map(_number, members))


def _authored_annotation(annotation):
    if _number_sequence(annotation):
        lower = partial(_lower_sequence, tuple_type=get_origin(_bare(annotation)) is tuple)
        return Annotated[Union[annotation, _RuleText], WrapValidator(lower)]
    origin, args = get_origin(annotation), get_args(annotation)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return authored_train_settings_model(annotation)
    if isinstance(annotation, TypeAliasType):
        changed = _authored_annotation(annotation.__value__)
        return annotation if changed is annotation.__value__ else changed
    if origin is Annotated:
        base = _authored_annotation(args[0])
        return annotation if base is args[0] else Annotated[base, *args[1:]]
    if origin in (Union, UnionType) and str not in tuple(map(_bare, args)):
        members = tuple(map(_authored_annotation, args))
        return annotation if members == args else Union[members]
    return annotation


@cache
def authored_train_settings_model(model: type[BaseModel]) -> type[BaseModel]:
    """Give each numeric list field a text form while retaining its declared list constraints."""
    fields = {}
    changed = False
    for name, field in model.model_fields.items():
        original = field.rebuild_annotation()
        annotation = _authored_annotation(original)
        changed |= annotation is not original
        authored = copy(field)
        authored.metadata = []
        fields[name] = (annotation, authored)
    if not changed:
        return model
    return create_model(f"{model.__name__}Authored", __config__=model.model_config, **fields)


def is_train_sequence_schema(node: dict) -> bool:
    return node.get("format") == _SEQUENCE_FORMAT or any(map(is_train_sequence_schema, node.get("anyOf", ())))


def validate_train_settings(model: type[BaseModel], raw: JsonValue) -> BaseModel:
    try:
        return model.model_validate(raw, extra="forbid")
    except ValidationError:
        authored = authored_train_settings_model(model)
        if authored is model:
            raise
    expanded = authored.model_validate(raw, context=_LOWER_SEQUENCE_RULES, extra="forbid")
    return model.model_validate(expanded.model_dump(exclude_unset=True), by_name=True, extra="forbid")


def _members(annotation: Any) -> tuple[Any, ...]:
    """A union's members other than None; any other annotation alone."""
    if get_origin(annotation) not in (Union, UnionType):
        return (annotation,)
    return tuple(_bare(member) for member in get_args(annotation) if member is not NoneType)


def _tagged(member: Any, part: str) -> bool:
    """Whether ``part`` is the value of one of the class ``member``'s fixed fields: its tag in a discriminated union."""
    return isinstance(member, type) and issubclass(member, BaseModel) and any(
        get_origin(_bare(field.annotation)) is Literal and part in get_args(_bare(field.annotation))
        for field in member.model_fields.values()
    )


def _label(member: Any) -> str:
    """The label pydantic gives a member of a plain union, for the members it labels by their type."""
    return member.__name__ if isinstance(member, type) else str(member).removeprefix("typing.")


def settings_error_path(model: type[BaseModel], loc: tuple[int | str, ...]) -> tuple[str, ...]:
    """The path below the settings of the value a validation error of ``model`` is about.

    Pydantic's ``loc`` also names the member of a union it validated against, by its tag in a discriminated union and
    by a label of its type otherwise. Those segments name no setting, so the path leaves them out. A number sequence is
    one setting, so the path ends at it.
    """
    path: list[str] = []
    annotation: Any = model
    for part in map(str, loc):
        members = _members(_bare(annotation))
        if len(members) > 1:
            annotation = next((member for member in members if _tagged(member, part) or _label(member) == part), None)
            continue
        annotation = members[0]
        path.append(part)
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            field = annotation.model_fields.get(part)
            annotation = field.annotation if field is not None else None
        elif get_origin(annotation) in (list, Sequence):
            annotation = get_args(annotation)[0] if get_args(annotation) else None
        elif get_origin(annotation) is tuple:
            args = [arg for arg in get_args(annotation) if arg is not Ellipsis]
            annotation = args[0] if args else None
        elif get_origin(annotation) in (dict, Mapping):
            annotation = get_args(annotation)[1] if get_args(annotation) else None
        else:
            annotation = None
        if any(map(_number_sequence, _members(_bare(annotation)))):
            break
    return tuple(path)


def normalize_train_method[MethodT: TrainMethodSettings](
    request: DocumentTrainingRequestSpec, registry: TrainSettingsResolver[MethodT],
) -> tuple[DocumentTrainingRequestSpec, MethodT, BaseModel]:
    try:
        method = registry.resolve(request.method)
    except KeyError as error:
        raise ValueError(f"/method: {error.args[0]}") from error
    settings = validate_train_settings(method.settings_model, request.settings)
    return request.model_copy(update={
        "method": method.key,
        "seed": 0 if request.seed is None else request.seed,
        "settings": settings.model_dump(mode="json"),
    }), method, settings


def train_sweep_basis(
    payload: dict[str, JsonValue], path: str, registry: TrainSettingsResolver[TrainMethodSettings] | None,
) -> dict[str, JsonValue]:
    """Expose a missing declared Train setting for a sweep replacement."""
    from feedbax.contracts.manifest import OverridePatch
    from feedbax.contracts.matrix_core import apply_stored_patch_copy

    root, *parts = path.split(".")
    if root != "settings" or not parts or not isinstance((settings := payload.get("settings")), dict):
        return payload
    value = settings
    for index, name in enumerate(parts):
        if not isinstance(value, dict):
            return payload
        if name not in value:
            break
        value = value[name]
    else:
        return payload
    if registry is None or not isinstance((method := payload.get("method")), str):
        return payload
    try:
        model = authored_train_settings_model(registry.resolve(method).settings_model)
        effective: JsonValue = model.model_validate(settings, extra="forbid").model_dump(mode="json")
    except (KeyError, ValidationError):
        return payload
    missing = None
    for offset, name in enumerate(parts):
        if not isinstance(effective, dict) or name not in effective:
            return payload
        effective = effective[name]
        if offset == index:
            missing = effective
    return apply_stored_patch_copy(payload, OverridePatch(
        op="add", path=".".join((root, *parts[:index + 1])), value=missing,
    ))


def setting_schema_node(schema: dict, node: dict, value: JsonValue) -> dict:
    """The schema that governs ``value``: references followed, an optional's value member, a tagged union's chosen class."""
    while "$ref" in node:
        node = schema["$defs"][node["$ref"].rsplit("/", 1)[-1]] | {k: v for k, v in node.items() if k != "$ref"}
    if "anyOf" in node:
        members = [member for member in node["anyOf"] if member.get("type") != "null"]
        rest = {k: v for k, v in node.items() if k != "anyOf"}
        return setting_schema_node(schema, rest | members[0], value) if len(members) == 1 else rest
    if "discriminator" in node:
        tag = node["discriminator"]["propertyName"]
        chosen = node["discriminator"]["mapping"].get(value.get(tag)) if isinstance(value, dict) else None
        return setting_schema_node(schema, {"$ref": chosen}, value) if isinstance(chosen, str) else {}
    return node


def setting_field_title(schema: dict, path: tuple[str, ...], value: JsonValue) -> str | None:
    """The name Train authoring gives a field, including a wrapped numeric setting."""
    node = schema
    title = None
    owner_title = None
    for part in path:
        declared = node.get("properties", {}).get(part)
        if not isinstance(declared, dict):
            return None
        title = declared.get("title")
        node = setting_schema_node(schema, declared, value.get(part) if isinstance(value, dict) else None)
        value = value.get(part) if isinstance(value, dict) else None
        if part != "value":
            owner_title = title
    return owner_title if path and path[-1] == "value" and owner_title is not None else title
