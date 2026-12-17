"""Project the JSON Schema Pydantic gives Studio's contract models into TypeScript types and Zod validators."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, NamedTuple


from feedbax.contracts.studio_refinements import CROSS_FIELD_REFINEMENTS


class _Projection(NamedTuple):
    typescript: str
    zod: str


_ANNOTATIONS = {"title", "description", "default", "x-feedbax-choices", "writeOnly"}
_SCALARS = {
    "string": _Projection("string", "z.string()"),
    "number": _Projection("number", "z.number().finite()"),
    "integer": _Projection("number", "z.number().int().safe()"),
    "boolean": _Projection("boolean", "z.boolean()"),
    "null": _Projection("null", "z.null()"),
}
_JSON = _Projection("JsonValue", "jsonValueSchema")
_REF_PREFIX = "#/$defs/"


def _project(schema: dict[str, Any], path: str, filled: Mapping[str, Any] = MappingProxyType({})) -> _Projection:
    """``schema`` as a TypeScript type and a Zod validator; an object's member named in ``filled`` reads its value there
    when it is absent, and its type has it."""
    def check(*keywords: str) -> None:
        unknown = schema.keys() - _ANNOTATIONS - set(keywords)
        if unknown:
            raise ValueError(
                f"Unsupported Studio JSON Schema keywords at {path}: {sorted(unknown)}"
            )

    if not schema.keys() - _ANNOTATIONS:
        return _JSON

    if "$ref" in schema:
        check("$ref")
        ref = schema["$ref"]
        if not ref.startswith(_REF_PREFIX):
            raise ValueError(f"Unsupported Studio JSON Schema reference at {path}: {ref}")
        name = ref.removeprefix(_REF_PREFIX)
        return _JSON if name == "JsonValue" else _Projection(name, f"{name}Schema")

    if "const" in schema or "enum" in schema:
        check("const", "enum", "type")
        values = schema["enum"] if "enum" in schema else [schema["const"]]
        literals = [json.dumps(value, ensure_ascii=False) for value in values]
        return _union([_Projection(value, f"z.literal({value})") for value in literals])

    for key in ("anyOf", "oneOf"):
        if key in schema:
            check(key, "discriminator")
            if key == "oneOf" and "discriminator" not in schema:
                raise ValueError(f"Undiscriminated Studio JSON Schema oneOf at {path}")
            return _union(
                [
                    _project(option, f"{path}.{key}[{index}]")
                    for index, option in enumerate(schema[key])
                ]
            )

    kind = schema.get("type")
    if kind == "object":
        if "properties" in schema:
            check("type", "properties", "required", "additionalProperties")
            # A model that ignores unknown members (no `additionalProperties`) never writes one, so it is sealed too.
            extra = schema.get("additionalProperties", False)
            required = set(schema.get("required", []))
            members: list[str] = []
            validators: list[str] = []
            for name, definition in schema["properties"].items():
                item = _project(definition, f"{path}.{name}")
                key = json.dumps(name)
                if name in filled:
                    item = item._replace(zod=f"{item.zod}.default({json.dumps(filled[name], ensure_ascii=False)})")
                    required.add(name)
                optional = name not in required
                members.append(f"  {key}{'?' if optional else ''}: {item.typescript};")
                validators.append(f"  {key}: {item.zod}{'.optional()' if optional else ''},")
            if extra is False:
                sealing = ".strict()"
            else:
                # A model that keeps unknown members (`extra="allow"`) reads them as `additionalProperties` says.
                members.append("  [property: string]: unknown;")
                sealing = f".catchall({(_JSON if extra is True else _project(extra, f'{path}.*')).zod})"
            return _Projection(
                "{\n" + "\n".join(members) + "\n}",
                "z.object({\n" + "\n".join(validators) + "\n})" + sealing,
            )

        check("type", "patternProperties", "propertyNames", "additionalProperties", "minProperties", "maxProperties")
        names = schema.get("propertyNames", {"type": "string"})
        values = schema.get("additionalProperties", True)
        if "patternProperties" in schema:
            patterns = schema["patternProperties"]
            if len(patterns) != 1 or "propertyNames" in schema or "additionalProperties" in schema:
                raise ValueError(f"Ambiguous Studio record at {path}")
            pattern, values = next(iter(patterns.items()))
            names = {"type": "string", "pattern": pattern}
        key = _project(names, f"{path}.key")
        value = _JSON if values is True else _project(values, f"{path}.*")
        record = f"z.record({key.zod}, {value.zod})"
        if "minProperties" in schema:
            least = schema["minProperties"]
            record += f".refine((entries) => Object.keys(entries).length >= {least}, {{ message: 'expected at least {least} entries' }})"
        if "maxProperties" in schema:
            most = schema["maxProperties"]
            record += f".refine((entries) => Object.keys(entries).length <= {most}, {{ message: 'expected at most {most} entries' }})"
        return _Projection(f"Record<string, {value.typescript}>", record)

    if kind == "array":
        if "prefixItems" in schema:
            check("type", "prefixItems", "minItems", "maxItems")
            definitions = schema["prefixItems"]
            if schema.get("minItems") != len(definitions) or schema.get("maxItems") != len(definitions):
                raise ValueError(f"Unbounded Studio tuple at {path}")
            items = [_project(item, f"{path}[{index}]") for index, item in enumerate(definitions)]
            return _Projection(
                "[" + ", ".join(item.typescript for item in items) + "]",
                "z.tuple([" + ", ".join(item.zod for item in items) + "])",
            )
        check("type", "items", "minItems", "maxItems")
        item = _project(schema["items"], f"{path}[]")
        zod = _bounds(f"z.array({item.zod})", schema, {"minItems": "min", "maxItems": "max"})
        return _Projection(f"Array<{item.typescript}>", zod)

    if kind in _SCALARS:
        constraints = {
            "string": {"minLength": "min", "maxLength": "max"},
            "number": {
                "minimum": "min",
                "exclusiveMinimum": "gt",
                "maximum": "max",
                "exclusiveMaximum": "lt",
            },
            "integer": {
                "minimum": "min",
                "exclusiveMinimum": "gt",
                "maximum": "max",
                "exclusiveMaximum": "lt",
            },
        }.get(kind, {})
        check("type", *constraints, *(("pattern", "format") if kind == "string" else ()))
        typescript, zod = _SCALARS[kind]
        zod = _bounds(zod, schema, constraints)
        if "pattern" in schema:
            zod += f".regex(new RegExp({json.dumps(schema['pattern'])}))"
        if "format" in schema:
            formats = {"date-time": ".datetime({ offset: true })", "uuid": ".uuid()", "password": ""}
            if schema["format"] not in formats:
                raise ValueError(f"Unsupported Studio JSON Schema format at {path}: {schema['format']}")
            zod += formats[schema["format"]]
        return _Projection(typescript, zod)

    raise ValueError(f"Unsupported Studio JSON Schema at {path}: {schema!r}")


def _bounds(zod: str, schema: dict[str, Any], constraints: dict[str, str]) -> str:
    return zod + "".join(
        f".{method}({schema[key]})" for key, method in constraints.items() if key in schema
    )


def _union(items: list[_Projection]) -> _Projection:
    if len(items) == 1:
        return items[0]
    return _Projection(
        " | ".join(dict.fromkeys(item.typescript for item in items)),
        f"z.union([{', '.join(item.zod for item in items)}])",
    )


def emit_contracts(
    definitions: Mapping[str, Any], refined_defaults: Mapping[str, Mapping[str, Any]],
    filled_tags: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str]:
    """Emit a parsed type and a validator for each JSON Schema definition. A definition named in
    ``CROSS_FIELD_REFINEMENTS`` also checks its rules, which read an omitted member as its default in
    ``refined_defaults``, as Python fills it in before validation runs. A tag in ``filled_tags`` takes its one value
    when it is absent, so a parsed value always carries it."""
    types, validators = [], []
    for name, definition in definitions.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
            raise ValueError(f"Invalid Studio contract name: {name}")
        typescript, zod = _project(definition, name, filled_tags.get(name, {}))
        types.append(f"export type {name} = {typescript};")
        refinements = CROSS_FIELD_REFINEMENTS.get(name, ())
        if refinements:
            defaults = refined_defaults[name]
            read = f"const value = {{ ...{json.dumps(defaults, separators=(', ', ': '))}, ...input }}; " if defaults else ""
            checks = "".join(
                f"if ({refinement.typescript_invalid}) "
                f"ctx.addIssue({{ code: z.ZodIssueCode.custom, message: {json.dumps(refinement.message)} }}); "
                for refinement in refinements
            )
            zod += f".superRefine(({'input' if defaults else 'value'}, ctx) => {{ {read}{checks}}})"
        validators.append(
            f"export const {name}Schema: z.ZodType<{name}, z.ZodTypeDef, unknown> = z.lazy(() =>\n"
            f"  {zod.replace(chr(10), chr(10) + '  ')}\n"
            f");"
        )
    return "\n\n".join(types), "\n\n".join(validators)
