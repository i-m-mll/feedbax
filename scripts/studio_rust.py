"""Project the JSON Schema Pydantic gives the records the desktop shell reads and sends into serde types.

The shell's records are flat: objects, string enums, scalars, options, lists and named aliases. Anything else raises,
so that a record the shell cannot read as declared is found when generating, not when the shell runs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

_ANNOTATIONS = {"title", "description", "default"}
_REF_PREFIX = "#/$defs/"
_KEYWORDS = frozenset({"type", "ref", "move", "match", "loop", "self", "struct", "enum", "mod", "use", "fn", "impl"})


def _pascal(value: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[^0-9A-Za-z]+", value) if part)


def _field(name: str) -> str:
    return f"r#{name}" if name in _KEYWORDS else name


def _doc(schema: Mapping[str, Any], indent: str) -> str:
    text = schema.get("description")
    if not text:
        return ""
    return "".join(f"{indent}///{' ' if line else ''}{line}\n" for line in text.strip().splitlines())


class _Emitter:
    def __init__(self, definitions: Mapping[str, Any], templates: Mapping[str, str]) -> None:
        self.definitions = definitions
        self.templates = templates
        self.inline: dict[str, str] = {}

    def check(self, schema: Mapping[str, Any], path: str, *keywords: str) -> None:
        unknown = schema.keys() - _ANNOTATIONS - set(keywords)
        if unknown:
            raise ValueError(f"Unsupported shell JSON Schema keywords at {path}: {sorted(unknown)}")

    def type(self, schema: Mapping[str, Any], path: str, name: str) -> str:
        """The Rust type of ``schema``; an enum written in place is declared as ``name``."""
        if not schema.keys() - _ANNOTATIONS:
            return "serde_json::Value"
        if "$ref" in schema:
            self.check(schema, path, "$ref")
            target = schema["$ref"].removeprefix(_REF_PREFIX)
            return "serde_json::Value" if target == "JsonValue" else target
        if "anyOf" in schema:
            self.check(schema, path, "anyOf")
            options = [option for option in schema["anyOf"] if option != {"type": "null"}]
            if len(options) != 1 or len(options) == len(schema["anyOf"]):
                raise ValueError(f"Only an option of one type reaches the shell, at {path}")
            return f"Option<{self.type(options[0], path, name)}>"
        if "enum" in schema:
            self.check(schema, path, "enum", "type")
            self.inline.setdefault(name, self.enum(name, schema["enum"], schema))
            return name
        kind = schema.get("type")
        if kind == "string":
            # The writer checks a string's pattern and length; the shell reads what it is sent.
            self.check(schema, path, "type", "format", "pattern", "minLength", "maxLength")
            return {"path": "std::path::PathBuf", None: "String"}[schema.get("format")]
        if kind == "integer":
            self.check(schema, path, "type", "minimum", "maximum", "exclusiveMinimum")
            unsigned = schema.get("minimum", -1) >= 0 or schema.get("exclusiveMinimum", -1) >= 0
            return "u8" if unsigned and schema.get("maximum") == 255 else "u64" if unsigned else "i64"
        if kind == "number":
            self.check(schema, path, "type")
            return "f64"
        if kind == "boolean":
            self.check(schema, path, "type")
            return "bool"
        if kind == "array":
            self.check(schema, path, "type", "items", "minItems", "maxItems")
            item = self.type(schema["items"], f"{path}[]", name)
            length = schema.get("minItems")
            if length is not None and length == schema.get("maxItems"):
                return f"[{item}; {length}]"
            return f"Vec<{item}>"
        raise ValueError(f"Unsupported shell JSON Schema at {path}: {dict(schema)}")

    def enum(self, name: str, values: list[Any], schema: Mapping[str, Any]) -> str:
        if not all(isinstance(value, str) for value in values):
            raise ValueError(f"Only string enums reach the shell: {name}")
        variants = "".join(f'    #[serde(rename = "{value}")]\n    {_pascal(value)},\n' for value in values)
        text = (
            f"{_doc(schema, '')}#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]\n"
            f"pub enum {name} {{\n{variants}}}\n"
        )
        if set(values) <= self.templates.keys():
            arms = "".join(_arm(_pascal(value), _string(self.templates[value])) for value in values)
            text += (
                f"\nimpl {name} {{\n"
                "    /// The text of the refusal this code states, with its members in braces.\n"
                "    pub fn template(&self) -> &'static str {\n"
                f"        match self {{\n{arms}        }}\n    }}\n}}\n"
            )
        return text

    def struct(self, name: str, schema: Mapping[str, Any]) -> str:
        self.check(schema, name, "type", "properties", "required", "additionalProperties")
        required = set(schema.get("required", ()))
        fields = []
        for member, member_schema in schema.get("properties", {}).items():
            if "const" in member_schema:
                continue
            rust = self.type(member_schema, f"{name}.{member}", f"{name}{_pascal(member)}")
            attributes = []
            if member not in required:
                if not rust.startswith("Option<"):
                    rust = f"Option<{rust}>"
                attributes.append('#[serde(default, skip_serializing_if = "Option::is_none")]')
            fields.append(
                _doc(member_schema, "    ") + "".join(f"    {attribute}\n" for attribute in attributes)
                + f"    pub {_field(member)}: {rust},\n"
            )
        if schema.get("additionalProperties", False) is not False:
            fields.append("    #[serde(flatten)]\n    pub members: serde_json::Map<String, serde_json::Value>,\n")
        body = f" {{\n{''.join(fields)}}}" if fields else " {}"
        return f"{_doc(schema, '')}#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]\npub struct {name}{body}\n"

    def definition(self, name: str, schema: Mapping[str, Any]) -> str:
        if schema.get("type") == "object":
            return self.struct(name, schema)
        if "enum" in schema:
            self.check(schema, name, "enum", "type")
            return self.enum(name, schema["enum"], schema)
        return f"{_doc(schema, '')}pub type {name} = {self.type(schema, name, name)};\n"


def _arm(variant: str, text: str) -> str:
    """A match arm as rustfmt writes it: in a block when it would pass rustfmt's width of 100."""
    line = f"            Self::{variant} => {text},"
    return f"{line}\n" if len(line) <= 100 else f"            Self::{variant} => {{\n                {text}\n            }}\n"


def _string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _constant(id: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", id).upper()


def emit_rust(
    definitions: Mapping[str, Any], paths: Mapping[str, str], commands: Mapping[str, str],
    templates: Mapping[str, str], skipped: Callable[[str], bool], constants: Mapping[str, tuple[int, str]],
) -> str:
    """One Rust module: a serde type for each definition that ``skipped`` keeps, the path of each operation of the
    Service in ``paths`` and the command of each operation of the shell in ``commands`` by id, each of ``constants``
    with its value and doc, and for an enum of refusal codes the text of each from ``templates``."""
    emitter = _Emitter(definitions, templates)
    items = [emitter.definition(name, schema) for name, schema in definitions.items() if not skipped(name)]
    items.extend(emitter.inline.values())
    operations = "".join(f'    pub const {_constant(id)}: &str = "{path}";\n' for id, path in paths.items())
    shell = "".join(f'    pub const {_constant(id)}: &str = "{command}";\n' for id, command in commands.items())
    values = "".join(f"/// {doc}\npub const {name}: u64 = {value};\n\n" for name, (value, doc) in constants.items())
    return (
        "// Generated by scripts/generate_studio_contracts.py. Do not edit by hand.\n\n"
        "use serde::{Deserialize, Serialize};\n\n"
        "/// The path of each operation of the Service, on its control socket.\n"
        f"pub mod operation {{\n{operations}}}\n\n"
        "/// The command of each operation of the desktop shell, as a window's page invokes it.\n"
        f"pub mod shell_operation {{\n{shell}}}\n\n"
        f"{values}"
        + "\n".join(items)
    )
