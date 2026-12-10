"""Edits of a Set's entries, their variables and their family indices, as changes of the Set's composed content."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.expression_check import infer_constant_type
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.expression_storage import EXPRESSION_MEMBER_RESERVED_KEYS, rename_expression_references
from feedbax.contracts.expression_text import ParsedField, parse_stored_expression
from feedbax.contracts.expression_values import ValueBase, ValueType
from feedbax.contracts.project import Project, member_name
from feedbax.contracts.set_document import SetEntry
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.studio_sets import (
    AddIndexValue, AddSetEntry, DuplicateSetEntry, MoveSetEntry, RemoveIndexValue, RemoveSetEntry,
    RemoveSetEntryIndex, RemoveSetEntryVariable, RenameIndexValue, RenameSetEntry, RenameSetEntryIndex,
    RenameSetVariable, SetEntryCombination, SetEntryIndex, SetEntryMemberNames, SetEntryVariable, SetIndexValue,
)
from feedbax.project_members import allocate_member_name
from feedbax.studio.selection import StoredEdit
from feedbax.web.services.project_folder import ProjectFolderInvalid
from feedbax.web.services.trial_scope import _composed, content_edits, set_document_write, set_readers

type EntryCommand = (
    RenameSetEntry | DuplicateSetEntry | MoveSetEntry | RemoveSetEntry | SetEntryVariable | RemoveSetEntryVariable
    | SetEntryIndex | RenameSetEntryIndex | RemoveSetEntryIndex | AddIndexValue | RenameIndexValue | SetIndexValue
    | RemoveIndexValue | SetEntryCombination | SetEntryMemberNames
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _key(label: str, taken: Callable[[str], bool], fallback: str, *, identifier: bool = False) -> str:
    """A key made from ``label``, free in ``taken``: a Studio key, or a name expressions can read."""
    key = allocate_member_name(label, set(), lambda name: False, fallback).id
    if identifier:
        key = key.replace("-", "_")
    if not _IDENTIFIER.match(key):
        key = f"{fallback}_{key}" if identifier else f"{fallback}-{key}"
    name, number = key, 2
    while taken(name) or name in EXPRESSION_MEMBER_RESERVED_KEYS:
        name, number = f"{key}{'_' if identifier else '-'}{number}", number + 1
    return name


def _stored(entry: dict[str, Any], label: str) -> dict[str, Any]:
    """The entry in its stored form, or a refusal naming what does not fit."""
    try:
        return SetEntry.model_validate(entry).model_dump(mode="json", exclude_unset=True)
    except ValidationError as error:
        raise ProjectFolderInvalid(f"{label} cannot hold this change: {diagnostic_detail(error)}") from error


def _write(
    project: Project, name: str, content: dict[str, Any], entries: dict[str, Any], regions: StoredRegionResolver,
) -> StoredEdit:
    return set_document_write(
        project, name, content_edits(content, content | {"entries": entries}), set_readers(project, name),
        regions=regions,
    )


def add_named_entry(
    project: Project, command: AddSetEntry, *, regions: StoredRegionResolver,
) -> tuple[StoredEdit, str]:
    assert command.set is not None
    content = _composed(project, command.set, regions=regions)
    entries = content.get("entries", {})
    labels = {entry["label"] for entry in entries.values()}
    named = allocate_member_name(command.label or "Entry", labels, entries.__contains__, "entry")
    key = named.id if _IDENTIFIER.match(named.id) else _key(named.label, entries.__contains__, "entry")
    return _write(project, command.set, content, entries | {key: {"label": named.label}}, regions), key


def entry_edit(
    project: Project, command: EntryCommand, functions: FunctionRegistry, *, regions: StoredRegionResolver,
) -> tuple[StoredEdit, str | None]:
    """Store ``command`` on the Set; the second value is the entry it added."""
    content = _composed(project, command.set, regions=regions)
    entries: dict[str, Any] = dict(content.get("entries", {}))
    if command.entry not in entries:
        raise ProjectFolderInvalid(f"{member_name(project.documents, command.set)} no longer has this entry.")
    entry = dict(entries[command.entry])
    label = entry["label"]
    added = None
    match command:
        case RenameSetEntry():
            entries[command.entry] = entry | {"label": command.label}
        case DuplicateSetEntry():
            labels = {item["label"] for item in entries.values()}
            named = allocate_member_name(label, labels, entries.__contains__, "entry", copy=True)
            added = named.id if _IDENTIFIER.match(named.id) else _key(named.label, entries.__contains__, "entry")
            items = list(entries.items())
            at = [key for key, _ in items].index(command.entry) + 1
            entries = dict([*items[:at], (added, entry | {"label": named.label}), *items[at:]])
        case MoveSetEntry():
            items = [(key, value) for key, value in entries.items() if key != command.entry]
            items.insert(min(command.index, len(items)), (command.entry, entry))
            entries = dict(items)
        case RemoveSetEntry():
            del entries[command.entry]
        case SetEntryVariable():
            entries[command.entry] = _stored(_with_variable(entry, command, functions), label)
        case RemoveSetEntryVariable():
            entries[command.entry] = _stored(_without_variable(entry, command.label), label)
        case _:
            entries[command.entry] = _stored(_family_edit(entry, command), label)
    return _write(project, command.set, content, entries, regions), added


def rename_variable(project: Project, command: RenameSetVariable, *, regions: StoredRegionResolver) -> StoredEdit:
    content = _composed(project, command.set, regions=regions)
    entries = dict(content.get("entries", {}))
    renamed = False
    for key, entry in entries.items():
        variables = entry.get("task_variables", {})
        labels = [variable["label"] for variable in variables.values()]
        if command.label not in labels:
            continue
        if command.name in labels:
            raise ProjectFolderInvalid(f"{entry['label']} already has a variable named {command.name}.")
        renamed = True
        entries[key] = entry | {"task_variables": {
            name: variable | {"label": command.name} if variable["label"] == command.label else variable
            for name, variable in variables.items()
        }}
    if not renamed:
        raise ProjectFolderInvalid(f"No entry has a variable named {command.label}.")
    return _write(project, command.set, content, entries, regions)


def _with_variable(entry: dict[str, Any], command: SetEntryVariable, functions: FunctionRegistry) -> dict[str, Any]:
    variables = dict(entry.get("task_variables", {}))
    key = next((name for name, variable in variables.items() if variable["label"] == command.label), None)
    if key is not None:
        variables[key] = variables[key] | {"value": command.value} | (
            {"type": command.type.model_dump(mode="json")} if command.type is not None else {}
        )
    else:
        kind = command.type
        if kind is None:
            parsed = parse_stored_expression(command.value)
            inferred = infer_constant_type(parsed.value, functions) if isinstance(parsed, ParsedField) else None
            kind = inferred if isinstance(inferred, ValueType) else ValueType(base=ValueBase.REAL)
        key = _key(command.label, variables.__contains__, "variable", identifier=True)
        variables[key] = {"label": command.label, "type": kind.model_dump(mode="json"), "value": command.value}
    return entry | {"task_variables": variables}


def _reads(value: Any, key: str, path: tuple[str, ...] = ()) -> bool:
    """Whether a Model value an entry writes reads the variable ``key``: an operand fed by it, or a window by name."""
    if isinstance(value, dict):
        if value.get("kind") == "task" and value.get("variable") == key:
            return True
        return any(_reads(item, key, (*path, name)) for name, item in value.items())
    if isinstance(value, list):
        return any(_reads(item, key, path) for item in value)
    return isinstance(value, str) and "window" in path and re.search(rf"(?<![\w.]){re.escape(key)}(?![\w])", value) is not None


def _without_variable(entry: dict[str, Any], label: str) -> dict[str, Any]:
    variables = dict(entry.get("task_variables", {}))
    key = next((name for name, variable in variables.items() if variable["label"] == label), None)
    if key is None:
        raise ProjectFolderInvalid(f"{entry['label']} has no variable named {label}.")
    differences = entry.get("differences", {})
    if any(_reads(difference.get("value"), key) for difference in differences.values()) or key in entry.get(
        "task_links", {},
    ).values():
        raise ProjectFolderInvalid(f"A change of {entry['label']} reads {label}. Change it to read something else first.")
    del variables[key]
    return {name: value for name, value in entry.items() if name != "task_variables"} | (
        {"task_variables": variables} if variables else {}
    )


def _family_edit(entry: dict[str, Any], command) -> dict[str, Any]:
    over: dict[str, Any] = dict(entry.get("over") or {})
    entry = dict(entry)
    match command:
        case SetEntryIndex():
            over[command.index] = command.rule
        case RenameSetEntryIndex():
            if command.index not in over:
                raise ProjectFolderInvalid(f"{entry['label']} has no index {command.index}.")
            if command.name in over:
                raise ProjectFolderInvalid(f"{entry['label']} already has an index {command.name}.")
            over = {command.name if name == command.index else name: rule for name, rule in over.items()}
            entry = _index_renamed(entry, command.index, command.name)
        case RemoveSetEntryIndex():
            over.pop(command.index, None)
        case AddIndexValue():
            values = over.get(command.index)
            values = dict(values) if isinstance(values, dict) else {}
            key = _key(command.label, values.__contains__, "value", identifier=True)
            values[key] = command.value if key == command.label else {"value": command.value, "label": command.label}
            over[command.index] = values
        case RenameIndexValue() | SetIndexValue() | RemoveIndexValue():
            values = over.get(command.index)
            if not isinstance(values, dict) or command.value_key not in values:
                raise ProjectFolderInvalid(f"{entry['label']} has no such value of {command.index}.")
            values = dict(values)
            held = values[command.value_key]
            value, label = (held["value"], held.get("label")) if isinstance(held, dict) else (held, None)
            if isinstance(command, RemoveIndexValue):
                del values[command.value_key]
            else:
                if isinstance(command, RenameIndexValue):
                    label = command.label
                else:
                    value = command.value
                values[command.value_key] = (
                    value if label in (None, command.value_key) else {"value": value, "label": label}
                )
            if values:
                over[command.index] = values
            else:
                del over[command.index]
        case SetEntryCombination():
            entry["combination"] = command.combination
        case SetEntryMemberNames():
            entry["member_label"] = command.template
    if entry.get("combination") == "cross":
        del entry["combination"]
    if entry.get("member_label") is None:
        entry.pop("member_label", None)
    entry.pop("over", None)
    if over:
        entry["over"] = over
    else:
        entry.pop("combination", None)
        entry.pop("member_label", None)
    return entry


def _index_renamed(entry: dict[str, Any], old: str, new: str) -> dict[str, Any]:
    """The entry with its variables' and its member names' reads of index ``old`` reading ``new``."""
    parsed = SetEntry.model_validate(entry)
    variables = {
        key: variable.model_copy(update={"value": rename_expression_references(variable.value, {old: new})})
        for key, variable in parsed.task_variables.items()
    }
    renamed = parsed.model_copy(update={"task_variables": variables}).model_dump(mode="json", exclude_unset=True)
    if variables:
        entry = entry | {"task_variables": renamed["task_variables"]}
    if entry.get("member_label"):
        entry = entry | {"member_label": entry["member_label"].replace(f"{{{old}}}", f"{{{new}}}")}
    return entry
