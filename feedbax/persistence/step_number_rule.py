"""How format 6 restates a stored request of format 5: step labels as numbers local to the request.

A request of format 5 states each step label as a digest of its producers' requests, and so do the headers of the
datasets its run made. The numbers are those Plan gives the same request (`step_numbers.request_numbers`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import cache, partial
import re
from typing import Any

from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import Success
from feedbax.contracts.request_identity import decode_request, effective_binding_id
from feedbax.contracts.step_numbers import STEP_LABELS, StepIdentity, StepNumbers, member_numbers, request_numbers
from feedbax.persistence.request_restatement import Restated, strings

STEP_IDENTITY = re.compile(r"members-[0-9a-f]{64}")
"""What a step label's value holds in format 5, with ``-<n>`` after it for some."""

type Json = Any


class StepNumberRule:
    def restate(
        self, request: str, stored: bytes, payload: dict, made: Callable[[str], Restated],
        read_document: Callable[[str], bytes],
    ) -> Restated | str:
        kind = payload["kind"]
        roles = sorted(payload["inputs"].items())
        held = {role: [_held(member["reference"], made) for member in members] for role, members in roles}
        if any(table is None for tables in held.values() for table in tables) or any(
            "numbers" in member or any(isinstance(value, int) for value in _steps(member).values())
            for _, members in roles for member in members
        ):
            # A conversion stopped part way restated it.
            return Restated(stored, request, None, cache(partial(decode_request, stored, read_document)))
        numbers = request_numbers(
            (_steps(member), table or {})
            for role, members in roles for member, table in zip(members, held[role], strict=True)
        )
        if numbers and _names_step_label(payload["spec"].get("params")):
            return "its settings name a step label"
        inputs = {
            role: [_numbered(member, table or {}, numbers) for member, table in zip(members, held[role], strict=True)]
            for role, members in roles
        }
        data = canonical_json_v2_bytes(payload | {"inputs": inputs})
        if STEP_IDENTITY.search(data.decode()):
            return "it states a step label's old value where the conversion replaces none"
        decoded = cache(partial(decode_request, data, read_document))
        # Equal bytes give an equal preimage under both rules, so a request the rule leaves as it is keeps its id.
        new = request if data == stored else decoded().id
        if kind in ("render", "report") and new != request:
            return "its output is drawn, and states what it read under the ids before the conversion"
        return Restated(data, new, numbers, decoded)

    def header(self, metadata: dict, numbers: StepNumbers) -> dict | str:
        coords = metadata.get("coords", {})
        changed = {}
        for name in sorted(STEP_LABELS & coords.keys()):
            values = coords[name].get("inline_values")
            if values is None or any(value is not None and value not in numbers for value in values):
                return "holds a step label's value that its request does not number"
            changed[name] = coords[name] | {
                "dtype": "int", "inline_values": [None if value is None else numbers[value] for value in values],
            }
        metadata = metadata | {"coords": coords | changed} if changed else metadata
        if any(map(STEP_IDENTITY.search, strings(metadata))):
            return "states a step label's old value where the conversion replaces none"
        return metadata

    def effective(self, receipt: dict, request: Restated) -> str:
        success = Success.model_validate(receipt)
        return effective_binding_id(request.decoded(), success.inputs, excluded=success.excluded)


def _steps(member: dict) -> dict[str, StepIdentity]:
    return {name: label["value_id"] for name, label in member.get("labels", {}).items() if name in STEP_LABELS}


def _held(reference: dict, made: Callable[[str], Restated]) -> StepNumbers | None:
    """The numbers the dataset ``reference`` names can hold: those of the Analyze or Synthesize that made it, and none
    for a Model, a Train or an Evaluate; nothing for a producer that already states numbers."""
    request = reference.get("request_id", "")
    if request.startswith("analyze:") or (request.startswith("synthesize:") and reference["role"] != "model"):
        return made(request).values
    return {}


def _numbered(member: dict, held: StepNumbers, numbers: StepNumbers) -> dict:
    """``member`` as its request states it with ``numbers``, where ``held`` are its producer's."""
    steps = _steps(member)
    if steps:
        member = member | {"labels": {
            name: label | {"value_id": numbers[steps[name]]} if name in steps else label
            for name, label in member["labels"].items()
        }}
    return member | {"numbers": list(stated)} if (stated := member_numbers(held, numbers)) else member


def _names_step_label(settings: Json) -> bool:
    """Whether ``settings`` hold the name of a step label as a value, at any depth."""
    return any(value in STEP_LABELS for value in _values(settings))


def _values(value: Json) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list | dict):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _values(item)
