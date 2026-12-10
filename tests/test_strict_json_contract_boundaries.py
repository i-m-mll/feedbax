"""The strict JSON parser refuses everything the permissive parser refuses."""

from __future__ import annotations

import json

import pytest

from feedbax.contracts.strict_json import strict_json_loads

pytestmark = [pytest.mark.feedbax_contract]


PERMISSIVE_INPUTS_ALREADY_REFUSED: tuple[str, ...] = (
    '{"a": 1} trailing',
    "{'a': 1}",
    '{"a": 1,}',
    "",
)


@pytest.mark.parametrize("document", PERMISSIVE_INPUTS_ALREADY_REFUSED)
def test_documents_the_permissive_parser_already_refuses_are_unchanged(document: str) -> None:
    with pytest.raises(json.JSONDecodeError):
        json.loads(document)
    with pytest.raises(json.JSONDecodeError):
        strict_json_loads(document)
