"""A job's inputs: every kind of job and every case of `Input` decodes from the fields and edges it encodes to, and
states the producers it reads, the results it names without asking the Host, and what it holds in the Store."""

from __future__ import annotations

from typing import get_args

import pytest

from feedbax.contracts.job_inputs import Input, JobKind, Pinned, Ranked, Selection, decode, encode
from tests.support.job_inputs_table import ROWS, Row, evaluate_request, payload_of


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_inputs_decode_from_what_they_encode_and_state_their_reads_origins_and_holds(row: Row) -> None:
    encoded = encode(row.kind, row.inputs)
    payload = evaluate_request(row, encoded.fields) if row.kind == "evaluate" else payload_of(row.kind, encoded.fields)
    decoded = decode(row.kind, payload, encoded.edges)
    assert decoded == row.inputs
    assert decoded.reads == row.reads
    assert decoded.origins == row.origins
    holds = decoded.holds
    assert frozenset(holds.receipts) == row.receipts
    assert frozenset(holds.publications) == row.publications


def _cases(alias) -> set[type]:
    return set(get_args(alias.__value__))


def test_the_table_has_every_kind_and_every_case() -> None:
    """A case of `Input` or of a pin's selection, or a kind of job, added on one side only is a missing row."""
    stated = [item for row in ROWS for item in (*row.inputs.all(), *([row.inputs.model] if row.inputs.model else []))]
    assert {type(item) for item in stated} >= _cases(Input) | {Ranked}
    assert {type(item.selection) for item in stated if isinstance(item, Pinned)} == _cases(Selection)
    assert {row.kind for row in ROWS} == {*get_args(JobKind.__value__), None}
