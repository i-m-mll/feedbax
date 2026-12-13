"""A job's inputs: every kind of job and every case of `Input` decodes from the fields and edges it encodes to, and
states the producers it reads, the results it names without asking the Host, and what it holds in the Store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import get_args

import pytest

from feedbax.contracts.artifact_custody import ContentBinding, ContentObjectRef, ContentTreeRef
from feedbax.contracts.effective_success import (
    BoundMember, CheckpointModelSourceEvidence, CheckpointPublicationSource, EvaluationClosure, ExcludedProduct,
    HeldTrainSubject, MetricExclusion, Product, RequestObject, TerminalTrainSubject,
)
from feedbax.contracts.job_inputs import (
    Content, Edge, Excluded, Held, Input, JobInputs, JobKind, Members, Pinned, Ranked, Selection, Start,
    StoreTrainStart, Synthesized, Terminal, Whole, decode, encode,
)
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.model_origin import ModelProductKey
from feedbax.contracts.request_refs import ContentRef


def _ref(n: int) -> ContentObjectRef:
    return ContentObjectRef((f"{n:064x}", n))


def _content(n: int) -> ContentRef:
    return ContentRef(sha256=f"{n:064x}", size=n)


def _request(kind: str, n: int) -> str:
    return f"{kind}:{n:064x}"


TRAIN, OTHER, SYNTH, OWN = _request("train", 1), _request("analyze", 2), _request("synthesize", 3), _request("evaluate", 4)
TRAIN2, ANALYZE2, RENDER = _request("train", 5), _request("analyze", 6), _request("render", 7)
PRODUCER = RequestObject(id=TRAIN, object=_ref(90), documents=())
POINTER = CheckpointLatestPointer(
    run_id="run", transaction_id="tx-" + "0" * 32, manifest_sha256=_ref(20).sha256, transaction_root_sha256=f"{2:064x}",
    completed_updates=5, final=True,
)
PUBLICATION = CheckpointPublicationSource(pointer=POINTER, transaction=_ref(20), train_binding=_ref(21))
CLOSURE = EvaluationClosure(kind="completion", checkpoint=PUBLICATION, receipt=_ref(22))
TERMINAL = TerminalTrainSubject(receipt=_ref(10), model=Product(name="model", content=_content(11)))
HELD = HeldTrainSubject(producer=PRODUCER, checkpoints=(PUBLICATION,), closure=CLOSURE)
MEMBER = BoundMember(
    key="m", content=_content(23), checkpoint_model=CheckpointModelSourceEvidence(producer=PRODUCER, publication=PUBLICATION),
)
START = StoreTrainStart(
    receipt=_ref(30), pointer=POINTER,
    content=ContentBinding(binding_name="model", root_kind="checkpoint", tree=ContentTreeRef(descriptor=_ref(31))),
)
KEY = ModelProductKey(variant="v", step="s", row="r")
EXCLUDED = ExcludedProduct(request=RequestObject(id=OTHER, object=_ref(91), documents=()), cause=MetricExclusion(train=_ref(40)))
BOUND = {"terminal": TERMINAL.model_dump(mode="json")}


@dataclass(frozen=True)
class Row:
    """One kind of job reading one case of `Input`, and what the inputs state."""

    name: str
    kind: JobKind | None
    inputs: JobInputs
    reads: frozenset[str]
    origins: dict = field(default_factory=dict)
    receipts: frozenset[str] = frozenset()
    publications: frozenset[str] = frozenset()


def _held(n: int) -> frozenset[str]:
    return frozenset({_ref(n).sha256})


ROWS = (
    Row("train edge start", "train", JobInputs("train", Edge(TRAIN, "j1", True)), frozenset({TRAIN})),
    Row(
        "train bound edge start", "train", JobInputs("train", Edge(TRAIN, "j1", True, BOUND)), frozenset({TRAIN}),
        receipts=_held(10),
    ),
    Row("train pinned start", "train", JobInputs("train", Pinned(TRAIN, Start(START))), frozenset({TRAIN}), receipts=_held(30)),
    Row(
        "train synthesized start", "train", JobInputs("train", Pinned(SYNTH, Synthesized(_ref(32)))), frozenset({SYNTH}),
        receipts=_held(32),
    ),
    Row("train edge to a synthesize", "train", JobInputs("train", Edge(SYNTH, "j2")), frozenset({SYNTH})),
    Row("train loaded model", "train", JobInputs("train", Content(_content(33))), frozenset()),
    Row(
        "train datasets", "train", JobInputs("train", None, {OTHER: Pinned(OTHER, Whole(_ref(34))), ANALYZE2: Edge(ANALYZE2, "j2")}),
        frozenset({OTHER, ANALYZE2}), origins={OTHER: _ref(34)}, receipts=_held(34),
    ),
    Row("evaluate initial", "evaluate", JobInputs("evaluate", Content(_content(35))), frozenset()),
    Row(
        "evaluate synthesized pin", "evaluate", JobInputs("evaluate", Pinned(SYNTH, Synthesized(_ref(36), KEY))),
        frozenset({SYNTH}), receipts=_held(36),
    ),
    Row("evaluate synthesized edge", "evaluate", JobInputs("evaluate", Edge(SYNTH, "j2")), frozenset({SYNTH})),
    Row(
        "evaluate terminal", "evaluate", JobInputs("evaluate", Pinned(TRAIN, Terminal(TERMINAL))), frozenset({TRAIN}),
        receipts=_held(10),
    ),
    Row(
        "evaluate held", "evaluate", JobInputs("evaluate", Pinned(TRAIN, Held(HELD))), frozenset({TRAIN}),
        receipts=_held(22), publications=_held(20),
    ),
    Row("evaluate edge", "evaluate", JobInputs("evaluate", Edge(TRAIN, "j1", True)), frozenset({TRAIN})),
    Row(
        "evaluate bound edge", "evaluate", JobInputs("evaluate", Edge(TRAIN, "j1", True, BOUND)), frozenset({TRAIN}),
        receipts=_held(10),
    ),
    Row(
        "evaluate best", "evaluate",
        JobInputs("evaluate", Ranked((Edge(TRAIN, "j1", True, BOUND), Edge(TRAIN2, "j3", True)))),
        frozenset({TRAIN, TRAIN2}), receipts=_held(10),
    ),
    Row(
        "evaluate best, none running", "evaluate", JobInputs("evaluate", Ranked((Edge(OWN, "j0", True, BOUND),))),
        frozenset({OWN}), receipts=_held(10),
    ),
    Row(
        "light pinned checkpoints", "light", JobInputs("light", Pinned(TRAIN, Members((MEMBER,), CLOSURE))),
        frozenset({TRAIN}), receipts=_held(22), publications=_held(20),
    ),
    Row("light checkpoint edge", "light", JobInputs("light", Edge(TRAIN, "j1", True)), frozenset({TRAIN})),
    Row(
        "light bound checkpoint edge", "light", JobInputs("light", Edge(TRAIN, "j1", True, BOUND)), frozenset({TRAIN}),
        receipts=_held(10),
    ),
    Row(
        "light inputs", "light",
        JobInputs("light", None, {
            SYNTH: Pinned(SYNTH, Whole(_ref(37))), OTHER: Excluded(OTHER, EXCLUDED), RENDER: Edge(RENDER, "j4"),
        }),
        frozenset({SYNTH, RENDER}), origins={SYNTH: _ref(37), OTHER: EXCLUDED}, receipts=_held(37) | _held(40),
    ),
    Row("unmanaged edges", None, JobInputs(None, None, {TRAIN: Edge(TRAIN, "j1", True, BOUND)}), frozenset({TRAIN}), receipts=_held(10)),
)

def _payload(kind: JobKind | None, fields: dict) -> dict:
    """A Train's request names the Train it may start from and the Synthesize it may start from."""
    if kind == "train":
        return {"canonical_request": {"model": {"request_id": SYNTH}, "checkpoint": {"request_id": TRAIN}} | fields}
    return fields


def _evaluate_request(row: Row, fields: dict) -> dict:
    """An Evaluate's request names one subject: the Synthesize's Model, a loaded Model, or a Train's checkpoints."""
    request: dict = {}
    match row.inputs.model:
        case Pinned(_, Synthesized()) | Edge(_, _, False):
            request["model"] = {"request_id": SYNTH}
        case Content():
            pass
        case Ranked():
            request["checkpoint"] = {"kind": "best_rank"}
        case _:
            request["checkpoint"] = {"request_id": TRAIN}
    return {"request_id": OWN, "canonical_request": request | fields}


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_inputs_decode_from_what_they_encode_and_state_their_reads_origins_and_holds(row: Row) -> None:
    encoded = encode(row.kind, row.inputs)
    payload = _evaluate_request(row, encoded.fields) if row.kind == "evaluate" else _payload(row.kind, encoded.fields)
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
