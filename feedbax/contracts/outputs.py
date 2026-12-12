"""What a run of each step kind makes: its outputs, declared once per kind.

An output is addressed as (``role``, item name). A kind's table row states each output's media type and how its items
are named. An Analyze's output and a Synthesize's datasets are the datasets their operation declares, and a Render's or
Report's output is the one its document declares, so their rows state only that.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.method_checkpoint import TRAIN_METRIC_HISTORY_MEDIA_TYPE
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.request_refs import RequestId, RequestKind

SUMMARY = "summary"
"""The item of a ``by_field`` output that every reader reads: an Evaluate run's totals, index coordinates and
attributes."""

type ItemNaming = Literal["one", "by_update", "by_field"]
"""``one``: a single item. ``by_update``: one item per saved update; a receipt lists the last. ``by_field``: one
dataset per recorded field, named by its key, and ``summary``; a reader reads ``summary`` and the items of the fields it
names, joined."""

@dataclass(frozen=True)
class Output:
    role: str
    media_type: str | None
    """None where the run's document decides it."""
    items: ItemNaming = "one"
    item: str | None = None
    """The name a receipt gives the output's item, where the kind fixes it."""
    always_kept: frozenset[str] = frozenset()
    """The items the Store keeps whatever a step marks."""
    not_kept_by_default: tuple[str, ...] = ()
    """The name prefixes of the items a step that marks nothing does not keep."""

    def kept(self, item: str, keep: bool | None, marked: Mapping[str, bool]) -> bool:
        """Whether the Store keeps ``item``: always, else as the longest entry of ``marked`` that is ``item`` or a
        prefix of it ending in ``/``, else as ``keep``, else as the kind's default."""
        if item in self.always_kept:
            return True
        if (entry := marked_entry(item, marked)) is not None:
            return marked[entry]
        if keep is not None:
            return keep
        return not item.startswith(self.not_kept_by_default)


def marked_entry(item: str, marked: Mapping[str, bool]) -> str | None:
    """The longest key of ``marked`` that is ``item`` or a prefix of it ending in ``/``."""
    return max(
        (key for key in marked if key == item or (key.endswith("/") and item.startswith(key))), key=len, default=None,
    )


type Produces = Mapping[str, bool | None]
"""What a run makes, as its launch names it: each output by name, or by a name prefix ending in ``/``, mapped to
whether the Store keeps it (true), or the Host holds it (false). None, only below a prefix, is an output not made."""


def custody(produces: Produces, name: str) -> bool | None:
    """Whether a run's output ``name`` is kept (true) or held (false), as the longest entry of ``produces`` that is
    the name or a prefix of it ending in ``/``; None when the run does not make it."""
    return None if (entry := marked_entry(name, produces)) is None else produces[entry]


def produced(produces: Produces, name: str) -> bool:
    """Whether a run makes output ``name``."""
    return custody(produces, name) is not None


@dataclass(frozen=True)
class KindOutputs:
    outputs: tuple[Output, ...]
    declared_by: Literal["kind", "operation", "document"] = "kind"
    """Who declares outputs beyond ``outputs``: nobody, the run's operation (each a dataset), or its document."""
    reads_not_kept: bool = False
    """Whether the kind's worker can read an output the Store does not keep (from Host scratch)."""

    def output(self, role: str) -> Output | None:
        return next((output for output in self.outputs if output.role == role), None)


OUTPUTS: Mapping[RequestKind, KindOutputs] = {
    "train": KindOutputs((
        Output("checkpoint", MODEL_TREE_MEDIA_TYPE, items="by_update", item="model"),
        Output("metrics", TRAIN_METRIC_HISTORY_MEDIA_TYPE),
    )),
    "evaluate": KindOutputs((Output(
        "states", DATASET_MEDIA_TYPE, items="by_field", always_kept=frozenset({"summary"}),
        not_kept_by_default=("/v1/model/output/",),
    ),)),
    "synthesize": KindOutputs((Output("model", MODEL_TREE_MEDIA_TYPE, item="model"),), "operation", True),
    "analyze": KindOutputs((), "operation", True),
    "render": KindOutputs((), "document", True),
    "report": KindOutputs((), "document", True),
}


EVALUATE_STATES = OUTPUTS["evaluate"].outputs[0]
"""An Evaluate's one output: a dataset per recorded field, and ``summary``."""


def kind_of(request: RequestId) -> RequestKind:
    kind = request.partition(":")[0]
    assert kind in OUTPUTS, kind
    return kind  # type: ignore[return-value]


def declared_output(request: RequestId, role: str) -> Output | None:
    """The output ``role`` of ``request``'s kind: its declaration, a dataset where the operation declares it, one of
    no stated media type where the document declares it, or None when the kind makes no such output."""
    kind = OUTPUTS[kind_of(request)]
    if (output := kind.output(role)) is not None:
        return output
    match kind.declared_by:
        case "operation":
            return Output(role, DATASET_MEDIA_TYPE)
        case "document":
            return Output(role, None)
    return None


def reads_as_dataset(request: RequestId, role: str) -> bool:
    """Whether output ``role`` of ``request`` is read as a dataset: an operation's output, an Evaluate's states or a
    Train's metrics."""
    output = declared_output(request, role)
    return output is not None and output.media_type in (DATASET_MEDIA_TYPE, TRAIN_METRIC_HISTORY_MEDIA_TYPE)


def joins_items(request: RequestId, role: str) -> bool:
    """Whether a reader of output ``role`` of ``request`` reads the items it names, joined."""
    output = declared_output(request, role)
    return output is not None and output.items == "by_field"


def produces_model(kind: RequestKind) -> bool:
    """Whether a run of ``kind`` makes a Model."""
    return any(output.media_type == MODEL_TREE_MEDIA_TYPE for output in OUTPUTS[kind].outputs)


def saves_updates(kind: RequestKind) -> bool:
    """Whether a run of ``kind`` saves checkpoints by update."""
    return any(output.items == "by_update" for output in OUTPUTS[kind].outputs)


def light_kinds() -> frozenset[RequestKind]:
    """The kinds whose workers can read an output the Store does not keep: those that run in the Host's light worker."""
    return frozenset(kind for kind, outputs in OUTPUTS.items() if outputs.reads_not_kept)


def store_only_readers() -> frozenset[RequestKind]:
    """The kinds whose workers read their inputs from the Store only, so never an output the Store does not keep."""
    return frozenset(OUTPUTS) - light_kinds()
