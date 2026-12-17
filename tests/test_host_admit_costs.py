"""What the Host's admit costs for results the backend found current, counted while three sizes vary separately.

The sizes are the results selected, the rest of the project (the Store's other results and the Host's other jobs),
and history (earlier attempts of the selected requests and earlier submissions of the selection). The admit's work
may grow with the first only.

The backend checks every reused result against the Store and the Host's snapshot just before it admits. The Host
checks each one again against one read of the Store's success index, and reads a result's receipt only when an
event after the snapshot can have changed its Host state.
"""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
import sys

import pytest

from feedbax.contracts.refusal import Refused
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import Product
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.request_specs import AnalysisRequestSpec
from feedbax.host.protocol import HostCursor, Job, Launch
from feedbax.host.records import AdmissionItem, TerminalReuse
from feedbax.host.store import Store
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence.effective_success import PublicationConflict, SuccessView, run_ref_name, store_request
from feedbax.persistence.store_sync import import_packet, sync_store

pytestmark = pytest.mark.count

SMALL = 4
LARGE = 2 * SMALL
PROJECT = "project"


def _publish(blobs: ImmutableArtifactBlobProvider, index: int, attempt: str) -> tuple[str, ContentObjectRef]:
    """Publish a result of the `index`th request as `attempt`, and return the request and its receipt."""
    request = store_request(blobs, encode_request(
        AnalysisRequestSpec(analysis_type="fixture.count", params={"index": index}), {},
    ))
    stored = blobs.store_object(b'{"index": %d}' % index)
    product = Product(
        name="figure", content=ContentRef(sha256=stored.sha256, size=stored.size_bytes, media_type="application/json"),
    )
    return request.id, SuccessView(blobs).publish(request, attempt=attempt, products={"figure": (product,)}).ref


class _Saved:
    """A Host and a Store holding `size` current Analyze results, each run by an attempt of its own, and `others`
    results and Host jobs of other requests. The selection was admitted once, so that the Host holds the current request
    of each of its addresses, and `history` times more; each selected request has `history` earlier attempts on the
    Host."""

    def __init__(self, root, size: int, *, others: int = 0, history: int = 0) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.host = Store(root / "host.sqlite3")
        self.blobs = ImmutableArtifactBlobProvider(root / "results")
        self.runs: dict[str, dict] = {}
        self.admissions = 0
        for index in range(size + others):
            attempt = f"attempt-{index}"
            request, ref = _publish(self.blobs, index, attempt)
            if index >= size:
                self.queue(f"other-{index}", request)
                continue
            self.runs[f"run-{index}"] = {
                "request_id": request, "reused_job_id": attempt, "reused_receipt": ref.model_dump(mode="json"),
            }
            for earlier in range(history):
                self.queue(f"earlier-{index}-{earlier}", request)
                with self.host.db:
                    self.host.finished(self.host.get(f"earlier-{index}-{earlier}"), {"outcome": "failed"})
        for _ in range(1 + history):
            self.admit(self.cursor())

    def queue(self, job_id: str, request: str) -> None:
        """Queue a job of `request` in this project, which appends an event naming it."""
        job = Job(job_id, PROJECT, {request: "kept"}, Launch((sys.executable, "-c", "")))
        self.host.admit(f"queue-{job_id}", [AdmissionItem(job_id, job).to_payload()], {})

    def admit(self, cursor: HostCursor, runs: dict[str, dict] | None = None, **terminal) -> dict:
        runs = self.runs if runs is None else runs
        items = [
            AdmissionItem(
                key, disposition="reused", reason="current", checked_through=cursor,
                terminal_reuse=terminal.get(key),
            ).to_payload()
            for key in runs
        ]
        record = {"project": PROJECT, "command": {"store": str(self.blobs.root)}, "runs": runs}
        self.admissions += 1
        return self.host.admit(f"reuse-{self.admissions}", items, record)

    def cursor(self) -> HostCursor:
        return {"instance": self.host.instance, "position": self.host.head()}

    def receipt(self, key: str) -> str:
        return ContentObjectRef.model_validate(self.runs[key]["reused_receipt"]).sha256


@contextmanager
def _reads(blobs: ImmutableArtifactBlobProvider, monkeypatch, host: Store | None = None) -> Iterator[Counter[str]]:
    """Count the reads of result refs, each object opened by its digest, and the Host's SQL statements while the block
    runs."""
    reads: Counter[str] = Counter()
    if host is not None:
        host.db.set_trace_callback(lambda _: reads.update(("statements",)))
    read_ref, get_object = ImmutableArtifactBlobProvider.read_ref, ImmutableArtifactBlobProvider.get_object

    def counted_ref(self, name, *args, **kwargs):
        if name.startswith(("runs/", "attempts/")):
            reads["refs"] += 1
        return read_ref(self, name, *args, **kwargs)

    def counted_object(self, ref, *args, **kwargs):
        reads[ContentObjectRef.model_validate(ref).sha256] += 1
        return get_object(self, ref, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ImmutableArtifactBlobProvider, "read_ref", counted_ref)
        patch.setattr(ImmutableArtifactBlobProvider, "get_object", counted_object)
        try:
            yield reads
        finally:
            if host is not None:
                host.db.set_trace_callback(None)


_SIZES = {
    "base": {"size": SMALL},
    "selected": {"size": LARGE},
    "project": {"size": SMALL, "others": 2 * LARGE},
    "history": {"size": SMALL, "history": 3},
}


def test_admitting_unchanged_reused_results_reads_their_refs_and_no_receipt(tmp_path, monkeypatch):
    """Caught: the Host's admit of 303 reused results taking 60 s, reading the Store's index and every receipt and
    its objects again for each result the backend had just checked. Each reused result's run ref and attempt ref are
    read once."""
    counts = {}
    for name, sizes in _SIZES.items():
        saved = _Saved(tmp_path / name, **sizes)
        cursor = saved.cursor()
        with _reads(saved.blobs, monkeypatch, saved.host) as reads:
            admitted = saved.admit(cursor)
        assert [item["disposition"] for item in admitted["items"]] == ["reused"] * sizes["size"]
        assert reads.keys() == {"refs", "statements"} and reads["refs"] == 2 * sizes["size"], (name, reads)
        counts[name] = reads
    assert counts["project"] == counts["history"] == counts["base"]


@pytest.mark.parametrize("touched", ["request", "producer"])
def test_an_event_on_one_results_request_or_producer_rechecks_that_result_alone(touched, tmp_path, monkeypatch):
    saved = _Saved(tmp_path, SMALL)
    cursor = saved.cursor()
    terminal = {}
    if touched == "request":
        saved.queue("again", saved.runs["run-1"]["request_id"])
    else:
        saved.queue("producer", "train:lineage")
        # A Store receipt that is not an Evaluate's binds no terminal Train, so its recheck refuses it.
        terminal["run-1"] = TerminalReuse(
            ContentObjectRef.model_validate(saved.runs["run-1"]["reused_receipt"]), "train:lineage",
        )
    with _reads(saved.blobs, monkeypatch) as reads:
        if touched == "request":
            admitted = saved.admit(cursor)
            assert {item["disposition"] for item in admitted["items"]} == {"reused"}
        else:
            with pytest.raises(Refused) as refused:
                saved.admit(cursor, **terminal)
            assert refused.value.refusals[0].code == "admission_changed"
    assert reads.keys() - {"refs"} == {saved.receipt("run-1")}
    with _reads(saved.blobs, monkeypatch) as reads:
        saved.admit(saved.cursor(), **terminal)
    assert reads.keys() == {"refs"}


def test_a_reused_result_whose_receipt_was_replaced_is_refused(tmp_path):
    saved = _Saved(tmp_path, SMALL)
    cursor = saved.cursor()
    replaced = {key: dict(run) for key, run in saved.runs.items()}
    replaced["run-2"]["reused_receipt"] = saved.runs["run-3"]["reused_receipt"]
    with pytest.raises(Refused) as refused:
        saved.admit(cursor, replaced)
    assert refused.value.refusals[0].code == "admission_changed"
    succeeded = saved.runs["run-1"]
    saved.queue("other", "analyze:other")
    with saved.host.db:
        saved.host.finished(saved.host.get("other"), {"outcome": "succeeded"})
    assert [item["disposition"] for item in saved.admit(cursor)["items"]] == ["reused"] * SMALL
    saved.queue("same", succeeded["request_id"])
    with saved.host.db:
        saved.host.finished(saved.host.get("same"), {"outcome": "succeeded"})
    with pytest.raises(Refused) as refused:
        saved.admit(cursor)
    assert refused.value.refusals[0].code == "admission_changed"


def test_an_imported_packet_changes_no_result_that_a_reuse_could_have_read(tmp_path):
    """A packet import appends no Host event, so the admit's recheck relies on it changing no existing attempt ref or
    run ref: it only gives a request with no result a run ref, and names the attempts it carries."""
    source, packet = (ImmutableArtifactBlobProvider(tmp_path / name) for name in ("source", "packet"))
    request, theirs = _publish(source, 0, "theirs")
    sync_store(source, packet, StoreClosureRef(roots=(ReceiptRoot(receipt=theirs),)), destination_ref="packets/export")

    holding = ImmutableArtifactBlobProvider(tmp_path / "holding")
    _publish(holding, 0, "ours")
    attempts, run = SuccessView(holding).attempt_refs(), holding.read_ref(run_ref_name(request))
    with pytest.raises(PublicationConflict):
        import_packet(packet, holding, packet_ref="packets/export", name="theirs")
    assert (SuccessView(holding).attempt_refs(), holding.read_ref(run_ref_name(request))) == (attempts, run)

    lacking = ImmutableArtifactBlobProvider(tmp_path / "lacking")
    _publish(lacking, 1, "ours")
    attempts = SuccessView(lacking).attempt_refs()
    import_packet(packet, lacking, packet_ref="packets/export", name="theirs")
    assert SuccessView(lacking).attempt_refs() == attempts | {"theirs": theirs}
    assert lacking.read_ref(run_ref_name(request)) is not None


def test_other_projects_events_after_the_snapshot_cost_a_reuse_nothing(tmp_path):
    """Caught: the recheck of a reused result reading every project's events since the backend's snapshot, so that an
    admission after a busy stretch elsewhere costs that stretch."""
    from tests.support.host import vm_steps

    steps = []
    for name, elsewhere in (("few", 2), ("many", 300)):
        saved = _Saved(tmp_path / name, SMALL)
        cursor = saved.cursor()
        for n in range(elsewhere):
            job = Job(f"elsewhere-{n}", "elsewhere", {f"analyze:elsewhere-{n}": "kept"}, Launch((sys.executable, "-c", "")))
            saved.host.admit(f"elsewhere-{n}", [AdmissionItem(job.id, job).to_payload()], {})
        admitted = vm_steps(saved.host.db, lambda saved=saved, cursor=cursor: saved.admit(cursor))
        assert [item["disposition"] for item in admitted[1]["items"]] == ["reused"] * SMALL
        steps.append(admitted[0])
    assert steps[1] <= 1.2 * steps[0], steps


def _pinning(items: int, trains: int):
    """The inputs of `items` jobs, each pinning one of `trains` Trains' terminal Models and the same checkpoints, start,
    exclusion and receipt."""
    from feedbax.contracts.effective_success import Product, TerminalTrainSubject
    from feedbax.contracts.job_inputs import Excluded, Held, JobInputs, Members, Pinned, Start, Terminal, Whole
    from feedbax.contracts.request_refs import ContentRef
    from tests.support import job_inputs_table as table

    for item in range(items):
        pin = TerminalTrainSubject(
            receipt=table._ref(100 + item % trains), model=Product(name="model", content=ContentRef(sha256=f"{item % trains:064x}", size=1)),
        )
        yield JobInputs(None, Pinned(table.TRAIN, Terminal(pin)), {
            table.OTHER: Excluded(table.OTHER, table.EXCLUDED),
            table.TRAIN2: Pinned(table.TRAIN2, Held(table.HELD)),
            table.SYNTH: Pinned(table.TRAIN, Members((table.MEMBER,))),
            table.OWN: Pinned(table.TRAIN, Start(table.START)),
            table.RENDER: Pinned(table.TRAIN, Whole(table.TERMINAL.receipt)),
        })


def test_an_admission_reads_each_pin_once_however_many_items_state_it(tmp_path, monkeypatch):
    """Caught: an admission of 520,131 items, each pinning a trained Model, holding the Host's writer 32.6 s because
    every item read its Train's terminal receipt and request again. Reads grow with the distinct pins, not the items."""
    from types import SimpleNamespace

    from feedbax.host.store import Store, _PinReads
    from feedbax.persistence import checkpoint_publication, evaluation_subject, metric_exclusion, train_start
    from feedbax.persistence.effective_success import SuccessView

    calls: Counter[str] = Counter()

    def counting(name, result=None):
        def read(*args):
            calls[name] += 1
            return result

        return read

    monkeypatch.setattr(evaluation_subject, "read_terminal_train_subject", counting("terminal"))
    monkeypatch.setattr(checkpoint_publication, "read_retained_checkpoint", counting("checkpoint"))
    monkeypatch.setattr(metric_exclusion, "exclusion_objects", counting("excluded"))
    monkeypatch.setattr(train_start, "verify_train_start", counting("start", (None, None)))
    monkeypatch.setattr(
        SuccessView, "read_receipt", lambda self, receipt: calls.update(("receipt",)) or SimpleNamespace(request=SimpleNamespace(id="train:" + "0" * 63 + "1")),
    )
    host = Store(tmp_path / "host.sqlite3")
    payload = {"manifest_root": str(tmp_path / "results")}

    def authenticate(items: int, trains: int) -> Counter[str]:
        calls.clear()
        reads = _PinReads()
        for inputs in _pinning(items, trains):
            host._authenticate_pins(inputs, payload, reads)
        return Counter(calls)

    few, many = authenticate(4, 2), authenticate(40, 2)
    assert few == many == Counter(terminal=2, checkpoint=1, excluded=1, start=1, receipt=1), (few, many)
    assert authenticate(40, 5)["terminal"] == 5
