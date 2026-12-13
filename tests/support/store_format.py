"""Rewriting a Store as an earlier format wrote it."""

import json

from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults, run_ref_name
from feedbax.persistence.store_format import INDEX_REF, STORE_FORMAT
from feedbax.persistence.train_job import _origins, attempt_publications, named_publication
from feedbax.persistence.train_metrics import read_metric_prefix


def store_document(store: ImmutableArtifactBlobProvider, document: dict) -> None:
    (store.root / "store.json").write_bytes(artifact_custody._encode_store_document(document))


def format_three(store: ImmutableArtifactBlobProvider) -> None:
    """Rewrite ``store``, one format below the code's, as format 3 wrote it: each Train attempt's custody one entry that
    lists every checkpoint of the attempt, and a ref that names the entry and every root it holds."""
    assert STORE_FORMAT == 4, "format_three writes the Store one format below the code's"
    _whole_entries(store)
    store_document(store, {"format": 3, "id": store.read_stored_id()})


def _whole_entries(store: ImmutableArtifactBlobProvider) -> None:
    """Replace each Train ref's newest publication by the whole entry formats 1 to 3 wrote."""
    for kind in ("jobs", "held"):
        directory = store.root / "refs" / kind
        for path in sorted(directory.iterdir()) if directory.is_dir() else ():
            name = f"{kind}/{path.name}"
            value = store.read_ref(name)
            assert store.compare_and_swap_ref(name, expected=value, replacement=_entry_closure(store, value))


def _entry_closure(store: ImmutableArtifactBlobProvider, value: dict) -> dict:
    """The ref value format 3 wrote for the attempt whose newest publication ``value`` names."""
    jobs = list(attempt_publications(store, named_publication(value)))
    header, checkpoints = jobs[0].header, [job.recovery for job in reversed(jobs)]
    entry = header.model_dump(mode="json", exclude={"resumed"}) | {
        "checkpoints": [checkpoint.model_dump(mode="json") for checkpoint in checkpoints],
    }
    ref = store.store_object(canonical_json_v2_bytes(entry))
    last = checkpoints[-1]
    history = read_metric_prefix(store, last.metrics_prefix, completed=last.pointer.completed_updates)
    return StoreClosureRef(
        roots=(
            ref, header.request.object, *header.request.documents, header.binding,
            *(ReceiptRoot(receipt=origin) for origin in _origins(header)),
            *(checkpoint.content.tree for checkpoint in checkpoints),
            *(checkpoint.validity for checkpoint in checkpoints if checkpoint.validity is not None),
            *history.references,
        ),
        include_ancestry=True,
    ).model_dump(mode="json")


def format_one(store: ImmutableArtifactBlobProvider) -> None:
    """Rewrite ``store`` as format 1 wrote it: the success index in place of the attempt refs, and run refs with no
    import mark."""
    results = CommittedResults(store)
    attempts = results.attempt_refs()
    _whole_entries(store)
    runs = {path.name: json.loads(path.read_bytes()) for path in (store.root / "refs" / "runs").rglob("*") if path.is_file()}
    index = {
        "schema_version": "feedbax.effective_successes.v1",
        "attempts": {attempt: ref.model_dump(mode="json") for attempt, ref in attempts.items()},
        "authored": {request: value["roots"][0]["receipt"] for request, value in runs.items() if not value.get("imported")},
        "supersession_times": {
            ref.sha256: results.attempt(attempt).accepted.isoformat() for attempt, ref in attempts.items()
        },
    }
    for request, value in runs.items():
        if value.pop("imported", False):
            path = store._ref_path(run_ref_name(request))
            path.write_bytes(artifact_custody._encode_store_document(value))
    for path in (store.root / "refs" / "attempts").iterdir():
        path.unlink()
    (store.root / "refs" / "attempts").rmdir()
    (store.root / "refs" / "proof").mkdir()
    store._ref_path(INDEX_REF).write_bytes(artifact_custody._encode_store_document(index))
    store_document(store, {"id": store.read_stored_id()})
