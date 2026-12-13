"""Rewriting a Store as an earlier format wrote it."""

import json

from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults, run_ref_name
from feedbax.persistence.request_restatement import RECORD_REF, Restated, restate_requests
from feedbax.persistence.store_format import INDEX_REF, STORE_FORMAT
from feedbax.persistence.train_job import _origins, attempt_publications, named_publication
from feedbax.persistence.train_metrics import read_metric_prefix


def store_document(store: ImmutableArtifactBlobProvider, document: dict) -> None:
    (store.root / "store.json").write_bytes(artifact_custody._encode_store_document(document))


def format_four(store: ImmutableArtifactBlobProvider) -> None:
    """Rewrite ``store``, one format below the code's, as format 4 wrote it: every result under the request id of the
    rule before format 5 (`_OldRule`)."""
    assert STORE_FORMAT == 5, "format_four writes the Store one format below the code's"
    with store._exclusive_lock():
        restate_requests(store, _OldRule())
        assert store.compare_and_swap_ref(RECORD_REF, expected=store.read_ref(RECORD_REF), replacement=None)
    store_document(store, {"format": 4, "id": store.read_stored_id()})


def format_three(store: ImmutableArtifactBlobProvider) -> None:
    """Rewrite ``store``, two formats below the code's, as format 3 wrote it: format 4's requests, and each Train
    attempt's custody one entry that lists every checkpoint of the attempt, and a ref that names the entry and every
    root it holds."""
    format_four(store)
    _whole_entries(store)
    store_document(store, {"format": 3, "id": store.read_stored_id()})


_STEP_LABELS = ("source", "model", "element")


def _old_value(value_id: str) -> str:
    """A step label's value as the old rule digested it, over every member of its role: one other than the new."""
    return "members-" + sha256_bytes(f"format 4 {value_id}".encode())


class _OldRule:
    """The request as the rule before format 5 stated it: every member with its producer row's key, a member a Train or
    an Evaluate reads with the label of the Model it came from, each step label's value digested over the role, and
    each Best candidate with its key, variant and row. Its id stands for the old rule's: no reader recomputes one."""

    def restate(self, payload: dict, ids, read_document) -> Restated:
        kind, inputs, keys, ranked = payload["kind"], {}, {}, {}
        for role, members in payload["inputs"].items():
            inputs[role], keys[role] = [], {}
            for member in members:
                reference = _replaced(member["reference"], ids)
                if reference.get("$family") == "best_rank":
                    candidates = [
                        {"key": f"candidate-{index}", "variant": "default", "row": f"row-{index}", "reference": item}
                        for index, item in enumerate(reference["candidates"])
                    ]
                    for item in candidates:
                        ranked.setdefault(item["reference"]["request_id"], []).append(item["key"])
                    reference = reference | {"candidates": candidates}
                key = member.get("key") or "row-" + sha256_bytes(canonical_json_v2_bytes(reference))[:12]
                labels = {
                    name: label | {"value_id": _old_value(label["value_id"])} if name in _STEP_LABELS else label
                    for name, label in member.get("labels", {}).items()
                }
                if kind in ("train", "evaluate"):
                    labels = {"model": {"value_id": _old_value(canonical_json_v2_bytes(reference).decode())}}
                inputs[role].append({"key": key, "reference": reference} | ({"labels": labels} if labels else {}))
                keys[role][member.get("key", "default")] = key
        spec = payload["spec"]
        if (tasks := spec.get("params", {}).get("best_variant_tasks")) is not None:
            spec = spec | {"params": spec["params"] | {"best_variant_tasks": {
                key: task for request, task in tasks.items() for key in ranked[ids.get(request, request)]
            }}}
        data = canonical_json_v2_bytes({"schema": payload["schema"], "kind": kind, "inputs": inputs, "spec": spec})
        return Restated(data, f"{kind}:{sha256_bytes(data)}", keys)

    def effective(self, receipt: dict, request: bytes, read_document) -> str:
        return "effective:" + sha256_bytes(canonical_json_v2_bytes({**receipt, "effective": None}) + request)


def _replaced(value, ids):
    if isinstance(value, str):
        return ids.get(value, value)
    if isinstance(value, list):
        return [_replaced(item, ids) for item in value]
    if isinstance(value, dict):
        return {key: _replaced(item, ids) for key, item in value.items()}
    return value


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
