"""Rewriting a Store as an earlier format wrote it."""

import json

from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults, run_ref_name
from feedbax.persistence.effective_success import SuccessView
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.persistence.request_restatement import RECORD_REF, Conversion, Restated, restate_objects, restate_requests
from feedbax.persistence.store_format import INDEX_REF, STORE_FORMAT
from feedbax.persistence.train_job import _origins, attempt_publications, named_publication
from feedbax.persistence.train_metrics import read_metric_prefix


def store_document(store: ImmutableArtifactBlobProvider, document: dict) -> None:
    (store.root / "store.json").write_bytes(artifact_custody._encode_store_document(document))


def format_four(store: ImmutableArtifactBlobProvider) -> Conversion:
    """Rewrite ``store``, one format below the code's, as format 4 wrote it: every result under the request id of the
    rule before format 5 (`_OldRule`). Returns each current id and digest with the one format 4 states."""
    assert STORE_FORMAT == 5, "format_four writes the Store one format below the code's"
    with store._exclusive_lock():
        done = restate_requests(store, _OldRule())
        assert store.compare_and_swap_ref(RECORD_REF, expected=store.read_ref(RECORD_REF), replacement=None)
    store_document(store, {"format": 4, "id": store.read_stored_id()})
    return done


def release_product(store: ImmutableArtifactBlobProvider, product: str) -> None:
    """Release, in ``store`` as format 4 wrote it, the dataset ``product`` of each Analyze result that made it, as a
    release before format 5 could while a Train read it: the result records it not kept, naming its descriptor
    object, and the Store holds no bytes of it. Each record that names a result is restated to name the rewrite."""
    from feedbax.contracts.effective_success import Product
    from feedbax.persistence.artifact_custody import content_object_relative_path
    from feedbax.persistence.dataset import dataset_member, encode_dataset, open_stored_dataset

    def released(item: dict) -> dict:
        if item["name"] != product:
            return item
        content = ContentObjectRef((item["content"]["sha256"], item["content"]["size"]))
        descriptor = descriptors.get(content.sha256)
        if descriptor is None:
            with open_stored_dataset(store, dataset_member(Product.model_validate(item))) as dataset:
                descriptor = descriptors[content.sha256] = store.store_object(encode_dataset(dataset).descriptor)
            assert descriptor.sha256 == item["descriptor"]["descriptor_sha256"], item
        return item | {"descriptor_object": [descriptor.sha256, descriptor.size_bytes], "kept": False}

    descriptors: dict[str, ContentObjectRef] = {}
    receipts: dict[str, ContentObjectRef] = {}
    with store._exclusive_lock():
        for ref in SuccessView(store).attempt_refs().values():
            receipt = json.loads(store.get_object(ref))
            if not receipt["request"]["id"].startswith("analyze:"):
                continue
            products = {role: [released(item) for item in items] for role, items in receipt["products"].items()}
            if products != receipt["products"]:
                receipts[ref.sha256] = store.store_object(canonical_json_v2_bytes(receipt | {"products": products}))
        assert receipts, f"no Analyze result makes {product}"
        for digest in descriptors:
            (store.root / content_object_relative_path(digest)).unlink()
        restate_objects(store, _Unchanged(), receipts, {})


class _Unchanged:
    """The rule of a Store whose requests a rewrite of its records leaves as they are."""

    def restate(self, request: str, stored: bytes, payload: dict, read_document) -> Restated:
        return Restated(stored, request, {})

    def effective(self, receipt: dict, request: Restated) -> str:
        return receipt["effective"]


def format_three(store: ImmutableArtifactBlobProvider) -> None:
    """Rewrite ``store``, two formats below the code's, as format 3 wrote it: format 4's requests, and each Train
    attempt's custody one entry that lists every checkpoint of the attempt, and a ref that names the entry and every
    root it holds."""
    format_four(store)
    _whole_entries(store)
    store_document(store, {"format": 3, "id": store.read_stored_id()})


def old_summaries(store: ImmutableArtifactBlobProvider) -> None:
    """Rewrite each Evaluate result of ``store`` whose kept ``summary`` holds the trial clock as a release before the
    clock moved into ``summary`` wrote it: ``summary`` without the epoch boundaries, and each boundary a kept output of
    its own, which `clock_fields` then names. Each record that names the result is restated to name the rewrite."""
    from feedbax.contracts.outputs import SUMMARY
    from feedbax.contracts.rollout_dataset import EPOCH_FIELDS
    from feedbax.persistence.dataset import dataset_member, open_stored_dataset, publish_dataset
    from feedbax.contracts.effective_success import Success
    from feedbax.persistence.effective_success import SuccessView

    view = SuccessView(store)
    summaries: dict[str, ContentObjectRef] = {}
    descriptors: dict[str, str] = {}
    clocks: dict[str, list[dict]] = {}
    with store._exclusive_lock():
        for ref in view.attempt_refs().values():
            receipt = view.read_receipt(ref)
            for item in receipt.products.get("states", ()):
                if item.name != SUMMARY or not receipt.request.id.startswith("evaluate:"):
                    continue
                if item.recorded.sha256 in summaries:
                    continue
                with open_stored_dataset(store, dataset_member(item)) as summary:
                    if not set(EPOCH_FIELDS) <= summary.descriptor.variables.keys():
                        continue
                    rest = [name for name in summary.descriptor.variables if name not in EPOCH_FIELDS]
                    clockless = publish_dataset(store, summary.part(rest, coords=list(summary.descriptor.coords), attrs=True))
                    clocks[item.recorded.sha256] = [
                        _product(name, publish_dataset(store, summary.part([name]))) for name in EPOCH_FIELDS
                    ]
                summaries[item.recorded.sha256] = clockless.object_ref
                descriptors[item.descriptor["descriptor_sha256"]] = clockless.descriptor_sha256
        assert summaries, "no Evaluate summary holds the trial clock"
        _restate_objects(store, summaries, descriptors)
        receipts: dict[str, ContentObjectRef] = {}
        for ref in SuccessView(store).attempt_refs().values():
            data = store.get_object(ref)
            value = json.loads(data)
            states = value["products"].get("states", ())
            new = {item["content"]["sha256"] for item in states if item["name"] == SUMMARY} & {
                ref.sha256 for ref in summaries.values()
            }
            if not new or any(item["name"] in EPOCH_FIELDS for item in states):
                continue
            (clockless,) = new
            old = next(old for old, ref in summaries.items() if ref.sha256 == clockless)
            value["products"]["states"] = sorted([*states, *clocks[old]], key=lambda item: item["name"])
            receipt = Success.model_validate(value).model_dump(mode="json")
            receipts[ref.sha256] = store.store_object(canonical_json_v2_bytes(receipt))
        assert receipts, "no receipt names a rewritten summary"
        _restate_objects(store, receipts, {})


def _product(name: str, dataset) -> dict:
    from feedbax.contracts.dataset import DATASET_MEDIA_TYPE

    return {
        "name": name,
        "content": {"media_type": DATASET_MEDIA_TYPE, "sha256": dataset.content.sha256, "size": dataset.content.size},
        "descriptor": {"descriptor_sha256": dataset.descriptor_sha256},
    }


def _restate_objects(
    store: ImmutableArtifactBlobProvider, objects: dict[str, ContentObjectRef], strings: dict[str, str],
) -> None:
    """Restate every record that names an object in ``objects`` or a string in ``strings`` to name its replacement,
    and move the refs and attempt files that name them, as the conversion of request ids does for its records."""
    from feedbax.persistence.store_format import _request_id_rule

    done = restate_objects(store, _request_id_rule(), objects, strings)
    assert not done.left and all(old == new for old, new in done.ids.items()), done


_STEP_LABELS = ("source", "model", "element")


def _old_value(value_id: str) -> str:
    """A step label's value as the old rule digested it, over every member of its role: one other than the new."""
    return "members-" + sha256_bytes(f"format 4 {value_id}".encode())


class _OldRule:
    """The request as the rule before format 5 stated it: every member with its producer row's key (`default` for a
    producer of one row that a light step reads), a member a Train or an Evaluate reads with the label of the Model it
    came from, each step label's value digested over the role, and each Best candidate with its key, variant and row.
    Its id stands for the old rule's, which no reader recomputes, and is the new one when the request is stated alike.
    Each dataset its run made states the old values of its step labels."""

    def restate(self, request: str, stored: bytes, payload: dict, read_document) -> Restated:
        kind, inputs, keys, ranked, values = payload["kind"], {}, {}, {}, []
        for role, members in payload["inputs"].items():
            inputs[role], keys[role] = [], {}
            for member in members:
                reference = member["reference"]
                if reference.get("$family") == "best_rank":
                    candidates = [
                        {"key": f"candidate-{index}", "variant": "default", "row": f"row-{index}", "reference": item}
                        for index, item in enumerate(reference["candidates"])
                    ]
                    for item in candidates:
                        ranked.setdefault(item["reference"]["request_id"], []).append(item["key"])
                    reference = reference | {"candidates": candidates}
                key = member.get("key") or (
                    "row-" + sha256_bytes(canonical_json_v2_bytes(reference))[:12] if kind in ("train", "evaluate")
                    else "default"
                )
                labels = {
                    name: label | {"value_id": _old_value(label["value_id"])} if name in _STEP_LABELS else label
                    for name, label in member.get("labels", {}).items()
                }
                values += [
                    (label["value_id"], _old_value(label["value_id"]))
                    for name, label in member.get("labels", {}).items() if name in _STEP_LABELS
                ]
                if kind in ("train", "evaluate"):
                    labels = {"model": {"value_id": _old_value(canonical_json_v2_bytes(reference).decode())}}
                inputs[role].append({"key": key, "reference": reference} | ({"labels": labels} if labels else {}))
                keys[role][member.get("key", "default")] = key
        spec = payload["spec"]
        if (tasks := spec.get("params", {}).get("best_variant_tasks")) is not None:
            spec = spec | {"params": spec["params"] | {"best_variant_tasks": {
                key: task for producer, task in tasks.items() for key in ranked[producer]
            }}}
        data = canonical_json_v2_bytes({"schema": payload["schema"], "kind": kind, "inputs": inputs, "spec": spec})
        return Restated(data, request if data == stored else f"{kind}:{sha256_bytes(data)}", keys, tuple(values))

    def effective(self, receipt: dict, request: Restated) -> str:
        return "effective:" + sha256_bytes(canonical_json_v2_bytes({**receipt, "effective": None}) + request.data)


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
