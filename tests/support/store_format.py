"""Rewriting a Store as the format before the code's wrote it."""

from collections import Counter
import json

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.request_restatement import RECORD_REF, Conversion, Restated, restate_objects, restate_requests
from feedbax.persistence.store_format import STORE_FORMAT


def store_document(store: ImmutableArtifactBlobProvider, document: dict) -> None:
    (store.root / "store.json").write_bytes(artifact_custody._encode_store_document(document))


def format_five(store: ImmutableArtifactBlobProvider) -> Conversion:
    """Rewrite ``store``, one format below the code's, as format 5 wrote it: every step label as a digest of its
    producers' requests (`_OldRule`). Returns each current id and digest with the one format 5 states."""
    assert STORE_FORMAT == 6, "format_five writes the Store one format below the code's"
    with store._exclusive_lock():
        done = restate_requests(store, _OldRule())
        assert store.compare_and_swap_ref(RECORD_REF, expected=store.read_ref(RECORD_REF), replacement=None)
    store_document(store, {"format": 5, "id": store.read_stored_id()})
    return done


def release_product(store: ImmutableArtifactBlobProvider, operation: str, product: str) -> None:
    """Release, in ``store`` as format 5 wrote it, the dataset ``product`` of each result of ``operation``, as a
    release before format 6 could while a Train read it: the result records it not kept, naming its descriptor
    object, and the Store holds its bytes only if another result keeps them. Each record that names a result is restated to name the rewrite."""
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
    kept: set[str] = set()
    with store._exclusive_lock():
        for ref in SuccessView(store).attempt_refs().values():
            receipt = json.loads(store.get_object(ref))
            request = json.loads(store.get_object(ContentObjectRef(tuple(receipt["request"]["object"]))))
            if request["kind"] != "analyze" or request["spec"]["analysis_type"] != operation:
                kept |= {item["content"]["sha256"] for items in receipt["products"].values() for item in items}
                continue
            products = {role: [released(item) for item in items] for role, items in receipt["products"].items()}
            if products != receipt["products"]:
                receipts[ref.sha256] = store.store_object(canonical_json_v2_bytes(receipt | {"products": products}))
        assert receipts, f"no result of {operation} makes {product}"
        for digest in descriptors.keys() - kept:
            (store.root / content_object_relative_path(digest)).unlink()
        restate_objects(store, _Unchanged(), receipts, {})


class _Unchanged:
    """The rule of a Store whose requests a rewrite of its records leaves as they are."""

    def restate(self, request: str, stored: bytes, payload: dict, made, read_document) -> Restated:
        return Restated(stored, request)

    def header(self, metadata: dict, values) -> dict:
        return metadata

    def effective(self, receipt: dict, request: Restated) -> str:
        return receipt["effective"]


_STEP_LABELS = ("source", "model", "element")


class _OldRule:
    """The request as format 5 stated it: each step label's value is the digest of the references of the members it
    names, with their number after it when another value names the same ones, and no member states a map. Each dataset
    its run made states the same values as text, with no type. A changed request's id stands for the old rule's, which
    no reader recomputes."""

    def restate(self, request: str, stored: bytes, payload: dict, made, read_document) -> Restated:
        kind, inputs, names = payload["kind"], {}, {}
        for role, members in sorted(payload["inputs"].items()):
            for member in members:
                reference = member["reference"]
                producer = reference.get("request_id", "")
                if producer.startswith("analyze:") or producer.startswith("synthesize:") and reference["role"] != "model":
                    held = made(producer).values
                    numbers = member.get("numbers") or sorted(held)
                    for number, (_, name) in zip(numbers, sorted(held.items()), strict=True):
                        assert names.setdefault(number, name) == name, (request, number)
            sharing: dict[tuple[str, int], set[bytes]] = {}
            for member in members:
                for label in set(_STEP_LABELS) & member.get("labels", {}).keys():
                    sharing.setdefault((label, member["labels"][label]["value_id"]), set()).add(
                        canonical_json_v2_bytes(member["reference"]),
                    )
            taken: Counter[tuple[str, str]] = Counter()
            for (label, number), references in sorted(sharing.items()):
                digest = "members-" + sha256_bytes(b"".join(sorted(references)))
                taken[label, digest] += 1
                name = digest if taken[label, digest] == 1 else f"{digest}-{taken[label, digest]}"
                assert names.setdefault(number, name) == name, (request, label, number)
            inputs[role] = [{key: value for key, value in member.items() if key != "numbers"} for member in members]
        for members in inputs.values():
            for member in members:
                if "labels" in member:
                    member["labels"] = {
                        name: label | {"value_id": names[label["value_id"]]} if name in _STEP_LABELS else label
                        for name, label in member["labels"].items()
                    }
        spec = payload["spec"]
        if kind == "render" and "names" in spec:
            spec = spec | {"names": {
                label: {names[int(number)]: name for number, name in values.items()} if label in _STEP_LABELS else values
                for label, values in spec["names"].items()
            }}
        assert len(set(names.values())) == len(names), names
        data = canonical_json_v2_bytes(payload | {"inputs": inputs, "spec": spec})
        return Restated(data, request if data == stored else f"{kind}:{sha256_bytes(data)}", names)

    def header(self, metadata: dict, values) -> dict:
        return metadata | {"coords": {
            name: {key: item for key, item in field.items() if key != "dtype"} | {
                "inline_values": [None if value is None else values[value] for value in field["inline_values"]],
            } if name in _STEP_LABELS else field
            for name, field in metadata.get("coords", {}).items()
        }}

    def effective(self, receipt: dict, request: Restated) -> str:
        return "effective:" + sha256_bytes(canonical_json_v2_bytes({**receipt, "effective": None}) + request.data)
