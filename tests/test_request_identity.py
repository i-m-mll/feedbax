from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from feedbax.contracts.canonical_json import (
    CanonicalJsonError,
    CanonicalJsonErrorCode,
    canonical_json_v2_bytes,
)
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.request_identity import (
    REQUEST_KINDS,
    RequestDocumentMemo,
    decode_request,
    encode_request,
    generate_identity_fields,
    identity_contract,
)
from feedbax.contracts.request_identity_guard import (
    validate_identity_contract,
    validate_identity_transition,
)
from feedbax.contracts.request_refs import (
    BarrierMember,
    ContentRef,
    InputMember,
    ProductRef,
    SlotMember,
)
from feedbax.contracts.request_specs import (
    AnalysisRequestSpec,
    EvaluationRequestSpec,
    NumericalSettings,
    RenderRequestSpec,
    DocumentTrainingConfig,
    DocumentTrainingRequestSpec,
)
from feedbax.contracts.training import UnplacedTrialDocuments
from feedbax.planner.project_plan import compile_project
from tests.support.managed_train_fixture import managed_train_project

_CORPUS = Path(__file__).parent / "fixtures" / "request_identity_corpus.json"


def _read_corpus():
    return json.loads(_CORPUS.read_bytes())["requests"]


def _managed_train():
    plan = compile_project(managed_train_project())
    (data,) = plan.requests.values()
    spec = decode_request(data, plan.documents.__getitem__).spec
    assert isinstance(spec, DocumentTrainingRequestSpec)
    return spec


def test_managed_light_request_identity_corpus_round_trips():
    rows = _read_corpus()
    assert set(REQUEST_KINDS) - {"train"} == {row["kind"] for row in rows}
    for row in rows:
        spec_type = REQUEST_KINDS[row["kind"]].spec_type
        spec = spec_type.model_validate_json(json.dumps(row["spec"]))
        request = encode_request(spec, row["inputs"])
        assert json.loads(request.data)["schema"] == "feedbax.request.v2"
        stored = decode_request(request.data, request.documents.__getitem__)
        assert stored.id == request.id == row["id"], row["source"]
        assert encode_request(stored.spec, stored.inputs) == request


def test_only_a_placing_train_carries_the_product_task_in_its_request():
    spec = _managed_train()
    ordinary = encode_request(spec, {})
    assert "unplaced" not in json.loads(ordinary.data)["spec"]["trial_documents"]
    documents = spec.trial_documents
    task = documents.task
    assert task is not None and len(task.condition_ids) > 1
    member = task.validation_trials[0]
    unplaced = UnplacedTrialDocuments(
        model=documents.model, task=task.model_copy(update={"validation_trials": (member,)}),
    )
    with_placement = spec.model_copy(update={"trial_documents": documents.model_copy(update={"unplaced": unplaced})})
    placing = encode_request(with_placement, {})
    assert placing.id != ordinary.id
    restored = decode_request(placing.data, placing.documents.__getitem__).spec
    assert isinstance(restored, DocumentTrainingRequestSpec)
    assert restored.trial_documents.task.condition_ids == task.condition_ids
    assert restored.trial_documents.product_documents().task.condition_ids == (member.id,)

    product = with_placement.trial_documents.unplaced
    interior = product.model.interior
    owner, component = next(iter(interior.components.items()))
    first, *others = product.task.variables
    renamed_product = product.model_copy(update={
        "model": product.model.model_copy(update={"interior": interior.model_copy(update={
            "components": interior.components | {owner: component.model_copy(update={"name": "A renamed owner"})},
        })}),
        "task": product.task.model_copy(update={
            "variables": (first.model_copy(update={"name": "A renamed variable"}), *others),
        }),
    })
    renamed = with_placement.model_copy(update={
        "trial_documents": with_placement.trial_documents.model_copy(update={"unplaced": renamed_product}),
    })
    assert encode_request(renamed, {}).id == placing.id


def _with_settings(spec, **changes):
    """A new spec whose settings are ``spec``'s with ``changes``: a spec is shared, so its settings never change."""
    return type(spec).model_validate(spec.model_dump(round_trip=True) | {"settings": {**spec.settings, **changes}})


def _with_bindings(spec, bindings):
    """A new spec whose Trial documents bind ``bindings`` beside ``spec``'s own."""
    documents = spec.trial_documents
    return spec.model_copy(update={"trial_documents": documents.model_copy(
        update={"input_bindings": {**documents.input_bindings, **bindings}},
    )})


def test_factored_document_reuse_keeps_current_values_and_input_bindings():
    spec = _with_settings(_managed_train(), typed_value=True)
    memo = RequestDocumentMemo()
    first = encode_request(spec, {}, document_memo=memo)
    assert first == encode_request(spec, {})

    new_seed = spec.seed + 1 if spec.seed is not None else 0
    spec = spec.model_copy(update={"seed": new_seed})
    seeded = encode_request(spec, {}, document_memo=memo)
    assert seeded == encode_request(spec, {})
    assert seeded.id != first.id and seeded.documents == first.documents

    inputs = {
        "checkpoint": (
            InputMember(key="first", reference=ProductRef(request_id=first.id, role="checkpoint")),
        )
    }
    bound = encode_request(spec, inputs, document_memo=memo)
    assert bound == encode_request(spec, inputs)
    assert bound.id != seeded.id and bound.documents == seeded.documents

    spec = _with_settings(spec, typed_value=1)
    changed = encode_request(spec, inputs, document_memo=memo)
    assert changed == encode_request(spec, inputs)
    assert changed.id != bound.id and len(changed.documents.keys() - bound.documents.keys()) == 1


def test_inline_trial_memo_preserves_canonical_requests_and_window_facts():
    spec = _managed_train()
    memo = RequestDocumentMemo()
    first = encode_request(spec, {}, document_memo=memo, capture_train_task=True)
    assert first.train_task is not None

    def compare(current, inputs):
        expected = encode_request(current, inputs, capture_train_task=True)
        actual = encode_request(current, inputs, document_memo=memo, capture_train_task=True)
        assert actual == expected
        assert actual.train_task == expected.train_task
        return actual

    inputs = {"checkpoint": (
        InputMember(key="first", reference=ProductRef(request_id=first.id, role="checkpoint")),
    )}
    optimizer = spec.settings["optimizer"]
    spec = _with_settings(spec, optimizer=optimizer | {"learning_rate": optimizer["learning_rate"] | {"value": 0.007}})
    assert compare(spec, inputs).id != first.id
    narrow = spec
    spec = _with_settings(spec, wide=1e20)
    wide = compare(spec, inputs)
    assert wide.train_task is None
    with pytest.raises(CanonicalJsonError, match="unsafe_integer"):
        decode_request(wide.data, wide.documents.__getitem__)
    spec = narrow
    assert compare(spec, inputs).train_task == first.train_task

    for document in ("model", "task", "objective"):
        prior = compare(spec, inputs)
        documents = spec.trial_documents
        old = getattr(documents, document)
        field, value = {"model": ("step_seconds", 0.02), "task": ("id", "different-task"),
                        "objective": ("id", "different-objective")}[document]
        spec = spec.model_copy(update={
            "trial_documents": documents.model_copy(update={document: old.model_copy(update={field: value})}),
        })
        assert compare(spec, inputs).id != prior.id

    prior = compare(spec, inputs)
    assert compare(_with_bindings(spec, {"extra": "different"}), inputs).id != prior.id


def test_a_reused_params_member_encodes_the_request_it_was_dumped_into():
    def spec(edits):
        return EvaluationRequestSpec(evaluation_type="feedbax.rollout", params={
            "seed": 3, "variation": [edit.model_dump(mode="json") for edit in edits],
        })

    memo = RequestDocumentMemo()
    gain = (OverridePatch(path="model.gain", value=[1.5, 2**52]), OverridePatch(path="task.noise", value={"scale": "ä"}))
    for edits in (gain, (), gain, (OverridePatch(path="model.gain", value=2.0),), gain):
        current = spec(edits)
        assert encode_request(current, {}, document_memo=memo, params_from={"variation": edits}) == encode_request(current, {})


def test_inline_trial_memo_keeps_canonical_error_precedence_and_paths():
    spec = _managed_train()
    memo = RequestDocumentMemo()
    first = encode_request(spec, {}, document_memo=memo, capture_train_task=True)
    bad = InputMember(
        key="candidate", reference=ContentRef(sha256="a" * 64, size=2**53),
    )
    inputs = {"checkpoint": (bad,)}
    with pytest.raises(CanonicalJsonError) as raised:
        encode_request(spec, inputs, document_memo=memo, capture_train_task=True)
    assert raised.value.path == "/inputs/checkpoint/0/reference/size"

    malformed = spec.model_copy(update={"trial_documents": spec.trial_documents.model_copy(
        update={"input_bindings": {"target": "\ud800"}},
    )})
    for document_memo in (None, memo):
        with pytest.raises(CanonicalJsonError) as raised:
            encode_request(malformed, inputs, document_memo=document_memo, capture_train_task=True)
        assert raised.value.path == "/target"
        assert raised.value.code == CanonicalJsonErrorCode.LONE_SURROGATE
    assert encode_request(spec, {}, document_memo=memo, capture_train_task=True) == first

    numbered = _with_bindings(spec, {"1": "target"})
    encode_request(numbered, {}, document_memo=memo, capture_train_task=True)
    spec = _with_bindings(spec, {1: "target"})
    with pytest.raises(CanonicalJsonError) as raised:
        encode_request(spec, {}, document_memo=memo, capture_train_task=True)
    assert raised.value.code == CanonicalJsonErrorCode.NON_STRING_KEY


def test_absent_values_and_retired_spellings_contract():
    checked = identity_contract()
    assert checked["fields"] == generate_identity_fields()
    validate_identity_contract(checked)

    model = "feedbax.contracts.request_specs.DocumentTrainingConfig"
    changed = deepcopy(checked)
    changed["fields"][model]["replicates"]["absent"] = None
    with pytest.raises(ValueError, match="absent value changed"):
        validate_identity_transition(checked, changed)

    changed = deepcopy(checked)
    changed["retired"]["fields"].append(
        {"model": model, "field": "replicates", "migration": "training-v2"}
    )
    with pytest.raises(ValueError, match="field reused"):
        validate_identity_contract(changed)
    del changed["fields"][model]["replicates"]
    with pytest.raises(ValueError, match="no registered migration"):
        validate_identity_transition(checked, changed)
    validate_identity_transition(checked, changed, migrations={"training-v2"})


def test_author_default_move_keeps_nested_stored_absence():
    original = _managed_train()
    config = DocumentTrainingConfig()
    original = original.model_copy(update={"training_config": config})
    old = encode_request(original, {})

    field = DocumentTrainingConfig.model_fields["replicates"]
    default = field.default
    precision = NumericalSettings.model_fields["matmul_precision"]
    old_precision = precision.default
    try:
        field.default = 2
        precision.default = "high"
        DocumentTrainingConfig.model_rebuild(force=True)
        NumericalSettings.model_rebuild(force=True)
        DocumentTrainingRequestSpec.model_rebuild(force=True)
        author = original.model_copy(
            update={
                "training_config": DocumentTrainingConfig(),
                "numerical_settings": NumericalSettings(),
            }
        )
        new = encode_request(author, {})
        assert new.id != old.id
        assert json.loads(new.data)["spec"]["training_config"]["replicates"] == 2

        stored = decode_request(old.data, old.documents.__getitem__)
        assert isinstance(stored.spec, DocumentTrainingRequestSpec)
        assert stored.spec.training_config.replicates == default
        assert stored.spec.numerical_settings.matmul_precision == old_precision
        assert json.loads(new.data)["spec"]["numerical_settings"]["matmul_precision"] == "high"
        assert stored.id == old.id
    finally:
        field.default = default
        precision.default = old_precision
        DocumentTrainingConfig.model_rebuild(force=True)
        NumericalSettings.model_rebuild(force=True)
        DocumentTrainingRequestSpec.model_rebuild(force=True)


def test_cached_absence_preserves_canonical_number_and_boolean_distinctions():
    spec = _managed_train().model_copy(update={"training_config": DocumentTrainingConfig()})
    memo = RequestDocumentMemo()
    baseline = encode_request(spec, {}, document_memo=memo)

    def with_replicas(value):
        # A validated model can be changed by model_copy without another validation.
        config = spec.training_config.model_copy(update={"replicates": value})
        return spec.model_copy(update={"training_config": config})

    assert encode_request(with_replicas(1), {}, document_memo=memo) == baseline
    changed = encode_request(with_replicas(True), {}, document_memo=memo)
    assert changed.id != baseline.id
    assert json.loads(changed.data)["spec"]["training_config"]["replicates"] is True
    with pytest.raises(ValueError, match="unsafe_integer"):
        encode_request(with_replicas(2**53), {}, document_memo=memo)


def test_request_references_and_runtime_settings_are_typed_identity():
    spec = EvaluationRequestSpec(evaluation_type="rollout", params={"gain": 1})
    first = InputMember(
        key="a",
        reference=ProductRef(
            request_id="train:" + "a" * 64, role="checkpoint", select=SlotMember(slot="model")
        ),
    )
    second = InputMember(
        key="b", reference=ContentRef(sha256="b" * 64, size=100, media_type="application/json")
    )
    request = encode_request(spec, {"initial": (first, second)})
    equivalent = spec.model_copy(update={"params": {"gain": 1.0}})
    assert encode_request(equivalent, {"initial": (first, second)}).id == request.id
    assert encode_request(spec, {"initial": (second, first)}).id != request.id
    at_barrier = InputMember(
        key="a",
        reference=ProductRef(
            request_id="train:" + "a" * 64,
            role="checkpoint",
            select=BarrierMember(name="warmup"),
        ),
    )
    assert encode_request(spec, {"initial": (at_barrier, second)}).id != request.id
    changed = spec.model_copy(
        update={"numerical_settings": NumericalSettings(matmul_precision="high")}
    )
    assert encode_request(changed, {"initial": (first, second)}).id != request.id
    assert decode_request(request.data, request.documents.__getitem__).inputs == {
        "initial": (first, second)
    }
    with pytest.raises(ValueError, match="Duplicate input key"):
        encode_request(spec, {"initial": (first, first)})


def test_operation_settings_preserve_literal_family_keys():
    spec = AnalysisRequestSpec(
        analysis_type="fixture.settings",
        params={"value": {"$family": "literal-data", "value": 42}},
    )
    request = encode_request(spec, {})
    decoded = decode_request(request.data, request.documents.__getitem__)
    assert decoded.spec == spec


def test_managed_training_preserves_seed_and_factored_settings():
    spec = _managed_train().model_copy(update={"seed": (1 << 32) - 1})
    request = encode_request(spec, {})
    data = json.loads(request.data)
    assert data["spec"]["seed"] == (1 << 32) - 1
    decoded = decode_request(request.data, request.documents.__getitem__)
    assert encode_request(decoded.spec, {}) == request
    with pytest.raises(ValueError, match="Invalid request document bytes"):
        decode_request(request.data, lambda digest: b"{}")
    config = spec.training_config.model_copy(update={"batch_size": 9})
    another = encode_request(spec.model_copy(update={"training_config": config}), {})
    assert another.documents == request.documents
    assert another.id != request.id


@pytest.mark.parametrize("kind", ["train", "evaluate"])
def test_retired_generic_envelope_is_refused(kind):
    data = canonical_json_v2_bytes(
        {"schema": "feedbax.request.v1", "kind": kind, "spec": {}, "inputs": {}}
    )
    with pytest.raises(ValueError, match="Unsupported stored request envelope"):
        decode_request(data, {}.__getitem__)


def test_shared_spec_keeps_canonical_error_order_and_paths():
    authored = next(row["spec"] for row in _read_corpus() if row["kind"] == "render")
    spec = RenderRequestSpec.model_validate_json(json.dumps(authored))
    panel = spec.document.layout[0].model_copy(update={"name": chr(0xD800)})
    malformed = spec.model_copy(update={
        "document": spec.document.model_copy(update={"layout": (panel,)}),
    })
    member = InputMember.model_construct(
        key=chr(0xD800),
        reference=ProductRef(request_id="train:" + "a" * 64, role="checkpoint"),
    )
    with pytest.raises(CanonicalJsonError) as error:
        encode_request(malformed, {"initial": (member,)})
    assert error.value.code == CanonicalJsonErrorCode.LONE_SURROGATE
    assert error.value.path == "/spec/document/layout/0/name"

    with pytest.raises(CanonicalJsonError) as error:
        encode_request(spec, {"initial": (member,)})
    assert error.value.code == CanonicalJsonErrorCode.LONE_SURROGATE
    assert error.value.path == "/inputs/initial/0/key"


def test_shared_spec_keeps_storage_only_input_diagnostics():
    spec = EvaluationRequestSpec(evaluation_type="rollout")
    member = InputMember(
        key="candidate",
        reference=ContentRef(
            sha256="a" * 64,
            size=2**53,
        ),
    )
    with pytest.raises(CanonicalJsonError) as error:
        encode_request(spec, {"initial": (member,)})
    assert error.value.code == CanonicalJsonErrorCode.UNSAFE_INTEGER
    assert error.value.path == "/inputs/initial/0/reference/size"
