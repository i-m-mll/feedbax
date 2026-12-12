"""Evaluate selection is authored once and verified from the exact Task closure."""

import numpy as np
import pytest

from feedbax.contracts.base import ArtifactRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.manifest import EvaluationRunManifest, OverridePatch
from feedbax.contracts.model_input import InitialModelSource, encode_document_input
from feedbax.contracts.rollout import (
    STATES_SCHEMA, ResolvedInitialRollout, ResolvedRolloutBinding, RolloutParameters, TrialIdsFromCode, resolve_trial_ids,
)
from feedbax.contracts.task_document import PythonTaskSelection
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_evaluate import STATES_MEDIA_TYPE, initial_evaluation_provenance
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.evaluation_subject import verify_initial_evaluation_states
from tests.support.model_input_defaults import _model
from tests.support.validation_trial_rules import _task


def _cohort(limit):
    return _task({
        "held": {"label": "Held", "over": {"draw": f"0..{limit}"}},
        "extra": {"label": "Extra"},
    }).lower()


def test_trial_selection_preserves_explicit_family_and_sample_order():
    task = _cohort(1)
    assert task.condition_ids == ("held-0", "held-1", "extra")
    assert resolve_trial_ids({"kind": "every_condition"}, task) == ("held-0", "held-1", "extra")
    assert resolve_trial_ids({"kind": "conditions", "ids": ["extra", "held"]}, task) == ("extra", "held-0", "held-1")
    assert resolve_trial_ids({"kind": "conditions", "ids": ["held-1", "held-0"]}, task) == ("held-1", "held-0")
    with pytest.raises(ValueError, match="distinct"):
        resolve_trial_ids({"kind": "conditions", "ids": ["held", "held-1"]}, task)
    with pytest.raises(ValueError, match="fixed cohort"):
        resolve_trial_ids({"kind": "sample", "count": 3}, task)
    assert resolve_trial_ids({"kind": "sample", "count": 3}, task.model_copy(update={"validation_trials": ()})) == (
        "0", "1", "2",
    )


def _initial_evidence(store, task, params, *, recorded, coordinate=None):
    refs = {}
    for role, value in {"subject": InitialModelSource(document=_model(False)), "task": task}.items():
        refs[role], raw = encode_document_input(value)
        store.store_object(raw)
    member = ResolvedInitialRollout(
        initial_model=refs["subject"].sha256, model="1" * 64, task="2" * 64, trials=recorded,
    )
    binding = ResolvedRolloutBinding(members=(member,), seed=params.seed, trial_policy=params.trial_policy)
    resolved = store.store_object(canonical_json_v2_bytes(binding.model_dump(mode="json")))
    states = publish_dataset(store, Dataset.from_arrays({}, coords={
        "trial": Variable(np.array(recorded if coordinate is None else coordinate), ("trial",)),
    }, schema_id=STATES_SCHEMA))
    manifest = EvaluationRunManifest(
        id="initial-proof", status="completed", request=store.store_object(b"request"), resolved_binding=resolved,
        provenance=initial_evaluation_provenance(refs), artifacts=[ArtifactRef(
            role="states", logical_name="summary", sha256=states.content.sha256, size_bytes=states.content.size,
            media_type=STATES_MEDIA_TYPE, storage_backend="feedbax-cas",
            metadata={"descriptor_sha256": states.descriptor_sha256},
        )],
    )
    return manifest, refs


def test_initial_receipt_checks_the_effective_task_and_authored_selection(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path)
    task = _cohort(1)
    params = RolloutParameters(seed=17, trial_set={"kind": "conditions", "ids": ["held"]})
    manifest, refs = _initial_evidence(store, task, params, recorded=("held-0", "held-1"))
    verify_initial_evaluation_states(store, manifest, refs, params)

    changed_rule = RolloutParameters(seed=17, trial_set={"kind": "every_condition"})
    with pytest.raises(ValueError, match="authored selection"):
        verify_initial_evaluation_states(store, manifest, refs, changed_rule)

    replacement = OverridePatch(path="task", op="replace", value=_cohort(2).model_dump(mode="json"))
    changed_task = params.model_copy(update={"variation": (replacement,)})
    with pytest.raises(ValueError, match="authored selection"):
        verify_initial_evaluation_states(store, manifest, refs, changed_task)


def test_python_every_condition_receipt_verifies_without_the_plugin_and_checks_the_axis(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path)
    task = PythonTaskSelection(type="unknown.plugin_task", params={})
    params = RolloutParameters(seed=17, trial_set={"kind": "every_condition"})
    trials = ("north", "south")
    assert resolve_trial_ids(params.trial_set, task) is TrialIdsFromCode.DETERMINED_BY_CODE
    assert resolve_trial_ids(params.trial_set, task, python_conditions=trials) == trials
    manifest, refs = _initial_evidence(store, task, params, recorded=trials)
    verify_initial_evaluation_states(store, manifest, refs, params)

    manifest, refs = _initial_evidence(store, task, params, recorded=trials, coordinate=trials[::-1])
    with pytest.raises(ValueError, match="states differ"):
        verify_initial_evaluation_states(store, manifest, refs, params)

    manifest, refs = _initial_evidence(store, task, params, recorded=("north", "north"))
    with pytest.raises(ValueError, match="distinct nonempty"):
        verify_initial_evaluation_states(store, manifest, refs, params)
