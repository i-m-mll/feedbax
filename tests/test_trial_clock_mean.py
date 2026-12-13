"""Check recorded Mean replay and figure samples against the same independent reference."""

from contextlib import nullcontext
import json

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import TrialFigureTime
from feedbax.contracts.jobs import JobReceipt, ReplayAggregate, ReplayMean, ReplayTrial, ReplayTrials
from feedbax.contracts.rollout import CannotRun
from feedbax.contracts.trial_clock import TrialClockChoice, TrialMeanOptions, TrialMeanSelection
from feedbax.contracts.trial_record import TaskTimelineCue, TrialRecord, TrialTerm
from feedbax.execution.trial_clock import mean_trial_paths
from feedbax.execution.trial_record import aggregate_trials
from feedbax.dataset import Dataset, Variable
from feedbax.dataset_replicates import stack_replicates
from feedbax.persistence.canonical_evaluate import EvaluationResult
from feedbax.persistence.evaluation_trial_records import RecordedTrialLayout
from tests.support.trial_replay import trial_rows
from tests.support.application_registry import application_registries, installed_component_registry

_POSITION = "/v1/model/state/hand/pos"
_TIME = np.arange(9) * 0.5
_TRIALS = ("first", "second", "third")
_START = (2, 4, 1)
_END = (7, 6, 8)
_START_POINT = np.array([-0.1, 0.2], dtype=np.float32)
_TARGETS = np.array([[0.3, -0.2], [0.3, 0.1]], dtype=np.float32)


def _sample(trial, step):
    return (10 * trial + step**2, 5 * trial - step)


@pytest.fixture
def unequal_epochs():
    """Two trials reach Move at different times. Samples exist after their last epoch."""
    axes = ("condition", "trial")
    layout = RecordedTrialLayout(
        epochs=("hold", "move"),
        positions=(_POSITION,), configurations=(),
        discrete_variables=("direction", "start", "target"),
    )
    return Dataset.from_arrays(
        {
            "epoch_start": Variable(
                np.array([[(0, move) for move in _START]]), (*axes, "epoch"),
            ),
            "epoch_end": Variable(
                np.array([list(zip(_START, _END, strict=True))]), (*axes, "epoch"),
            ),
            "epoch_outcome": Variable(np.ones((1, 3, 2), dtype=int), (*axes, "epoch")),
            "/v1/task/variable/direction": Variable(np.array([[0, 0, 1]]), axes),
            "/v1/task/variable/start": Variable(np.broadcast_to(_START_POINT, (1, 3, 2)), (*axes, "xy")),
            "/v1/task/variable/target": Variable(_TARGETS[[0, 0, 1]][None], (*axes, "xy")),
            _POSITION: Variable(
                np.array([[[_sample(trial, step) for step in range(len(_TIME))] for trial in range(3)]]),
                (*axes, "state_time", "xy"), units="m", frame="world",
            ),
        },
        coords={
            "condition": Variable(np.array(["condition-id"]), ("condition",)),
            "trial": Variable(np.array(_TRIALS), ("trial",)),
            "state_time": Variable(_TIME, ("state_time",), units="s", trial_time=TrialFigureTime()),
            "clock": Variable(_TIME, ("state_time",), units="s", trial_time=TrialFigureTime()),
            "xy": Variable(np.array(["x", "y"]), ("xy",)),
        },
        attrs={"trial_record": layout.model_dump(mode="json")},
    )


def _reference(indices, starts):
    """Intersect integer-step ranges independently, with no padded samples."""
    overlap = range(max(-starts[i] for i in indices), min(_END[i] - starts[i] for i in indices) + 1)
    rows = [list(zip(*(_sample(i, step + starts[i]) for i in indices), strict=True)) for step in overlap]
    return (
        [step * 0.5 for step in overlap],
        [[sum(values) / len(values) for values in row] for row in rows],
        [[min(values) for values in row] for row in rows],
        [[max(values) for values in row] for row in rows],
    )


def test_mean_shelf_pools_epoch_rows_and_held_samples_on_the_alignment_clock():
    def trial(name, start, end, signal, term):
        return TrialRecord(
            id=name, inits={}, inputs={"target": [0] * 4}, present={"target": signal},
            variables={"group": name}, variable_defined={},
            timeline=[TaskTimelineCue(epoch="move", start=start, end=end, outcome=1)],
            terms={"cost": TrialTerm(steps=term, covered=True)},
        )

    first = trial("first", 1, 4, [False, True, True, False], [True, False, True, False])
    second = trial("second", 2, 3, [False, False, True, False], [False, True, True, False])
    first.intervention_windows["pulse"] = [False, True, True, False]
    second.intervention_windows["only-second"] = [False, False, True, False]
    aggregate = aggregate_trials([item.model_copy(update={"variables": {}}) for item in (first, second)], n_steps=4)
    assert aggregate.interventions == {
        "pulse": [0, .5, .5, 0], "only-second": [0, 0, .5, 0],
    }
    options = TrialMeanOptions(
        by=[TrialClockChoice(id="group")],
        align=[TrialClockChoice(id="move")],
    )
    result = mean_trial_paths([first, second], np.arange(5), options, TrialMeanSelection(align="move"))
    assert len(result.conditions) == 2
    assert result.shelf.times == [-2, -1, 0, 1, 2, 3]
    assert result.shelf.signals["target"] == [0, 0, 1, .5, 0]
    assert result.shelf.terms["cost"].steps == [0, 1, .5, .5, 0]
    assert result.shelf.interventions == {
        "pulse": [0, 0, .5, .5, 0], "only-second": [0, 0, .5, 0, 0],
    }
    (move,) = result.shelf.epochs
    assert (move.start.mean, move.end.mean, move.end.lower, move.end.upper) == (0, 2, 1, 3)


def _serving(result, dataset, monkeypatch):
    """Make ``result`` read its outputs from ``dataset``, each variable an output of its own."""
    monkeypatch.setattr(type(result), "outputs", property(lambda _: ("summary", *dataset.descriptor.variables)))
    monkeypatch.setattr(result, "open", lambda names=(): nullcontext(dataset))
    monkeypatch.setattr(result, "_open", lambda names=(): nullcontext((dataset, False)))
    monkeypatch.setattr(result, "readable", lambda names: list(names))


@pytest.fixture
def saved_evaluation(tmp_path):
    sha = "a" * 64
    return EvaluationResult(
        tmp_path, "job", "request", JobReceipt(manifest_id="manifest", manifest_sha256=sha),
        manifest_object=ContentObjectRef((sha, 0)), reading=lambda _facts: pytest.fail("the test serves the outputs"),
    )


def test_saved_mean_groups_discrete_values_and_intersects_aligned_times(unequal_epochs, saved_evaluation, monkeypatch):
    result = saved_evaluation
    _serving(result, unequal_epochs, monkeypatch)

    one = result.replay(ReplayTrial(kind="trial", id="second"))
    assert one.drawn.kind == "trials"
    assert [trial["id"] for trial in trial_rows(one.drawn)] == ["second"]
    assert one.mean_options is not None
    assert [choice.id for choice in one.mean_options.by] == ["direction", "start", "target"]
    assert [choice.id for choice in one.mean_options.align] == ["hold", "move"]

    aligned = result.replay(ReplayMean(kind="mean", align="move", by=["direction"]))
    assert aligned.drawn.kind == "mean" and aligned.position is not None
    assert [condition.values for condition in aligned.drawn.mean.conditions] == [{"direction": 0}, {"direction": 1}]
    for condition, indices in zip(aligned.drawn.mean.conditions, ((0, 1), (2,)), strict=True):
        time, mean, lower, upper = _reference(indices, _START)
        assert list(condition.trials) == [_TRIALS[i] for i in indices]
        assert condition.span is not None
        assert (condition.span.start, condition.span.end) == (time[0], time[-1])
        assert condition.time == time
        assert condition.states[aligned.position].mean == mean
        assert condition.states[aligned.position].lower == lower
        assert condition.states[aligned.position].upper == upper
    move = aligned.drawn.mean.conditions[0].epochs[1]
    assert (move.start.lower, move.start.mean, move.start.upper) == (0.0, 0.0, 0.0)
    assert (move.end.lower, move.end.mean, move.end.upper) == (1.0, 1.75, 2.5)

    pooled = result.replay(ReplayMean(kind="mean", by=[]))
    assert pooled.drawn.kind == "mean"
    (condition,) = pooled.drawn.mean.conditions
    assert condition.values == {}
    assert condition.time == _reference((0, 1, 2), (0, 0, 0))[0]


def test_saved_replay_selects_one_replicate_before_checkpoint_and_trial_views(
    unequal_epochs, saved_evaluation, monkeypatch,
):
    descriptor = unequal_epochs.descriptor
    direction = "/v1/task/variable/direction"

    def checkpoints(offset):
        updates = (10, 20)
        variables = {}
        for name, field in descriptor.variables.items():
            values = unequal_epochs.data(name)
            slices = [values + (offset + update if name in {_POSITION, direction} else 0) for update in updates]
            variables[name] = Variable.from_field(np.stack(slices), field, ("update", *field.dims))
        return Dataset.from_arrays(
            variables,
            coords={
                "update": Variable(np.array(updates), ("update",)),
                **{
                    name: Variable.from_field(unequal_epochs.data(name), field, field.dims)
                    for name, field in descriptor.coords.items()
                },
            },
            attrs=descriptor.attrs,
        )

    stacked = stack_replicates(("first-seed", "second-seed"), (checkpoints(0), checkpoints(100)), after="update")
    _serving(saved_evaluation, stacked, monkeypatch)
    for position, offset in enumerate((20, 120)):
        selected = saved_evaluation.replay(ReplayTrial(kind="trial", id="second"), replicate=position, checkpoint=20)
        assert selected.drawn.kind == "trials" and selected.position is not None
        (trial,) = trial_rows(selected.drawn)
        assert trial["id"] == "second"
        np.testing.assert_array_equal(trial["states"][selected.position]["samples"], unequal_epochs.data(_POSITION)[0, 1] + offset)

        all_trials = saved_evaluation.replay(
            ReplayMean(kind="mean", align="move", by=[]), replicate=position, checkpoint=20,
        )
        assert all_trials.drawn.kind == "mean"
        (cohort,) = all_trials.drawn.mean.conditions
        assert list(cohort.trials) == list(_TRIALS)
        time, mean, _, _ = _reference((0, 1, 2), _START)
        assert cohort.time == time
        np.testing.assert_allclose(cohort.states[selected.position].mean, np.array(mean) + offset)

        aggregate = saved_evaluation.replay(ReplayAggregate(kind="aggregate"), replicate=position, checkpoint=20).drawn
        assert aggregate.kind == "aggregate"
        assert (aggregate.variables["direction"].least, aggregate.variables["direction"].greatest) == (offset, offset + 1)

    with pytest.raises(CannotRun, match="/replicate: choose a retained replicate for replay"):
        saved_evaluation.replay(ReplayTrials(kind="trials"))
    for invalid in (-1, 2):
        with pytest.raises(CannotRun, match="/replicate: the chosen replicate is absent"):
            saved_evaluation.replay(ReplayTrials(kind="trials"), replicate=invalid, checkpoint=20)
    _serving(saved_evaluation, unequal_epochs, monkeypatch)
    with pytest.raises(CannotRun, match="/replicate: the retained result has no replicate dimension"):
        saved_evaluation.replay(ReplayTrials(kind="trials"), replicate=0)


def test_saved_figure_mean_uses_the_same_aligned_sample_reference(unequal_epochs, tmp_path):
    from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
    from feedbax.contracts.effective_success import BoundMember
    from feedbax.contracts.figure_document import FigureDocument
    from feedbax.contracts.request_identity import decode_request, encode_request
    from feedbax.contracts.request_refs import ALONE_KEY, InputMember, ProductRef
    from feedbax.contracts.request_specs import RenderRequestSpec
    from feedbax.contracts.studio_figure import FigureTaskNames
    from feedbax.host.light_worker import _figure_recorded_dataset, render_saved_figure
    from feedbax.plot.dataset_figure import render
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.dataset import publish_dataset

    document = FigureDocument.model_validate({
        "data": ["states"],
        "layout": [{"name": "path", "row": 1, "col": 1}],
        "layers": [
            {
                "name": "path", "panel": "path", "role": "states", "mark": "line",
                "group": ["condition", "trial"],
                "encode": {"x": "clock", "y": {
                    "variable": _POSITION, "select": {"xy": {"index": 0}},
                }},
            },
            {
                "name": "authored", "panel": "path", "role": "states", "mark": "line",
                "encode": {"x": "state_time", "y": "state_time"},
            },
        ],
    })
    store = ImmutableArtifactBlobProvider(tmp_path)
    ref = publish_dataset(store, unequal_epochs)
    encoded = encode_request(RenderRequestSpec(document=document), {"states": (InputMember(
        reference=ProductRef(request_id="evaluate:" + "a" * 64, role="states"),
    ),)})
    request = decode_request(encoded.data, encoded.documents.__getitem__)
    bindings = {"states": (BoundMember(
        key=ALONE_KEY, content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": ref.descriptor_sha256},
    ),)}
    plain = json.loads(render_saved_figure(store, request, bindings))
    descriptor = unequal_epochs.descriptor

    def recorded_source(trials):
        def subset(name):
            axis = descriptor.field(name).dims
            selection = tuple(trials if dim == "trial" else slice(None) for dim in axis)
            return Variable.from_field(unequal_epochs.data(name, selection), descriptor.field(name), axis)

        data = Dataset.from_arrays(
            {name: subset(name) for name in descriptor.variables},
            coords={name: subset(name) for name in descriptor.coords}, attrs=descriptor.attrs,
        )
        return _figure_recorded_dataset(data, frozenset())

    # Direction 0 has one trial in each retained dataset. They must contribute
    # to one mean and band even though the display names come from today's Task.
    recorded = [recorded_source(slice(0, 1)), recorded_source(slice(1, None))]
    rendered = json.loads(render(
        document, {"states": unequal_epochs}, mean=TrialMeanSelection(align="move"),
        recorded_trials={"states": recorded},
        task_names={"states": FigureTaskNames(axes={}, variables={"direction": "Reach direction", "target": "Goal"})},
    ).to_json())
    assert rendered["layout"]["meta"]["panels"]["path"]["time"]["zero_epoch"] == "move"
    traces = rendered["data"]
    assert traces[-1] == plain["data"][-1]
    assert [trace["meta"]["group"]["trial"] for trace in traces[:-1] if "trial" in trace["meta"]["group"]] == list(_TRIALS)
    labels = ("Reach direction=0 · Goal=[0.3, -0.2]", "Reach direction=1 · Goal=[0.3, 0.1]")
    for direction, (indices, label) in enumerate(zip(((0, 1), (2,)), labels, strict=True)):
        group = {
            "condition": "condition-id", "direction": direction,
            "start": canonical_json_v2_bytes(_START_POINT.tolist()).decode(),
            "target": canonical_json_v2_bytes(_TARGETS[direction].tolist()).decode(),
        }
        upper, lower, average = [trace for trace in traces[:-1] if trace["meta"]["group"] == group]
        assert {trace["name"] for trace in (upper, lower, average)} == {label}
        assert len({trace["legendgroup"] for trace in (upper, lower, average)}) == 1
        time, mean, mins, maxes = _reference(indices, _START)
        for trace, values in ((average, mean), (lower, mins), (upper, maxes)):
            assert trace["x"] == time
            assert trace["y"] == [xy[0] for xy in values]
        assert lower["fill"] == "tonexty"


def test_stacked_figure_matches_the_bound_member_with_repeated_trial_ids(unequal_epochs):
    from feedbax.contracts.project_sweep import SweepCoordinate, SweepInputMember
    from feedbax.dataset_sweep import stack_dataset_members
    from feedbax.host.light_worker import _figure_recorded_dataset
    from feedbax.plot.figure_trial_clock import FigureTrialSource

    descriptor = unequal_epochs.descriptor
    start = unequal_epochs.data("epoch_start").copy()
    start[0, 1, 1] = 3
    other = Dataset.bind(
        descriptor,
        tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
        load_tensor=lambda name, index: start[index] if name == "epoch_start" else unequal_epochs.data(name, index),
    )
    plotted = stack_dataset_members([
        (SweepInputMember("first-run", {"mass": SweepCoordinate("light", value=1)}), unequal_epochs),
        (SweepInputMember("second-run", {"mass": SweepCoordinate("heavy", value=2)}), other),
    ])
    source = FigureTrialSource(plotted, [
        _figure_recorded_dataset(unequal_epochs, frozenset({"first-run"})),
        _figure_recorded_dataset(other, frozenset({"second-run"})),
    ], plotted.data)

    trial, _ = source.project({"mass": (1,), "trial": (1,)})
    assert trial.id == "second"
    assert trial.timeline[1].start == 3


def test_loaded_linear_state_replay_poses_and_averages_retained_replicates(
    tmp_path, unequal_epochs, saved_evaluation, monkeypatch,
):
    from feedbax.contracts.artifact_custody import ContentTree, ContentTreeFile
    from feedbax.contracts.loaded_model import ImportedModelSource, encode_imported_model_document
    from feedbax.contracts.model_input import encode_document_input
    from feedbax.contracts.project import Project
    from feedbax.contracts.rollout import RolloutParameters
    from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.studio.scene_geometry import prepare_scene_geometry

    registry = installed_component_registry()
    payload = {
        "step_seconds": "10 ms", "ports": {},
        "interior": {"components": {"plant": {
            "kind": "leaf", "label": "Point mass", "type": "feedbax.LinearStateSpace",
            "revision": 3,
            "fields": {"pos_slice": [0, 2], "initial_state": [99, 3, 5, -99]},
        }}},
    }
    store = ImmutableArtifactBlobProvider(tmp_path)
    model = StoredModelDocument.model_validate(payload).lower(registry)
    model_pin = store.store_object(encode_imported_model_document(model))
    tree = store.store_tree(ContentTree(files=(ContentTreeFile(relative_path="graph.json", object=model_pin),)))
    ref, raw = encode_document_input(ImportedModelSource(
        kind="imported", model=model_pin, weights=tree, encoding={"descriptor_sha256": "a" * 64},
    ))
    assert store.store_object(raw).sha256 == ref.sha256
    params = RolloutParameters.model_validate(
        {"seed": 0, "trial_set": {"kind": "conditions", "ids": list(_TRIALS)}, "variation": [
            {"path": "graph.nodes.plant.params.pos_slice", "op": "replace", "value": [1, 3]},
        ]},
    )
    monkeypatch.setattr(saved_evaluation, "_verified_manifest", lambda _: (None, params, ref))
    descriptor = unequal_epochs.descriptor
    vector = "/v1/model/state/plant/vector"
    samples = unequal_epochs.data(_POSITION)

    def replicate(offset):
        return Dataset.from_arrays(
            {name: Variable.from_field(unequal_epochs.data(name), field, field.dims)
             for name, field in descriptor.variables.items() if name != _POSITION} | {
                vector: Variable(np.pad(samples + offset, [(0, 0), (0, 0), (0, 0), (1, 1)], constant_values=99),
                                 ("condition", "trial", "state_time", "plant:unit")),
            },
            coords={name: Variable.from_field(unequal_epochs.data(name), field, field.dims)
                    for name, field in descriptor.coords.items()},
            attrs={"trial_record": descriptor.attrs["trial_record"] | {"positions": []}},
        )

    dataset = stack_replicates(("alpha", "beta"), (replicate(0), replicate(100)))
    _serving(saved_evaluation, dataset, monkeypatch)
    replay = saved_evaluation.replay(ReplayTrial(kind="trial", id="second"), replicate=1, components=registry)
    assert replay.position is not None
    [trial] = trial_rows(replay.drawn)
    track = trial["states"][replay.position]
    assert (track["frame"], track["units"]) == ("world", "m")
    assert track["samples"] == (samples[0, 1] + 100).tolist()
    mean = saved_evaluation.replay(ReplayMean(kind="mean", by=[]), replicate=1, components=registry)
    assert mean.drawn.kind == "mean"
    assert mean.drawn.mean.conditions[0].states[replay.position].mean[0] == [110, 105]

    payload["interior"]["components"]["plant"]["fields"]["pos_slice"] = [1, 3]
    project = Project.model_validate({"documents": {"fitted": {
        "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "label": "Fitted Model", "payload": payload,
    }}})
    from feedbax.contracts.studio_scene import SceneRecordedRequest, SceneRestRequest

    registries = application_registries(components=registry)
    rest = prepare_scene_geometry(project, "fitted", SceneRestRequest(kind="rest"), registries)
    retained = saved_evaluation.recorded_pose_addresses(registry)
    missing = prepare_scene_geometry(
        project, "fitted", SceneRecordedRequest(kind="recorded", result="result", poses=[{}]), registries,
        retained=retained,
    )
    expected_initial = [110, 105]
    first = prepare_scene_geometry(
        project, "fitted", SceneRecordedRequest(
            kind="recorded", result="result", poses=[{replay.position: track["samples"][0]}],
            initial_pose={replay.position: expected_initial},
        ), registries, retained=retained,
    )
    later = prepare_scene_geometry(
        project, "fitted", SceneRecordedRequest(
            kind="recorded", result="result", poses=[{replay.position: track["samples"][-1]}],
        ), registries, retained=retained,
    )
    (element,) = rest.elements
    key = element.address.to_text()
    assert element.name == "Point mass"
    assert rest.frame.geometry[key].position == (3, 5)
    assert missing.frames[0].geometry == {}
    assert missing.elements[0].address == element.address
    assert missing.elements[0].diagnostic is not None
    assert first.elements == later.elements
    assert first.initial.geometry[key].position == tuple(expected_initial)
    assert later.initial is None
    assert later.frames[0].geometry[key].position == tuple(track["samples"][-1])


def test_a_mean_over_trials_whose_clock_is_not_one_recorded_clock_is_refused_by_trial(unequal_epochs):
    """Caught: a figure whose runs record no clock for a plotted trial, or two it cannot tell apart, fails under Mean
    with a bare exception sentence instead of `mean_clock_unmatched` naming the trial."""
    from feedbax.contracts.refusal import Refused
    from feedbax.host.light_worker import _figure_recorded_dataset
    from feedbax.plot.figure_trial_clock import FigureTrialSource

    recorded = _figure_recorded_dataset(unequal_epochs, frozenset())
    for sources in ([], [recorded, recorded]):
        source = FigureTrialSource(unequal_epochs, sources, unequal_epochs.data)
        with pytest.raises(Refused) as refused:
            source.project({"condition": (0,), "trial": (1,)})
        (refusal,) = refused.value.refusals
        assert (refusal.code, refusal.trial) == ("mean_clock_unmatched", "second")


def test_a_mean_over_a_trial_whose_epochs_lie_outside_its_samples_is_refused_by_trial():
    """Caught: an epoch recorded past the trial's last state sample fails under Mean as a bare exception sentence
    instead of `mean_epoch_outside_samples` naming the trial."""
    from feedbax.contracts.refusal import Refused
    from feedbax.execution.trial_clock import TrialClockRecord, align_trials

    options = TrialMeanOptions(by=[], align=[TrialClockChoice(id="move")])
    record = TrialClockRecord(
        id="late", values={}, timeline=[TaskTimelineCue(epoch="move", start=1, end=9, outcome=1)],
        state_time=_TIME,
    )
    with pytest.raises(Refused) as refused:
        align_trials([record], options, TrialMeanSelection(by=[], align="move"))
    (refusal,) = refused.value.refusals
    assert (refusal.code, refusal.trial) == ("mean_epoch_outside_samples", "late")
