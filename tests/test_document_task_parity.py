"""Qualify document tasks and objectives against captured class outputs."""

import json
from pathlib import Path

from dataclasses import replace

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from feedbax.compiler import GraphDocument, compile_graph
from feedbax.compiler.model_document import ResolvedModelInterface, lower_model_document
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.expression_values import (
    LENGTH,
    TIME,
    Level,
    ScopedValue,
    Site,
    ValueBase,
    ValueType,
)
from feedbax.expression_builtins import register_builtins
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.expression_text import ParsedField, parse
from feedbax.objectives.document import (
    ObjectiveDocument,
    ObjectiveExecutor,
    ObjectiveInputs,
    ObjectiveTerm,
    Reduction,
    compile_objective,
)
from feedbax.contracts.task_document import VALUE_TYPES, Length, Rest, Until
from feedbax.contracts.time_units import TimeValue
from feedbax.contracts.window import Window, WindowEpoch
from feedbax.tasks.document import (
    Cell,
    DocumentTask,
    Epoch,
    EpochEnd,
    Link,
    Signal,
    TaskDocument,
    TaskParameters,
    ValidationTrial,
    Variable,
    compile_task,
)
from feedbax.runtime.epoch_windows import EpochRecord
from feedbax.runtime.graph import GraphTraceRequest
from feedbax.compiler.model_reset import ModelResetError, ModelResetPlan
from tests.test_model_document_plan import _nested_model


def _ks_statistic(first: np.ndarray, second: np.ndarray) -> float:
    from scipy.stats import ks_2samp

    return float(ks_2samp(first, second).statistic)


PERIOD = 0.01
STEPS = 80
POINT = ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH)
REAL = ValueType(base=ValueBase.REAL)
TIME_TYPE = ValueType(base=ValueBase.REAL, dimensions=TIME)
BOOLEAN = ValueType(base=ValueBase.BOOLEAN)


PORTLESS = ResolvedModelInterface(PERIOD, (), (), (), ())


def reset_position(interface):
    return next(
        field.address for field in interface.reset.fields
        if field.address.element.path == ("state", "effector/position")
    )


def _model_payload(*, curl=False, writable_gru=False, rename=False):
    payload = _nested_model()
    payload["step_seconds"] = PERIOD
    inputs = payload["ports"]["inputs"]
    inputs[0]["type"]["unit"] = "m"
    payload["ports"]["outputs"] = [
        {"id": "command", "name": "command", "type": {"shape": [2]}},
    ]
    payload["interior"]["wires"]["effector-wire"] = {
        "source": {"owner": "component", "component": "wrapper", "port": "force"},
        "target": {"owner": "outputs", "port": "command"},
    }
    if curl:
        payload["interior"]["components"]["curl"] = {
            "kind": "leaf", "name": "Curl", "type": "feedbax.CurlField",
        }
        payload["interior"]["wires"]["plant-wire"]["target"] = {"owner": "component", "component": "curl", "port": "force"}
        payload["interior"]["wires"]["curl-drive"] = {
            "source": {"owner": "component", "component": "curl", "port": "force"},
            "target": {"owner": "component", "component": "plant", "port": "force"},
        }
        payload["interior"]["wires"]["curl-feedback"] = {
            "source": {"owner": "component", "component": "plant", "port": "effector"},
            "target": {"owner": "component", "component": "curl", "port": "effector"},
        }
    if writable_gru:
        wrapper = payload["interior"]["components"]["wrapper"]
        cell_owner = wrapper["interior"]["components"]["controller"]
        controller = cell_owner["interior"]
        del controller["wires"]["carry"]
        controller["components"]["cell"]["fields"]["stateful"] = True
        hidden_port = {"id": "hidden", "name": "hidden", "type": {}}
        payload["ports"]["outputs"].append(hidden_port)
        for owner, name, output in (
            (payload, "wrapper", "hidden"),
            (wrapper, "controller", "hidden"),
            (cell_owner, "cell", "output"),
        ):
            if owner is not payload:
                owner["ports"]["outputs"].append(hidden_port)
            owner["interior"]["wires"]["hidden-output"] = {
                "source": {"owner": "component", "component": name, "port": output},
                "target": {"owner": "outputs", "port": "hidden"},
            }
        controller["wires"]["decode"]["attachments"] = [{
            "kind": "delay", "id": "read-delay", "delay": {"value": 2, "unit": "st"},
            "initial_source": {"kind": "wire", "source": {"owner": "component", "component": "cell", "port": "output"}},
        }]
    if rename:
        payload["interior"]["components"]["plant"]["name"] = "Renamed plant"
        payload["interior"]["components"]["wrapper"]["name"] = "Renamed wrapper"
    return payload


def _pair_model(**options):
    model = ModelDocument.model_validate(_model_payload(**options))
    registry = ComponentRegistry()
    lowered = lower_model_document(model, registry)
    source = lowered.graph.input_bindings["reach_target"]
    prototypes = {source: jax.ShapeDtypeStruct((2,), jnp.float32)}
    interface = lowered.interface(model, registry, input_prototypes=prototypes)
    graph = compile_graph(
        GraphDocument(graph=lowered.graph),
        registry,
        input_prototypes=prototypes,
        initialization_key=jr.key(4),
    ).graph
    return interface, graph


@pytest.fixture(scope="module")
def paired_model():
    return _pair_model()


@pytest.fixture
def functions():
    registry = FunctionRegistry()
    register_builtins(registry)
    registry.seal()
    return registry


def name(identifier, value_type, level=Level.STEP):
    return ScopedValue(id=identifier, name=identifier, type=value_type, level=level)


def expression(text, scope=()):
    result = parse(text, Site(expected=REAL, finest=Level.STEP, names=tuple(scope)))
    assert isinstance(result, ParsedField), result
    return result.value


def example(kind, functions, *, zero=False, interface=PORTLESS, reference_validation=False):
    delayed = kind == "delayed"
    initial = kind == "stabilization"
    names = (
        name("start", POINT, Level.TRIAL),
        name("target", POINT, Level.TRIAL),
        name("catch", BOOLEAN, Level.TRIAL),
    )

    def variable(index, text):
        item = names[index]
        return Variable(id=item.id, name=item.name, type=item.type, value=expression(text, names))

    sampled = "[U(-0.4, 0.5), U(-0.3, 0.45)]"
    variables = [variable(0, sampled), variable(1, "start" if initial else sampled)]
    if delayed:
        variables.append(variable(2, "B(0.5)"))
        first = expression("0 st" if zero else "U(5 st, 14 st)")
        epochs = (
            Epoch(id="hold", name="hold", end=Length(length=first, max_steps=14)),
            Epoch(id="cue", name="cue", end=Length(length=expression("U(10 st, 19 st)"), max_steps=19)),
            Epoch(id="move", name="move", end=Rest()),
        )
    else:
        epochs = (Epoch(id="move", name="move", end=Length(length=expression(f"{STEPS} st"))),)

    def cell(start, end, text):
        return Cell(id=f"{start}-{end}", first_epoch=start, last_epoch=end, value=expression(text, names))

    def signal(identifier, value_type, *cells):
        return Signal(id=identifier, name=identifier, type=value_type, cells=cells)

    first = epochs[0].id
    target_cells = (
        (cell("hold", "cue", "start"), cell("move", "move", "where(catch, start, target)"))
        if delayed
        else (cell(first, "move", "target"),)
    )
    signals = [
        signal("target_pos", POINT, cell("cue" if delayed else first, "move", "target")),
        signal(
            "target_vel",
            ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH.combine(TIME, -1)),
            cell("cue" if delayed else first, "move", "[0, 0]"),
        ),
        signal("goal", POINT, *target_cells),
    ]
    if delayed:
        signals.extend(
            (
                signal(
                    "fixation",
                    REAL,
                    cell("hold", "cue", "1"),
                    cell("move", "move", "where(catch, 1, 0)"),
                ),
                signal("target_on", REAL, cell("cue", "move", "1")),
            )
        )
    doc = TaskDocument(
        id=kind,
        variables=tuple(variables),
        epochs=epochs,
        signals=tuple(signals),
        links=(Link(model_field=reset_position(interface).to_text(), variable="start"),) if interface.reset.fields else (),
        fixed_steps=STEPS,
        validation_trials=validation_rows(kind) if reference_validation else (ValidationTrial(),),
    )
    task = compile_task(
        doc,
        functions,
        model=interface,
        input_bindings={"task-input": "target_pos"} if interface.inputs else None,
    )
    assert isinstance(task, DocumentTask), task
    return doc, task


REFERENCE_DIR = Path(__file__).parent / "fixtures" / "retirement"


def reference_metadata():
    return json.loads((REFERENCE_DIR / "reference.json").read_text())


def validation_rows(kind):
    return tuple(
        ValidationTrial(
            id=f"trial-{index}",
            variables={name: expression(json.dumps(value)) for name, value in row["variables"].items()},
            epoch_steps=row["epoch_steps"],
        )
        for index, row in enumerate(reference_metadata()["tasks"][kind]["validation_rows"], 1)
    )


@pytest.fixture(scope="module")
def references():
    with np.load(REFERENCE_DIR / "legacy_task_reference.npz", allow_pickle=False) as arrays:
        yield arrays


def objective(kind, task, functions):
    velocity = ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH.combine(TIME, -1))
    retained = (
        name("hand", POINT),
        name("velocity", velocity),
        name("command", ValueType(base=ValueBase.REAL, shape=(2,))),
        name("activity", ValueType(base=ValueBase.REAL, shape=(4,))),
    )
    scope = (*retained, *task.interface.variables, *task.interface.signals, name("u", REAL))
    terms = []

    def add(identifier, measure, dimensions=REAL.dimensions, weight="1", reduction=Reduction.SUM):
        terms.append(
            ObjectiveTerm(
                id=identifier,
                measure=expression(measure, scope),
                measure_type=ValueType(base=ValueBase.REAL, dimensions=dimensions),
                weight=expression(weight, scope),
                reduction=reduction,
            )
        )

    if kind == "delayed":
        add("effector_fixation", "sqnorm(hand - goal) * fixation", LENGTH.raised(2))
    discount = "1"
    if kind == "simple":
        x = f"(u + {1 / STEPS})"
        discount = " * ".join([x] * 6)
    add("effector_position", "sqnorm(hand - goal)", LENGTH.raised(2), discount)
    add(
        "effector_final_velocity",
        "sqnorm(velocity)",
        velocity.dimensions.raised(2),
        reduction=Reduction.LAST,
    )
    add("nn_output", "sqnorm(command)", weight="0.0001" if kind == "delayed" else "0.00001")
    add("nn_hidden", "sqnorm(activity)", weight="0.00001")
    executor = compile_objective(
        ObjectiveDocument(id=kind, terms=tuple(terms)), scope[:-1], functions, task=task
    )
    assert isinstance(executor, ObjectiveExecutor), executor
    return executor


def vectorized_signals(kind, trial):
    steps = jnp.arange(STEPS)
    goal = trial.variables["target"][:, None, :]
    target = jnp.broadcast_to(goal, (goal.shape[0], STEPS, 2))
    if kind != "delayed":
        return {"target_pos": target, "target_vel": jnp.zeros_like(target), "goal": target}
    cue = trial.epochs.starts[:, 1, None]
    move = trial.epochs.starts[:, 2, None]
    catch = trial.variables["catch"][:, None]
    fixation = (steps < move) | catch
    visible = steps >= cue
    return {
        "target_pos": jnp.where(visible[..., None], target, 0),
        "target_vel": jnp.zeros_like(target),
        "goal": jnp.where(fixation[..., None], trial.variables["start"][:, None, :], target),
        "fixation": fixation,
        "target_on": visible,
    }


@pytest.mark.parametrize("kind", ["simple", "delayed", "stabilization"])
def test_document_trial_and_objective_match_reference(kind, functions, references):
    doc, task = example(kind, functions, reference_validation=True)
    assert TaskDocument.model_validate_json(doc.model_dump_json()) == doc
    run_key = jr.key(1)
    keys = jr.split(run_key, 250)
    fixture = f"{kind}/train"
    variables = {name: jnp.asarray(references[f"{fixture}/variables/{name}"]) for name in ("start", "target")}
    epoch_steps = {}
    if kind == "delayed":
        variables["catch"] = jnp.asarray(references[f"{fixture}/variables/catch"])
        epoch_steps = {
            name: jnp.asarray(references[f"{fixture}/epoch_steps/{name}"]) for name in ("hold", "cue")
        }
    given = TaskParameters(variables=variables, epoch_steps=epoch_steps)
    batch = jax.jit(jax.vmap(lambda key, parameters: task.ahead(parameters, run_key, key)))
    trial = batch(keys, given)
    validation = jax.jit(task.validation)(TaskParameters(), run_key)
    limits = reference_metadata()["comparison"]
    for cohort, result in (("train", trial), ("validation", validation)):
        prefix = f"{kind}/{cohort}"
        for signal, data in result.inputs.items():
            expected = references[f"{prefix}/inputs/{signal}"]
            if cohort == "validation" and data.dtype.kind == "f":
                np.testing.assert_allclose(data, expected, **limits["validation_float"])
            else:
                np.testing.assert_array_equal(data, expected)
            np.testing.assert_array_equal(result.present[signal], references[f"{prefix}/present/{signal}"])
        bounds = references[f"{prefix}/epoch_bounds"]
        np.testing.assert_array_equal(result.epochs.starts, bounds[:, :-1])
        np.testing.assert_array_equal(result.epochs.ends, bounds[:, 1:])
        np.testing.assert_allclose(result.variables["start"], references[f"{prefix}/init/pos"],
                                   **limits["validation_float"])
        assert (result.epochs.outcomes == EpochEnd.LENGTH).all()
    for signal, expected in vectorized_signals(kind, trial).items():
        np.testing.assert_array_equal(trial.inputs[signal], expected)
    np.testing.assert_array_equal(
        validation.inputs["goal"], task.validation(TaskParameters(), jr.key(99)).inputs["goal"]
    )

    retained = {
        name: jnp.asarray(references[f"{kind}/objective/observed/{name}"])
        for name in ("hand", "velocity", "command", "activity")
    }
    executor = objective(kind, task, functions)
    results = jax.jit(lambda kept: executor.evaluate(kept, trial, run_key=run_key, trial_keys=keys))(retained)
    tree = executor(retained, trial, ObjectiveInputs(run_key, keys))
    tolerance = limits["objective_float"]
    np.testing.assert_allclose(tree.total, results.loss, **tolerance)
    np.testing.assert_allclose(results.loss, references[f"{kind}/objective/total"], **tolerance)
    for term, observed in results.terms.items():
        assert int(observed.covered) == keys.shape[0]
        np.testing.assert_allclose(
            observed.value, references[f"{kind}/objective/terms/{term}/weighted_total"], **tolerance,
        )


@pytest.mark.parametrize(
    ("authored", "bounds"), [("0.025 s", (3, 3)), ("U(0.025 s, 0.045 s)", (3, 5))],
)
def test_epoch_lengths_pair_exact_decimal_half_steps_once(functions, authored, bounds):
    task = TaskDocument(
        id="clock", variables=(), signals=(),
        epochs=(Epoch(id="move", name="move", end=Length(length=expression(authored))),),
    )
    compiled = compile_task(task, functions, model=PORTLESS)
    assert isinstance(compiled, DocumentTask), compiled
    assert (compiled.step_counts[0].least, compiled.step_counts[0].greatest) == bounds
    key = jr.key(77)
    lengths = jax.vmap(lambda trial: compiled.init(TaskParameters(), key, trial)[0].epochs.ends[0])(
        jr.split(key, 48),
    )
    assert set(lengths.tolist()) == set(range(bounds[0], bounds[1] + 1))


def test_zero_length_and_delayed_distribution(functions, references):
    _, zero = example("delayed", functions, zero=True)
    key = jr.key(5)
    trial = jax.jit(zero.ahead)(TaskParameters(), key, key)
    assert trial.epochs.starts[:2].tolist() == [0, 0]
    assert trial.epochs.ends[0] == 0
    assert trial.present["target_pos"][-1]

    _, task = example("delayed", functions)
    new_keys = jr.split(jr.key(17), 20_000)

    def new_draw(key):
        prepared, _ = task.init(TaskParameters(), key, key)
        epochs = prepared.epochs
        return (
            (epochs.ends - epochs.starts)[:2],
            prepared.values["catch"],
            prepared.values["start"],
            prepared.values["target"],
        )

    before = tuple(references[f"delayed/distribution/{field}"] for field in ("epoch_lengths", "catch", "start", "target"))
    after = jax.jit(jax.vmap(new_draw))(new_keys)
    for index, (lo, hi) in enumerate(reference_metadata()["tasks"]["delayed"]["distribution"]["epoch_ranges_half_open"]):
        for values in (before[0][:, index], after[0][:, index]):
            np.testing.assert_array_equal(np.unique(values), np.arange(lo, hi))
            proportions = np.bincount(np.asarray(values) - lo) / len(values)
            assert np.max(np.abs(proportions - 1 / (hi - lo))) < 0.01
    assert abs(float(jnp.mean(before[1])) - float(jnp.mean(after[1]))) < 0.02
    for b, a in zip(before[2:], after[2:], strict=True):
        for dimension in range(2):
            assert (
                _ks_statistic(np.asarray(b[:, dimension]), np.asarray(a[:, dimension])) < 0.025
            )


def test_objective_windows_reduce_defined_samples_with_history(functions):

    keys = jr.split(jr.key(3), 3)
    key = keys[0]
    x = name("x", REAL)
    steps = 5
    task = compile_task(
        TaskDocument(
            id="windows",
            variables=(),
            signals=(),
            epochs=(
                Epoch(id="first", name="first", end=Length(length=expression("1 st"))),
                Epoch(id="left", name="left", end=Length(length=expression("2 st"))),
                Epoch(id="right", name="right", end=Length(length=expression("2 st"))),
            ),
        ),
        functions,
        model=PORTLESS,
    )
    assert isinstance(task, DocumentTask), task
    batch = jax.vmap(lambda trial_key: task.ahead(TaskParameters(), key, trial_key))(keys)
    batch = batch._replace(
        epochs=EpochRecord(
            starts=jnp.asarray([[0, 1, 3], [0, -1, -1], [-1, -1, -1]]),
            ends=jnp.asarray([[1, 3, 5], [1, -1, -1], [-1, -1, -1]]),
            outcomes=jnp.asarray([[1, 1, 1], [1, 0, 0], [0, 0, 0]]),
        )
    )
    formula = expression("diff(x)", (x,))
    terms = tuple(
        ObjectiveTerm(
            id=reduction.value,
            measure=formula,
            reduction=reduction,
            window=Window(spans=(WindowEpoch(kind="epoch", epoch="first"), WindowEpoch(kind="epoch", epoch="left"), WindowEpoch(kind="epoch", epoch="right"))),
        )
        for reduction in Reduction
    ) + (
        ObjectiveTerm(id="left", measure=formula, reduction=Reduction.SUM, window=Window(spans=(WindowEpoch(kind="epoch", epoch="left"),))),
        ObjectiveTerm(id="right", measure=formula, reduction=Reduction.SUM, window=Window(spans=(WindowEpoch(kind="epoch", epoch="right"),))),
        ObjectiveTerm(id="disabled", measure=expression("42"), enabled=False),
    )
    executor = compile_objective(
        ObjectiveDocument(id="difference", terms=terms), (x,), functions, task=task
    )
    assert isinstance(executor, ObjectiveExecutor), executor
    retained = {"x": jnp.broadcast_to(jnp.arange(steps, dtype=float) ** 2, (3, steps))}
    score = jax.jit(
        lambda trace: executor.evaluate(
            trace,
            batch,
            run_key=key,
            trial_keys=keys,
        )
    )
    actual = score(retained)
    assert set(actual.terms) == {"sum", "mean", "last", "max", "left", "right"}
    expected = {"sum": 16.0, "mean": 4.0, "last": 7.0, "max": 7.0, "left": 4.0, "right": 12.0}
    for term, value in actual.terms.items():
        assert int(value.covered) == 1
        assert float(value.value) == expected[term]
    assert actual.terms["left"].value + actual.terms["right"].value == actual.terms["sum"].value
    np.testing.assert_array_equal(actual.trial_losses, [sum(expected.values()), 0, 0])
    assert actual.loss == actual.trial_losses.mean()
    tree = executor(retained, batch, ObjectiveInputs(key, keys))
    np.testing.assert_allclose(tree.total, actual.loss)
    missing = score({})
    assert int(missing.terms["sum"].covered) == 0
    np.testing.assert_array_equal(missing.trial_losses, [0, 0, 0])
    derivative = jax.grad(lambda trace: score({"x": trace}).terms["right"].value)(retained["x"])
    np.testing.assert_array_equal(derivative[0], [0, 0, -1, 0, 1])
    np.testing.assert_array_equal(derivative[1:], 0)


def test_batch_loss_is_the_mean_of_total_cost_per_trial(functions):
    task = compile_task(TaskDocument(
        id="batch-cost", variables=(), signals=(),
        epochs=(Epoch(id="move", name="Move", end=Length(length=expression("1 st"))),),
    ), functions, model=PORTLESS)
    assert isinstance(task, DocumentTask)
    key = jr.key(13)
    keys = jr.split(key, 2)
    trials = jax.vmap(lambda trial_key: task.ahead(TaskParameters(), key, trial_key))(keys)
    trials = trials._replace(epochs=EpochRecord(
        starts=jnp.asarray([[0], [-1]]), ends=jnp.asarray([[1], [-1]]), outcomes=jnp.asarray([[1], [0]]),
    ))
    x = name("x", REAL)
    document = ObjectiveDocument(id="cost", terms=(
        ObjectiveTerm(id="base", measure=expression("2")),
        ObjectiveTerm(
            id="reach", measure=expression("x", (x,)), reduction=Reduction.SUM,
            window=Window(spans=(WindowEpoch(kind="epoch", epoch="move"),)),
        ),
    ))
    objective = compile_objective(document, (x,), functions, task=task)
    assert isinstance(objective, ObjectiveExecutor)
    result = objective.evaluate({"x": jnp.asarray([[8.0], [90.0]])}, trials, run_key=key, trial_keys=keys)
    np.testing.assert_array_equal(result.trial_losses, [10, 2])
    assert result.loss == result.trial_losses.mean() == 6
    assert result.terms["base"] == (2, 2)
    assert result.terms["reach"] == (8, 1)


def test_objective_family_reports_one_masked_sum_without_changing_the_loss(functions):
    from feedbax.compiler.model_signals import ModelMeasureScope
    from feedbax.contracts.jobs import JobReceipt, StudioEvaluationCheckpoint
    from feedbax.contracts.objective_document import StoredObjectiveDocument
    from feedbax.dataset import Dataset, Variable as DatasetVariable
    from feedbax.execution.evaluation_fields import declare_evaluation_fields
    from feedbax.execution.trial_execution import TrialEvaluation
    from feedbax.execution.trial_places import bind_trial_places
    from feedbax.persistence.canonical_evaluate import _objective_points
    from feedbax.persistence.evaluation_trial_records import read_trial_record, trial_dataset_fields
    from feedbax.runtime.raw_state import RawStateLayout

    task = compile_task(TaskDocument(
        id="task", variables=(), signals=(),
        epochs=(Epoch(id="move", name="Move", end=Length(length=expression("2 st"))),),
    ), functions, model=PORTLESS)
    assert isinstance(task, DocumentTask), task
    key = jr.key(13)
    keys = jr.split(key, 3)
    trials = jax.vmap(lambda trial_key: task.ahead(TaskParameters(), key, trial_key))(keys)
    trials = trials._replace(epochs=EpochRecord(
        starts=jnp.asarray([[0], [1], [-1]]), ends=jnp.asarray([[2], [2], [-1]]),
        outcomes=jnp.asarray([[1], [1], [0]]),
    ))
    retained = {"x": jnp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])}

    def term(index):
        return {
            "label": "Movement energy",
            "measure": f"sqnorm(point(x * 1 m, {index} * 1 m))",
            "measure_type": ValueType(base=ValueBase.REAL, dimensions=LENGTH.raised(2)).model_dump(mode="json"),
            "weight": f"{index} + 1", "reduction": "sum",
            "window": {"spans": [{
                "kind": "moment", "at": {
                    "anchor": {"kind": "epoch", "epoch": "move", "edge": "start"}, "offset": f"{index} * 1 st",
                },
            }]},
        }

    base = {"measure": "sqnorm([0..1])"}
    family_document = StoredObjectiveDocument.model_validate({
        "id": "cost", "terms": {"base": base, "energy": {**term("k"), "over": {"k": "0..1"}}},
    }).lower()
    explicit_document = StoredObjectiveDocument.model_validate({
        "id": "cost", "terms": {"base": base, "energy-0": term(0), "energy-1": term(1)},
    }).lower()
    assert tuple(t.model_copy(update={"family": None}) for t in family_document.terms) == explicit_document.terms
    family = compile_objective(family_document, (name("x", REAL),), functions, task=task)
    explicit = compile_objective(explicit_document, (name("x", REAL),), functions, task=task)
    assert isinstance(family, ObjectiveExecutor) and isinstance(explicit, ObjectiveExecutor), (family, explicit)
    places = bind_trial_places(family, task, {})
    opts = {"run_key": key, "trial_keys": keys}
    result, traces = family.evaluate_with_traces(retained, trials, observed_points=places.observations, **opts)
    expected = explicit.evaluate(retained, trials, **opts)
    np.testing.assert_array_equal(result.trial_losses, expected.trial_losses)
    np.testing.assert_array_equal(result.trial_losses, [12, 17, 1])
    assert result.loss == expected.loss == 10
    assert result.terms == family.evaluate(retained, trials, **opts).terms == {"base": (1, 3), "energy": (13.5, 2)}
    assert family(retained, trials, ObjectiveInputs(key, keys)).total == result.loss
    single = jax.tree.map(lambda value: value[0], trials)
    signal = {"x": retained["x"][0]}
    assert family.trial_loss(signal, single, key, keys[0]) == explicit.trial_loss(signal, single, key, keys[0]) == 12

    declaration = declare_evaluation_fields(
        task, "states", "update", documented_task=None, trials=("first", "second", "third"), objective=family,
        places=places, scope=ModelMeasureScope((), {}, {}), raw_states=False,
    )
    fields, coords, layout = trial_dataset_fields(
        task, TrialEvaluation(result, trials, retained, None, traces), RawStateLayout(()),
        declaration=declaration, leading=("update", "condition"), places=places,
    )
    for name_, summary in result.terms.items():
        fields[f"objective/terms/{name_}"] = DatasetVariable(np.asarray([[summary.value]]), ("update", "condition"))
        fields[f"objective/coverage/{name_}"] = DatasetVariable(np.asarray([[summary.covered]]), ("update", "condition"))
    fields["objective/total"] = DatasetVariable(np.asarray([[result.loss]]), ("update", "condition"))
    dataset = Dataset.from_arrays(fields, coords=coords)
    first = read_trial_record(dataset, "first", (0, 0, 0), layout)
    assert set(first.terms) == {"base", "energy"}
    energy = first.terms["energy"]
    assert energy.steps == [True, True] and energy.covered and energy.value == 11
    assert energy.values == [1, 10] and energy.weights is None
    assert [place.samples for place in energy.places] == [[(1, 0), (2, 0)], [(1, 1), (2, 1)]]
    second = read_trial_record(dataset, "second", (0, 0, 1), layout).terms["energy"]
    assert second.steps == [False, True] and second.values == [0, 16] and second.value == 16
    third = read_trial_record(dataset, "third", (0, 0, 2), layout).terms["energy"]
    assert third.steps == [False, False] and not third.covered and third.value is None
    checkpoint = StudioEvaluationCheckpoint(
        job_id="train", request_id="training", completed_updates=3, publication_cursor=1,
        transaction=JobReceipt(manifest_id="train-3", manifest_sha256="a" * 64),
        transaction_root_sha256="b" * 64, binding_sha256="c" * 64,
    )
    (point,) = _objective_points(dataset, [checkpoint], family_document, 3)
    assert [(t.path, t.name, t.value, t.coverage) for t in point.terms] == [
        ("/base", "base", 1, 3), ("/energy", "Movement energy", 13.5, 2),
    ]


def test_objective_power_ramp_and_five_step_lag(functions):
    x = name("x", REAL)
    age = name("age", TIME_TYPE)
    horizon = name("horizon", TIME_TYPE, Level.TRIAL)
    power = name("power", REAL, Level.TRIAL)
    names = (x, age, horizon, power)
    task = compile_task(
        TaskDocument(
            id="lag",
            variables=(),
            signals=(),
            epochs=(
                Epoch(id="lead", name="Lead", end=Length(length=expression("3 st"))),
                Epoch(id="hold", name="Hold", end=Length(length=expression("5 st"))),
            ),
        ),
        functions,
        model=PORTLESS,
    )
    assert isinstance(task, DocumentTask), task
    signal = expression("x", names)
    lagged = expression("lag(x, 5)", names)
    executor = compile_objective(
        ObjectiveDocument(id="terms", terms=(
            ObjectiveTerm(
                id="ramp", measure=signal,
                weight=expression("(age / horizon) ** power", names),
                reduction=Reduction.SUM,
            ),
            ObjectiveTerm(id="lagged-measure", measure=lagged, reduction=Reduction.SUM, window=Window(spans=(WindowEpoch(kind="epoch", epoch="hold"),))),
            ObjectiveTerm(
                id="lagged-weight", measure=signal, weight=lagged, reduction=Reduction.SUM, window=Window(spans=(WindowEpoch(kind="epoch", epoch="hold"),)),
            ),
        )),
        names, functions, task=task,
    )
    assert isinstance(executor, ObjectiveExecutor), executor
    key = jr.key(0)
    trial = task.ahead(TaskParameters(), key, key)
    terms = executor.trial_terms(
        {"x": jnp.arange(1.0, 9.0), "age": jnp.arange(8.0), "horizon": 8.0, "power": 2.0},
        trial, key, key,
    )
    assert float(terms["ramp"].reduced.value) == pytest.approx(924 / 64)
    assert float(terms["lagged-measure"].reduced.value) == 1 + 2 + 3
    assert float(terms["lagged-weight"].reduced.value) == 6 * 1 + 7 * 2 + 8 * 3
    for term in ("lagged-measure", "lagged-weight"):
        np.testing.assert_array_equal(terms[term].steps, [False] * 5 + [True] * 3)


def test_inherited_objective_preserves_term_ids_without_observing_missing_values(functions):
    from feedbax.objectives.document import ObjectiveUse

    x, y = name("x", REAL), name("y", REAL)
    task = compile_task(
        TaskDocument(id="replacement", variables=(), signals=(), epochs=(Epoch(id="probe", name="Probe", end=Rest()),),
                     fixed_steps=2),
        functions, model=PORTLESS,
    )
    assert isinstance(task, DocumentTask), task
    document = ObjectiveDocument(id="inherited", terms=(
        ObjectiveTerm(id="covered", measure=expression("x", (x,))),
        ObjectiveTerm(id="missing-measure", measure=expression("y", (y,))),
        ObjectiveTerm(id="missing-weight", measure=expression("x", (x,)), weight=expression("y", (y,))),
        ObjectiveTerm(id="missing-epoch", measure=expression("x", (x,)), window=Window(spans=(WindowEpoch(kind="epoch", epoch="probe"), WindowEpoch(kind="epoch", epoch="move")))),
    ))
    strict = compile_objective(document, (x,), functions, task=task)
    assert not isinstance(strict, ObjectiveExecutor)
    assert {problem.path[:2] for problem in strict} == {
        ("terms", "missing-measure"), ("terms", "missing-weight"), ("terms", "missing-epoch"),
    }
    scorer = compile_objective(document, (x,), functions, task=task, use=ObjectiveUse.INHERITED)
    assert isinstance(scorer, ObjectiveExecutor), scorer
    assert [item.id for item in scorer.names] == ["x"]
    key = jr.key(0)
    batch = task.validation(TaskParameters(), key)
    result = scorer.evaluate({"x": jnp.asarray([[1.0, 3.0]])}, batch, run_key=key, trial_keys=key[None])
    assert float(result.loss) == 2
    assert {name: int(value.covered) for name, value in result.terms.items()} == {
        "covered": 1, "missing-measure": 0, "missing-weight": 0, "missing-epoch": 0,
    }


def test_temporal_variable_can_leave_a_cell_absent(functions):
    time_name = name("time", TIME_TYPE)
    velocity = name("velocity", REAL)
    document = TaskDocument(
        id="coverage",
        variables=(
            Variable(
                id="velocity",
                name="velocity",
                type=REAL,
                value=expression("ddt(time)", (time_name,)),
            ),
        ),
        epochs=(
            Epoch(id="before", name="before", end=Length(length=expression("2 st"))),
            Epoch(id="after", name="after", end=Length(length=expression("2 st"))),
        ),
        signals=(
            Signal(
                id="seen",
                name="seen",
                type=REAL,
                cells=(
                    Cell(
                        id="seen",
                        first_epoch="before",
                        last_epoch="after",
                        value=expression("velocity", (velocity,)),
                    ),
                ),
            ),
        ),
    )
    task = compile_task(document, functions, model=replace(PORTLESS, period_seconds=0.5))
    assert isinstance(task, DocumentTask), task
    key = jr.key(4)
    trial = jax.jit(task.ahead)(TaskParameters(), key, key)
    assert trial.present["seen"].tolist() == [False, True, True, True]
    assert trial.variable_defined["velocity"].tolist() == [False, True, True, True]
    np.testing.assert_array_equal(trial.inputs["seen"], [0.0, 1.0, 1.0, 1.0])


def test_nested_reset_updates_observations_and_delay_queues():
    interface, graph = _pair_model(writable_gru=True)
    scope = ("wrapper", "controller")
    identifier = ModelAddress.at_state(scope, "cell", "hidden").to_text()
    output_id = ModelAddress.at_state(scope, "cell", "output").to_text()
    field = next(field for field in interface.reset.fields if field.address.to_text() == identifier)
    key = jr.key(32)
    hidden = jnp.ones(field.type.shape, dtype=jnp.int32)
    reset = interface.reset.prepare(graph, {identifier: hidden}, key=key)
    controller = graph.nodes["wrapper"].nodes["controller"]
    cell = controller.nodes["cell"]
    state = cell.state_view(reset.state)
    assert state.hidden.dtype == jnp.dtype(field.dtype)
    np.testing.assert_array_equal(state.hidden, hidden)
    np.testing.assert_array_equal(cell.initial_outputs(state)["output"], hidden)
    np.testing.assert_array_equal(reset.outputs["hidden"], hidden)
    carry = reset.cycle_init["__nested__", "wrapper"]["__nested__", "controller"]
    np.testing.assert_array_equal(carry["readout", "input"], jnp.stack((hidden, hidden)))
    explicit = interface.reset.prepare(graph, {identifier: hidden, output_id: hidden + 2}, key=key)
    np.testing.assert_array_equal(cell.state_view(explicit.state).hidden, hidden)
    np.testing.assert_array_equal(explicit.outputs["hidden"], hidden + 2)
    explicit_carry = explicit.cycle_init["__nested__", "wrapper"]["__nested__", "controller"]
    np.testing.assert_array_equal(explicit_carry["readout", "input"], jnp.stack((hidden + 2, hidden + 2)))
    default = interface.reset.prepare(graph, {}, key=key)
    np.testing.assert_array_equal(cell.state_view(default.state).hidden, 0)
    renamed, _ = _pair_model(writable_gru=True, rename=True)
    assert renamed.reset.fields == interface.reset.fields


def test_scalar_distance_initializes_both_coordinates(functions, paired_model):
    interface, graph = paired_model
    doc, _ = example("simple", functions, interface=interface)
    start, target = doc.variables
    start = start.model_copy(update={
        "type": ValueType(base=ValueBase.REAL, dimensions=LENGTH), "value": expression("0.25 m"),
    })
    task = compile_task(
        doc.model_copy(update={"variables": (start, target)}), functions,
        model=interface, input_bindings={"task-input": "target_pos"},
    )
    assert isinstance(task, DocumentTask), task
    key = jr.key(0)
    trial = task.ahead(TaskParameters(), key, key)
    reset = interface.reset.prepare(graph, trial.inits, key=key)
    np.testing.assert_array_equal(graph.nodes["plant"].state_view(reset.state).effector.pos, [0.25, 0.25])


def test_writable_reset_fields_refuse_read_only_shapes_and_dtypes(paired_model):
    interface, graph = paired_model
    writable = reset_position(interface)
    unsupported = ModelAddress.at_state((), "plant", "effector/acceleration")
    key = jr.key(0)
    for address, value, message in (
        (unsupported, [0.0, 0.0], "not a declared writable"),
        (writable, [[1.0, 2.0]], "shape"),
        (writable, [True, False], "real"),
    ):
        with pytest.raises(ModelResetError, match=message) as error:
            interface.reset.prepare(graph, {address.to_text(): value}, key=key)
        assert error.value.address == address.to_text()


def test_trial_configuration_changes_force_without_mutating_model():
    interface, graph = _pair_model(curl=True)
    fields = {field.address.element.path: field for field in interface.reset.fields}
    assert {path for path in fields if path[0] == "fields"} == {
        ("fields", "active"), ("fields", "scale"), ("fields", "amplitude"),
    }
    key = jr.key(11)
    updates = {
        ("state", "effector/position"): [0.5, -0.25],
        ("state", "effector/velocity"): [2.0, 1.0],
        ("fields", "active"): True,
        ("fields", "scale"): 2,
        ("fields", "amplitude"): 3,
    }
    inits = {fields[path].address.to_text(): value for path, value in updates.items()}
    reset = interface.reset.prepare(graph, inits, key=key)
    plant = graph.nodes["plant"]
    curl = graph.nodes["curl"]
    effector = plant.state_view(reset.state).effector
    np.testing.assert_array_equal(effector.pos, updates["state", "effector/position"])
    np.testing.assert_array_equal(effector.vel, updates["state", "effector/velocity"])
    inputs = {"effector": effector, "force": jnp.zeros((2,), dtype=jnp.float32)}
    active, _ = curl(inputs, reset.state, key=key)
    default = interface.reset.prepare(graph, {}, key=key)
    inactive, _ = curl(inputs, default.state, key=key)
    np.testing.assert_array_equal(active["force"], [-6, 12])
    np.testing.assert_array_equal(inactive["force"], 0)
    assert not bool(curl.configuration_values()["active"])


def test_a_start_the_model_requires_is_a_problem_until_a_variable_initializes_it(functions, paired_model):
    """Catches a task that pairs with a Model whose state has no start of its own, leaving it at whatever the
    component's storage holds."""
    interface, _ = paired_model
    position = reset_position(interface).to_text()
    required = replace(interface, reset=ModelResetPlan(tuple(
        replace(binding, field=replace(binding.field, required=True))
        if binding.field.address.to_text() == position else binding
        for binding in interface.reset._bindings
    )))
    doc, _ = example("simple", functions, interface=interface)
    overrides = {"task-input": "target_pos"}
    unset = compile_task(doc.model_copy(update={"links": ()}), functions, model=required, input_bindings=overrides)
    assert [problem.path for problem in unset] == [("links", position)]
    # Catches a missing start not tied to its Model value, which Studio could then name only by the Task's links.
    assert unset[0].model_address == reset_position(interface)
    # Catches a link to a variable that does not exist placed nowhere, though it leaves its Model value unstarted.
    dangling = compile_task(
        doc.model_copy(update={"links": (Link(model_field=position, variable="ghost"),)}),
        functions, model=required, input_bindings=overrides,
    )
    assert [(problem.path, problem.model_address) for problem in dangling] == [
        (("links", position), reset_position(interface)),
    ]
    assert not isinstance(compile_task(doc, functions, model=required, input_bindings=overrides), tuple)


@pytest.mark.parametrize("kind", ["simple", "delayed", "stabilization"])
def test_document_pair_drives_signed_model_graph_with_real_reset(kind, functions, paired_model):
    interface, graph = paired_model
    doc, task = example(kind, functions, interface=interface, reference_validation=True)
    (port,) = interface.inputs
    (command,) = interface.outputs
    assert port.required and port.type == POINT
    assert ModelAddress.from_text(port.id).element.end.port == "task-input"
    assert task.period == graph.period_seconds == graph.nodes["plant"].dt == PERIOD
    refused = compile_task(doc, functions, model=interface)
    assert any(problem.path == ("model", "inputs", port.id) for problem in refused)
    bad = compile_task(
        doc,
        functions,
        model=interface,
        input_bindings={"task-input": "target_vel"},
    )
    assert bad[0].code.value == "type_mismatch"
    read_only = reset_position(interface)
    read_only = read_only.model_copy(update={"element": read_only.element.model_copy(update={
        "path": ("fields", "mass"),
    })})
    bad = compile_task(
        doc.model_copy(update={"links": (Link(model_field=read_only.to_text(), variable="start"),)}),
        functions, model=interface, input_bindings={"task-input": "target_pos"},
    )
    assert bad[0].path == ("links", read_only.to_text())
    assert bad[0].code.value == "unknown_name"
    # Catches a link problem not tied to its variable, which Studio would then mark on the Task as a whole.
    assert bad[0].variable == "start"

    run_key = jr.key(8)
    keys = jr.split(run_key, 6)
    trials = jax.jit(jax.vmap(lambda key: task.ahead(TaskParameters(), run_key, key)))(keys)
    trace = (
        GraphTraceRequest("state_path", "hand", path="plant.effector.pos"),
        GraphTraceRequest("state_path", "velocity", path="plant.effector.vel"),
    )

    def run(trial, key):
        inputs = task.model_inputs(trial)
        prepared = interface.reset.prepare(graph, trial.inits, key=key, inputs=inputs)
        before = graph.nodes["plant"].state_view(prepared.state).effector
        outputs, _, retained = graph.rollout_with_trace(
            inputs,
            prepared.state,
            key=key,
            n_steps=task.n_steps,
            trace=trace,
            cycle_init=prepared.cycle_init,
        )
        return before, outputs["command"], retained

    initial, output, retained = jax.jit(jax.vmap(run))(trials, keys)
    np.testing.assert_array_equal(initial.pos, trials.inits[reset_position(interface).to_text()])
    np.testing.assert_array_equal(initial.vel, 0)
    np.testing.assert_array_equal(initial.force, 0)
    assert output.shape == (6, STEPS, 2)
    np.testing.assert_allclose(
        retained["hand"][:, 0],
        initial.pos + retained["velocity"][:, 0] * (PERIOD / 2),
        atol=2e-6,
        rtol=0,
    )
    np.testing.assert_array_equal(
        task.model_inputs(trials)["reach_target"], trials.inputs["target_pos"]
    )
    term = ObjectiveTerm(
        id="effort",
        measure=expression("sqnorm(command)", (command,)),
        weight=expression("2.3"),
        reduction=Reduction.SUM,
        window=Window(spans=(WindowEpoch(kind="epoch", epoch="move"),)),
    )
    executor = compile_objective(
        ObjectiveDocument(id="effort", terms=(term,)),
        (command,),
        functions,
        task=task,
    )
    assert isinstance(executor, ObjectiveExecutor), executor
    loss = executor.evaluate({command.id: output}, trials, run_key=run_key, trial_keys=keys)
    mask = jnp.arange(STEPS) >= trials.epochs.starts[:, -1, None]
    expected = 2.3 * jnp.mean(jnp.sum(jnp.where(mask, jnp.sum(output**2, axis=-1), 0), axis=-1))
    assert int(loss.terms["effort"].covered) == len(keys)
    assert float(loss.loss) == pytest.approx(float(expected), rel=2e-6)
    # A plotted term must reduce to the score from the same rollout.
    trial = jax.tree.map(lambda batch: batch[0], trials)
    term = executor.trial_terms({command.id: output[0]}, trial, run_key, keys[0])["effort"]
    scored = executor.evaluate_trial({command.id: output[0]}, trial, run_key, keys[0])["effort"]
    assert term.values is not None
    assert jnp.sum(term.values[term.steps]) == pytest.approx(float(scored.value), rel=2e-6)
    np.testing.assert_array_equal(term.steps, mask[0])


@pytest.mark.parametrize("kind", ["simple", "stabilization"])
def test_reach_and_stabilization_sample_distributions(kind, functions, references):
    _, task = example(kind, functions)
    after_keys = jr.split(jr.key(25), 20_000)

    def document_positions(key):
        prepared, _ = task.init(TaskParameters(), key, key)
        return prepared.values["start"], prepared.values["target"]

    before = tuple(references[f"{kind}/distribution/{field}"] for field in ("start", "target"))
    after = jax.jit(jax.vmap(document_positions))(after_keys)
    for old_values, new_values in zip(before, after, strict=True):
        for axis in range(2):
            assert (
                _ks_statistic(np.asarray(old_values[:, axis]), np.asarray(new_values[:, axis]))
                < 0.025
            )
    if kind == "stabilization":
        np.testing.assert_array_equal(after[0], after[1])


def test_each_independent_problem_is_reported_and_a_bad_variable_marks_its_readers(functions):
    """Catches a compile that stops at a bad variable, so problems in later fields stay hidden until it is mended, or
    that marks fields which never read it; and catches a direction that cannot be an Angle variable."""
    types = dict(VALUE_TYPES)
    declared = (
        ("start", "Point", "[0 m, 0 m]"),
        ("reach", "Distance", "0.1 m"),
        ("direction", "Angle", "45°"),
        ("target", "Point", "start + polar(reach, direction)"),
        ("bad", "Distance", "true"),
        ("reads_bad", "Distance", "2 * bad"),
    )
    names = tuple(name(identifier, types[kind]) for identifier, kind, _ in declared)
    variables = tuple(
        Variable(id=identifier, name=identifier, type=types[kind], value=expression(text, names))
        for identifier, kind, text in declared
    )

    def signal(identifier, kind, text):
        cell = Cell(id="c", first_epoch="move", last_epoch="move", value=expression(text, names))
        return Signal(id=identifier, name=identifier, type=types[kind], cells=(cell,))

    document = TaskDocument(
        id="task", variables=variables,
        epochs=(Epoch(id="move", name="move", end=Length(length=expression("1 m"))),),
        signals=(signal("goal", "Point", "target"), signal("far", "Distance", "bad"), signal("wrong", "Point", "true")),
    )
    problems = compile_task(document, functions, model=PORTLESS)
    assert sorted(problem.path for problem in problems) == [
        ("epochs", "move", "end", "length"),
        ("signals", "far", "cells", "c", "value"),
        ("signals", "wrong", "cells", "c", "value"),
        ("variables", "bad", "value"),
        ("variables", "reads_bad", "value", "args", 1),
    ]
    mended = document.model_copy(update={
        "variables": tuple(item for item in variables if item.id not in ("bad", "reads_bad")),
        "epochs": (Epoch(id="move", name="move", end=Length(length=expression("10 st"))),),
        "signals": document.signals[:1],
    })
    assert isinstance(compile_task(mended, functions, model=PORTLESS), DocumentTask)


def _reaches(list_count):
    def literal(value, unit=None):
        return {"kind": "literal", "value": value, "unit": unit}

    def name(reference):
        return {"kind": "name", "reference": reference}

    def call(function, *args):
        return {"kind": "call", "function": function, "args": args}

    def name_scope(key):
        return ScopedValue(id=key, name=key, type=REAL, level=Level.TRIAL)

    return TaskDocument.model_validate({
        "id": "three-reaches",
        "variables": [
            {"id": "n", "name": "total", "type": {"base": "integer"}, "value": literal(3)},
            {
                "id": "angles", "name": "angles", "type": dict(VALUE_TYPES)["Angle"],
                "count": list_count,
                "value": {"kind": "draw", "family": "uniform", "args": [literal(0, "°"), literal(360, "°")]},
            },
            {
                "id": "targets", "name": "targets", "type": POINT, "count": list_count,
                "value": call("polar", literal(0.15, "m"), name("angles")),
            },
        ],
        "epochs": [
            {"id": key, "name": key, "end": {"kind": "length", "length": literal(steps, "st")}}
            for key, steps in (("fixate", 1), ("move", 2), ("hold", 1))
        ],
        "repeats": [{"id": "reaches", "first_epoch": "move", "last_epoch": "hold", "count": name("n")}],
        "signals": [{
            "id": "target", "name": "target", "type": POINT, "cells": [{
                "id": "reach-target", "first_epoch": "move", "last_epoch": "hold",
                "value": expression("targets[i]", (name_scope("targets"), name_scope("i"))),
            }],
        }],
    })


def test_three_reaches_draw_one_target_per_move_and_hold_and_score_every_move(functions):
    """Catches a repeat that copies the epochs but always emits the same item or scores only the last move."""
    task = compile_task(_reaches({"kind": "name", "reference": "n"}), functions, model=PORTLESS)
    assert isinstance(task, DocumentTask), task
    run_key, trial_key = jr.split(jr.key(0))
    trial = jax.jit(task.ahead)(TaskParameters(), run_key, trial_key)
    assert task.epochs == ("fixate", "move", "hold", "move", "hold", "move", "hold")
    np.testing.assert_array_equal(trial.epochs.starts, [0, 1, 3, 4, 6, 7, 9])
    np.testing.assert_array_equal(trial.epochs.ends, [1, 3, 4, 6, 7, 9, 10])
    targets = np.asarray(trial.variables["targets"])
    assert np.unique(targets, axis=0).shape[0] == 3
    np.testing.assert_allclose(trial.inputs["target"][1:], np.repeat(targets, 3, axis=0))

    objective = ObjectiveDocument.model_validate({
        "id": "score", "terms": [{
            "id": "distance", "window": {"spans": [{"kind": "epoch", "epoch": "move"}]}, "reduction": "sum",
            "measure_type": dict(VALUE_TYPES)["Distance"],
            "measure": {"kind": "call", "function": "norm", "args": [{"kind": "name", "reference": "target"}]},
        }],
    })
    executor = compile_objective(objective, task.interface.signals, functions, task=task)
    assert isinstance(executor, ObjectiveExecutor), executor
    term = executor.evaluate_trial({}, trial, run_key, trial_key)["distance"]
    assert term.covered
    np.testing.assert_allclose(term.value, 6 * 0.15)


def test_wrong_list_count_marks_the_cell_that_uses_the_repeat_index(functions):
    """Catches truncation, wrapping, or a missing Problem when the bracket and list disagree."""
    result = compile_task(_reaches({"kind": "literal", "value": 2}), functions, model=PORTLESS)
    assert not isinstance(result, DocumentTask)
    assert [(error.code, error.path) for error in result] == [
        ("list_count", ("signals", "target", "cells", "reach-target", "value"))
    ]



def test_until_signal_window_refuses_only_runtime_boundaries(functions):
    def task(window_epoch):
        return TaskDocument(
            id="window",
            variables=(),
            epochs=(
                Epoch(id="start", name="start", end=Length(length=expression("2 st"))),
                Epoch(id="reach", name="reach", end=Until(
                    condition=expression("true"), limit=TimeValue(value=4, unit="st"),
                )),
            ),
            signals=(Signal(
                id="gate", name="gate", type=BOOLEAN,
                cells=(Cell(id="always", first_epoch="start", last_epoch="reach", value=expression("true")),),
                window=Window(spans=(WindowEpoch(kind="epoch", epoch=window_epoch),)),
            ),),
        )

    supported = compile_task(task("start"), functions, model=PORTLESS)
    assert isinstance(supported, DocumentTask), supported
    key = jr.key(0)
    record = supported.ahead(TaskParameters(), key, key)
    np.testing.assert_array_equal(record.present["gate"], [True, True, False, False, False, False])

    refused = compile_task(task("reach"), functions, model=PORTLESS)
    assert isinstance(refused, tuple)
    (problem,) = refused
    assert problem.path == ("signals", "gate", "window")
    assert "only known after Until" in problem.reason
