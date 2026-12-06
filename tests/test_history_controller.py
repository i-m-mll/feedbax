"""The History Controller: lowering, synthesis binding, and rollouts of synthesized gains."""

from copy import deepcopy
from dataclasses import replace

import jax
import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.builtins.linear_synthesis import LqgSettings, lqg
from feedbax.compiler.model_templates import instantiate_model_template
from feedbax.contracts.base import StrictModel
from feedbax.contracts.model_address import ModelAddress, OutputBoundaryEnd, PortElement
from feedbax.contracts.operation import JaxOperation
from feedbax.contracts.project import Project, RootDocument
from feedbax.contracts.request_specs import SynthesisRequestSpec
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.training import lower_stored_trial_documents
from feedbax.examples import load_shipped_projects
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.model_checkpoint import SemanticModelSlot
from feedbax.host.synthesis import PreparedSynthesis, synthesize_model
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.model_tree import MODEL_CHECKPOINT_STORE
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from feedbax.synthesis.linear_methods import HistoryGains, ObserverGains, linear_synthesis_method
from feedbax.synthesis.methods import SynthesisMethodRegistry
from feedbax.tasks.document import TaskParameters
from tests.test_project_parsimony import _verify_parsimony

_STEPS = 60
_HISTORY_METHOD = "feedbax.test_history_from_lqg"


class _FromLqgSettings(StrictModel):
    future: float = 0.0
    """Scale of random entries written where a step's gain reads later measurements."""
    present: float = 0.0
    """Scale of random entries written where a step's gain reads its own measurement."""


def history_from_observer(gains: ObserverGains, steps: int) -> HistoryGains:
    """The Linear Controller's commands as a map on the measurement history.

    The estimate before step t has read measurements up to t - 1, so each
    command's own-step entry is zero.
    """
    A, B, H, L, K = (np.asarray(value) for value in (gains.A, gains.B, gains.H, gains.L, gains.K))
    states, commands, measurements = A.shape[0], K.shape[-2], H.shape[-2]
    P = np.zeros((steps, commands, states))
    F = np.zeros((steps, commands, steps, measurements))
    transition = np.eye(states)
    responses = np.zeros((steps, states, measurements))
    for t in range(steps):
        P[t] = -K[t] @ transition
        F[t] = np.moveaxis(-K[t] @ responses, 0, 1)
        closed = A - L[t] @ H - B @ K[t]
        transition = closed @ transition
        responses = closed @ responses
        responses[t] = L[t]
    return HistoryGains(F, P, gains.X, gains.Y, gains.x0)


@linear_synthesis_method(
    settings=_FromLqgSettings, gains=HistoryGains, numerical=JaxOperation(backend="cpu", floating_point_bits=64),
)
def _history_from_lqg(problem, settings):
    observer = lqg.__wrapped__(problem, LqgSettings())
    if isinstance(observer, tuple):
        return observer
    gains = history_from_observer(observer, problem.steps)
    later = np.triu(np.ones((problem.steps, problem.steps)), k=1)[:, None, :, None]
    present = np.eye(problem.steps)[:, None, :, None]
    noise = np.random.default_rng(3).normal(0, 1, gains.F.shape)
    return replace(gains, F=gains.F + (settings.future * later + settings.present * present) * noise)


@pytest.fixture(scope="module")
def registry():
    bundle = load_application().bundle
    methods = SynthesisMethodRegistry()
    for key in ("feedbax.lqg", _HISTORY_METHOD):
        function = lqg if key == "feedbax.lqg" else _history_from_lqg
        methods.register_declaration(
            function, callable_declaration(function), key=key, source=DistributionSource("feedbax", "feedbax", "test"),
        )
    methods.seal()
    return replace(bundle, synthesis_methods=methods)


def _history_model(linear, components):
    """The shipped reaching Model with its Linear Controller replaced by a History Controller."""
    controller = instantiate_model_template("feedbax.HistoryController", components, .01)
    interior = linear.interior
    wires = {key: wire for key, wire in interior.wires.items() if key != "estimate"}
    ports = linear.ports.model_copy(update={
        "outputs": tuple(port for port in linear.ports.outputs if port.id != "estimate"),
    })
    return linear.model_copy(update={"ports": ports, "interior": interior.model_copy(update={
        "components": {**interior.components, "controller": controller}, "wires": wires,
    })})


def _end(component, port):
    return {"owner": "component", "component": component, "port": port}


def _with_noise(model):
    """Add sensory and motor noise, so that the observer reads its measurements."""
    model = deepcopy(model)
    components, wires = model["interior"]["components"], model["interior"]["wires"]
    for name, sd, size, source, target in (
        ("sensory", .005, 4, _end("plant", "state"), _end("controller", "measurement")),
        ("motor", .5, 2, _end("controller", "command"), _end("plant", "force")),
    ):
        components[f"{name}-noise"] = {
            "kind": "leaf", "label": f"{name} noise", "type": "feedbax.RandomSample", "fields": {"sd": sd, "shape": [size]},
        }
        components[f"{name}-sum"] = {"kind": "leaf", "label": f"{name} sum", "type": "feedbax.Sum"}
        wires[f"{name}-signal"] = {"source": source, "target": _end(f"{name}-sum", "in_0")}
        wires[f"{name}-sample"] = {"source": _end(f"{name}-noise", "output"), "target": _end(f"{name}-sum", "in_1")}
        wires[f"{name}-noisy"] = {"source": _end(f"{name}-sum", "output"), "target": target}
    del wires["sense"], wires["drive"]
    return model


def _documents(components):
    documents = load_shipped_projects()["point-mass-reaching"].documents
    linear = lower_stored_trial_documents({
        "model": _with_noise(documents["point-mass-controller"].payload),
        "task": documents["controller-reaches-task"].payload,
        "objective": documents["controller-reaches-objective"].payload,
    })
    return linear, linear.model_copy(update={"model": _history_model(linear.model, components)})


def _synthesized_commands(documents, method, settings, registry, tmp_path):
    """Synthesize, store and restore the product as Evaluate loads it, then roll out the Task's trials."""
    artifacts = ImmutableArtifactBlobProvider(tmp_path / "artifacts")
    transaction = tmp_path / method / str(settings)
    spec = SynthesisRequestSpec(trial_documents=documents, method=method, settings=settings)
    synthesized = synthesize_model(spec, registry=registry, artifacts=artifacts)
    assert isinstance(synthesized, PreparedSynthesis), synthesized
    published = synthesized.writer.publish(
        transaction, (synthesized.model,), templates=(synthesized.template,), replica_ids=("0",),
    )
    slot = SemanticModelSlot.open_store(
        ImmutableArtifactBlobProvider(transaction / MODEL_CHECKPOINT_STORE), published.tree, published.encoding,
        components=registry.components,
    )
    model = slot.restore(synthesized.template)
    prepared = compile_trial_execution(
        documents.model, documents.task_source, registry.components, registry.expression_functions,
        python_tasks=registry.python_tasks, objective=documents.objective, input_bindings=documents.input_bindings,
    )
    assert isinstance(prepared, PreparedTrialExecution), prepared
    key = jax.random.key(5)
    trials, keys = prepared.execution.sample_trials(TaskParameters(), run_key=key, update_key=key, count=3)
    outputs, _ = prepared.execution.rollout_batch(model, trials, keys)
    command = ModelAddress(composites=(), element=PortElement(kind="port", end=OutputBoundaryEnd(owner="outputs", port="command")))
    return np.asarray(outputs[command.to_text()])


def test_history_gains_from_an_observer_solution_reproduce_the_linear_controller(registry, tmp_path):
    linear, history = _documents(registry.components)
    with jax.enable_x64(True):
        expected = _synthesized_commands(linear, "feedbax.lqg", {}, registry, tmp_path)
        commands = _synthesized_commands(history, _HISTORY_METHOD, {}, registry, tmp_path)
    assert commands.shape == expected.shape == (3, _STEPS, 2)
    assert np.max(np.abs(expected)) > 1
    np.testing.assert_allclose(commands, expected, rtol=1e-9, atol=1e-9 * np.max(np.abs(expected)))


def test_a_command_reads_its_own_step_measurement_and_no_later_one(registry, tmp_path):
    _, history = _documents(registry.components)
    with jax.enable_x64(True):
        causal = _synthesized_commands(history, _HISTORY_METHOD, {}, registry, tmp_path)
        acausal = _synthesized_commands(history, _HISTORY_METHOD, {"future": 50.0}, registry, tmp_path)
        current = _synthesized_commands(history, _HISTORY_METHOD, {"present": 1.0}, registry, tmp_path)
    scale = np.max(np.abs(causal))
    np.testing.assert_allclose(acausal, causal, rtol=1e-12, atol=1e-12 * scale)
    assert np.max(np.abs(current - causal)) > 1e-3 * scale


def test_a_model_with_a_history_controller_has_a_parsimonious_file(registry, tmp_path):
    _, history = _documents(registry.components)
    stored = StoredModelDocument.from_lowered(history.model, registry.components)
    payload = stored.model_dump(mode="json", by_alias=True, exclude_unset=True)
    document = RootDocument(schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, label="History Controller", payload=payload)
    _verify_parsimony(tmp_path, Project(documents={"fixture": document}))
