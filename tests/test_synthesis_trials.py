"""A linear synthesis method reads the trials of its step's Task and Sets used in trials."""

from dataclasses import asdict, fields, replace
from typing import Annotated

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.application.composition import load_application
from feedbax.builtins.linear_synthesis import LqgSettings, lqg
from feedbax.builtins.synthesis import ConstantParametersSettings, constant_parameters
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import DatasetProductRef, FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, JaxOperation
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request, encode_request
from feedbax.contracts.request_specs import SynthesisRequestSpec
from feedbax.dataset import Dataset, Variable
from feedbax.examples import load_shipped_projects
from feedbax.execution.trial_execution import sample_trial
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host import light_jobs, light_worker
from feedbax.host.synthesis import PreparedSynthesis, synthesize_model
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.planner.project_plan import PlannedRun, RunKey, compile_project
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from feedbax.synthesis.linear_methods import ObserverGains, SampledTrials, linear_synthesis_method
from feedbax.synthesis.methods import SynthesisMethodRegistry, synthesis_method
from feedbax.tasks.document import TaskParameters

_STEP = RunKey("default", "synthesize-controller", "default")
_METHOD = "feedbax.test_zero_with_trials"
_SAMPLED: list[SampledTrials] = []


@linear_synthesis_method(
    settings=LqgSettings, gains=ObserverGains, numerical=JaxOperation(backend="cpu", floating_point_bits=64),
    trials=True,
)
def _zero_with_trials(problem, settings, *, trials):
    """Keep the sampled trials, and give gains that hold the command at zero."""
    sampled = trials.sample(48)
    if isinstance(sampled, tuple):
        return sampled
    _SAMPLED.append(sampled)
    shaped = lqg.__wrapped__(problem, settings)
    return ObserverGains(**{field.name: np.zeros_like(getattr(shaped, field.name)) for field in fields(ObserverGains)})


@pytest.fixture(scope="module")
def registry():
    methods = SynthesisMethodRegistry()
    methods.register_declaration(
        _zero_with_trials, callable_declaration(_zero_with_trials), key=_METHOD,
        source=DistributionSource("feedbax", "feedbax", "test"),
    )
    methods.seal()
    return replace(load_application().bundle, synthesis_methods=methods)


def _port(component, port):
    return {"owner": "component", "component": component, "port": port}


def _window(start, length):
    return {"spans": [{
        "kind": "interval",
        "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": f"{start} st"},
        "end": {"offset": f"{length} st"},
    }]}


def _add(value, window=None):
    return {"kind": "intervention", "operation": "add", "operands": {"value": value}} | (
        {"window": window} if window is not None else {}
    )


_PULSE = {"label": "Pulse", "differences": {"/interior/wires/drive/attachments": {"value": {
    "pulse": _add({"kind": "value", "value": "[0.5, -0.25]"}, _window(3, 4)),
}}}}
_OFFSET = {"label": "Offset", "differences": {"/interior/wires/sense/attachments": {"value": {
    "shift": _add({"kind": "value", "value": "[0.01, 0, 0, 0.02]"}, _window(10, 20)),
}}}}
_CURL = {"label": "Curl", "differences": {
    "/interior/components/curl": {"value": {
        "kind": "leaf", "label": "Curl", "type": "feedbax.CurlField", "fields": {"active": True},
    }},
    "/interior/wires/curl-input": {"value": {"source": _port("plant", "effector"), "target": _port("curl", "effector")}},
    "/interior/wires/drive/attachments": {"value": {"push": _add({"kind": "wire", "source": _port("curl", "force")})}},
}}


def _request(registry, entries) -> SynthesisRequestSpec:
    """The shipped controller's Synthesize step, its measurement shown as a Model output, with a Set in trials."""
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    model = raw["documents"]["point-mass-controller"]["payload"]
    model["ports"]["outputs"]["measurement"] = {"label": "Measurement", "type": {"shape": [4]}}
    interior = model["interior"]
    interior["components"]["sensor"] = {"kind": "leaf", "label": "Sensor", "type": "feedbax.Identity"}
    interior["wires"]["sense"] = {"source": _port("plant", "state"), "target": _port("sensor", "input")}
    interior["wires"]["sensed"] = {"source": _port("sensor", "output"), "target": _port("controller", "measurement")}
    interior["wires"]["show-measurement"] = {
        "source": _port("sensor", "output"), "target": {"owner": "outputs", "port": "measurement"},
    }
    raw["documents"]["bank"] = {"label": "Bank", "schema": "feedbax.set_document.v2", "payload": {"entries": entries}}
    step = raw["steps"]["synthesize-controller"]
    step["base"]["inline"]["method"] = _METHOD
    step["set_fields"] = {"bank": {"axis": {"set": "bank"}, "sampling": {"kind": "weighted"}}}
    plan = compile_project(
        Project.model_validate(raw), source_runs=(_STEP,), components=registry.components,
        functions=registry.expression_functions, python_tasks=registry.python_tasks,
        synthesis_methods=registry.synthesis_methods,
    )
    run = plan.row(_STEP)
    assert isinstance(run, PlannedRun) and not run.problems, run
    spec = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
    assert isinstance(spec, SynthesisRequestSpec)
    return spec


def test_sampled_responses_are_what_each_entry_adds_to_a_rollout_with_the_command_held_at_zero(registry, tmp_path):
    spec = _request(registry, {"pulse": _PULSE, "offset": _OFFSET})
    _SAMPLED.clear()
    with jax.enable_x64(True):
        synthesized = synthesize_model(spec, registry=registry, artifacts=ImmutableArtifactBlobProvider(tmp_path))
        assert isinstance(synthesized, PreparedSynthesis), synthesized
        (sampled,) = _SAMPLED
        documents = spec.trial_documents
        prepared = compile_trial_execution(
            documents.model, documents.task_source, registry.components, registry.expression_functions,
            python_tasks=registry.python_tasks, objective=documents.objective, input_bindings=documents.input_bindings,
        )
        assert isinstance(prepared, PreparedTrialExecution), prepared
        bank = sampled.variables["bank"]
        chosen = [int(np.flatnonzero(bank == entry)[0]) for entry in (1, 2)]

        def rollout(index, entry):
            pins = {name: jnp.asarray(values[index]) for name, values in sampled.variables.items()}
            pins["bank"] = jnp.asarray(entry)
            key = jax.random.key(index)
            trial = sample_trial(prepared.execution.task, TaskParameters(variables=pins), key, key)
            graph = synthesized.model
            inputs = {port: trial.inputs[signal] for port, signal in prepared.execution.input_bindings}
            reset = prepared.execution.reset.prepare(
                graph, trial.inits, key=key, inputs=inputs, input_series=True, reset_values=trial.variables,
            )
            outputs, *_ = graph.rollout_with_trace_and_history(
                inputs, reset.state, key=key, n_steps=prepared.execution.task.n_steps, trace=(),
                cycle_init=reset.cycle_init,
            )
            assert not np.any(np.asarray(outputs["command"]))
            return np.concatenate(
                [np.asarray(outputs[name]) for name in ("position", "velocity")], axis=-1,
            ), np.asarray(outputs["measurement"])

        for index, entry in zip(chosen, (1, 2), strict=True):
            (states, measurements), (nominal_states, nominal_measurements) = rollout(index, entry), rollout(index, 0)
            scale = np.max(np.abs(measurements - nominal_measurements))
            assert scale > 1e-3
            np.testing.assert_allclose(sampled.states[index, :-1], states - nominal_states, rtol=0, atol=1e-9 * scale)
            np.testing.assert_allclose(
                sampled.measurements[index], measurements - nominal_measurements, rtol=0, atol=1e-9 * scale,
            )
        np.testing.assert_allclose(sampled.reference, sampled.variables["goal"], rtol=0, atol=1e-12)
        untouched = bank == 0
        assert untouched.any()
        np.testing.assert_allclose(sampled.states[untouched], 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(sampled.measurements[untouched], 0, rtol=0, atol=1e-12)


def test_a_curl_entry_is_refused_on_that_entry(registry, tmp_path):
    spec = _request(registry, {"pulse": _PULSE, "curl": _CURL})
    with jax.enable_x64(True):
        refused = synthesize_model(spec, registry=registry, artifacts=ImmutableArtifactBlobProvider(tmp_path))
    assert isinstance(refused, tuple)
    (problem,) = refused
    assert problem.path == ("set_fields", "bank", "entries", "curl")


_MOMENTS_SCHEMA = "feedbax.test.moments.v1"
_MOMENTS = DatasetPort(
    schema_ids=(_MOMENTS_SCHEMA,), coordinates={"step": FieldDescriptor(dims=("step",), label="Step", dtype="int")},
    variables={"energy": FieldDescriptor(dims=("step",), label="Energy", dtype="float")},
)


class _MomentSettings(StrictModel):
    scale: float = 1.0


def _moments(scale):
    return Dataset.from_arrays(
        {"energy": Variable(scale * np.arange(4.0), ("step",))},
        coords={"step": Variable(np.arange(4), ("step",))}, schema_id=_MOMENTS_SCHEMA,
    )


@synthesis_method(
    settings=ConstantParametersSettings, numerical=JaxOperation(backend="cpu", floating_point_bits=64),
    outputs={"diagnostic": _MOMENTS},
)
def _with_diagnostic(problem, settings):
    return replace(constant_parameters(problem, settings), datasets={"diagnostic": _moments(1.0)})


@operation(settings=_MomentSettings, label="Moments")
def _measured_moments(
    source: Annotated[Dataset, DatasetInputPort(label="Source", **_MOMENTS.model_dump())], params: _MomentSettings,
) -> Annotated[Dataset, DatasetOutput("moments", _MOMENTS, label="Moments")]:
    return Dataset.from_arrays(
        {"energy": Variable(params.scale * np.asarray(source.data("energy")), ("step",))},
        coords={"step": Variable(np.asarray(source.data("step")), ("step",))}, schema_id=_MOMENTS_SCHEMA,
    )


@linear_synthesis_method(
    settings=LqgSettings, gains=ObserverGains, numerical=JaxOperation(backend="cpu", floating_point_bits=64),
    inputs={"moments": _MOMENTS}, outputs={"echo": _MOMENTS},
)
def _echo_moments(problem, settings, *, datasets):
    """Return the LQG controller and, as its own dataset, the moments it read."""
    return lqg.__wrapped__(problem, settings), {"echo": datasets["moments"]}


def test_a_synthesize_step_reads_an_upstream_analyze_dataset_its_method_declares(tmp_path, monkeypatch):
    source = DistributionSource("feedbax", "feedbax", "test")
    bundle = new_application_registry_bundle()
    bundle.operations.register_declaration(
        _measured_moments, callable_declaration(_measured_moments), key="feedbax.test_moments", source=source,
    )
    bundle.synthesis_methods.register_declaration(
        _with_diagnostic, callable_declaration(_with_diagnostic), key="feedbax.test_with_diagnostic", source=source,
    )
    bundle.synthesis_methods.register_declaration(
        _echo_moments, callable_declaration(_echo_moments), key="feedbax.test_echo_moments", source=source,
    )
    bundle.seal()
    monkeypatch.setattr(light_worker, "operation_application", lambda: bundle)
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["moments-analysis"] = {"label": "Moments", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": {"source": {"kind": "dataset"}},
        "operations": {"moments": {
            "label": "Moments", "operation": "feedbax.test_moments", "params": {"scale": 2.5},
            "inputs": {"source": {"input": "source"}},
        }},
    }}
    raw["steps"]["source"] = {"label": "Source", "kind": "synthesize", "base": {"inline": {
        "model": {"document": "point-mass"}, "task": {"document": "simple-reaches-task"},
        "objective": {"document": "simple-reaches-objective"}, "method": "feedbax.test_with_diagnostic",
    }}}
    raw["steps"]["measure"] = {
        "label": "Measure", "kind": "analyze", "base": {"document": "moments-analysis"},
        "inputs": {"source": {"step": "source", "product": "diagnostic"}},
    }
    step = raw["steps"]["synthesize-controller"]
    step["base"]["inline"]["method"] = "feedbax.test_echo_moments"
    step["inputs"] = {"moments": {"step": "measure", "element": "moments", "product": "moments"}}
    plan = compile_project(
        Project.model_validate(raw), components=bundle.components, functions=bundle.expression_functions,
        python_tasks=bundle.python_tasks, synthesis_methods=bundle.synthesis_methods, operations=bundle.operations,
    )
    assert not [problem for problem in plan.diagnostics if problem.step in {"source", "measure", "synthesize-controller"}]
    run = plan.row(_STEP)
    assert isinstance(run, PlannedRun) and not run.problems, run
    store = ImmutableArtifactBlobProvider(tmp_path / "store")

    def stored(request_id):
        decoded = decode_request(plan.requests[request_id], plan.documents.__getitem__)
        return decoded, store_request(store, encode_request(decoded.spec, decoded.inputs))

    def compute(request_id, bindings, origins):
        decoded, request = stored(request_id)
        role, provider = light_jobs.validate_light_request(decoded, registry=bundle)
        with jax.enable_x64(True):
            products = light_worker._compute_products(store, decoded, bindings, request_id, role, provider)
        published = light_jobs.publish_light_success(
            light_jobs.LightDelivery(
                project_id="test", manifest_root=store.root, request=request,
                declaration=light_jobs.AdmittedDeclaration.of(provider),
            ).model_dump(mode="json"),
            request_id, request_id, origins, products, provider=asdict(provider.source),
        )
        return products, published

    def bound(request_id, producer, published):
        _, bindings = SuccessView(store).bind(stored(request_id)[1], origins={
            producer: ContentObjectRef.model_validate(published),
        })
        return bindings

    source = plan.row(RunKey("default", "source", "default")).request_id
    _, diagnostic = compute(source, {}, {})
    (element,) = (element for key, element in plan.elements.items() if key.run.step == "measure")
    _, measured = compute(element.request_id, bound(element.request_id, source, diagnostic), {source: diagnostic})
    products, _ = compute(
        run.request_id, bound(run.request_id, element.request_id, measured), {element.request_id: measured},
    )
    assert set(products) == {"model", "echo"}
    (echo,) = products["echo"]
    echoed = DatasetProductRef(content=echo.content, descriptor_sha256=echo.descriptor["descriptor_sha256"])
    with open_stored_dataset(store, echoed) as dataset:
        np.testing.assert_allclose(np.asarray(dataset.data("energy")), 2.5 * np.arange(4.0), rtol=1e-12)
