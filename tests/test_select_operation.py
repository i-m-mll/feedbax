"""A dataset restriction keeps its schema and the aligned fields a reader needs."""

from copy import deepcopy
from typing import Annotated

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import OperationParametersInvalid
from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry, Restriction
from feedbax.builtins.dynamics_operations import HiddenStatePCAParameters, hidden_state_pca
from feedbax.builtins.select_operation import SelectParameters
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import diagnostic_refusal
from feedbax.contracts.refusal import NoSuchOutput
from feedbax.contracts.rollout import STATES_SCHEMA
from feedbax.contracts.rollout_dataset import rollout_coordinates
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.dataset import dataset_member
from feedbax.host.operation_runtime import run_operation
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.plugins.declarations import DistributionSource
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.environment_project import rollout_project
from tests.support.host import ended, token
from tests.support.saved_project import save_project
from tests.support.managed_dynamics_operations import dynamics_project
from tests.support.application_registry import application_registries, new_application_registry_bundle


@pytest.fixture(scope="module")
def registry():
    return new_application_registry_bundle()


def _execute(registry, tmp_path, dataset, *, dimension, selection):
    operation = registry.operations.resolve("feedbax.select")
    (selected,) = run_operation(
        operation, SelectParameters(dimension=dimension, selection=selection), {}, {"dataset": dataset},
        registry=registry, artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    return selected


@pytest.mark.parametrize(("selection", "expected"), [
    ({"kind": "position", "from": 1, "to": 3}, [1, 2]),
    ({"kind": "range", "coordinate": "distance", "minimum": 1.0, "maximum": 2.0}, [1, 3]),
    ({"kind": "values", "coordinate": "trial", "values": ["d", "a"]}, [0, 3]),
])
def test_select_keeps_aligned_fields_in_input_order(registry, tmp_path, selection, expected):
    """A reordering or stale coordinate would misattribute one trial's measurement."""
    measurements = np.arange(8).reshape(2, 4)
    states = Dataset.from_arrays({
        "velocity": Variable(measurements, ("replicate", "trial"), units="m/s", label="Velocity"),
    }, coords={
        "trial": Variable(np.asarray(["a", "b", "c", "d"]), ("trial",), label="Trial"),
        "distance": Variable(np.asarray([3.0, 1.0, 7.0, 2.0]), ("trial",), units="m", label="Distance"),
        "replicate": Variable(np.asarray(["first", "second"]), ("replicate",), label="Replica"),
        "calibration": Variable(np.asarray([["L", "L", "R", "R"], ["X", "X", "Y", "Y"]]), ("replicate", "trial")),
    }, schema_id="test.rollout.v1", attrs={"evidence": "example"})
    result = _execute(registry, tmp_path, states, dimension="trial", selection=selection)
    for name, field in (states.descriptor.variables | states.descriptor.coords).items():
        expected_data = states.data(name)
        if "trial" in field.dims:
            expected_data = np.take(expected_data, expected, axis=field.dims.index("trial"))
        np.testing.assert_array_equal(result.data(name), expected_data)
    assert result.descriptor.schema_id == states.descriptor.schema_id
    assert result.descriptor.attrs == states.descriptor.attrs
    assert result.descriptor.coords["distance"] == states.descriptor.coords["distance"]


def test_pca_of_the_selection_excludes_the_reset_sample(registry, tmp_path):
    """The large reset values would change the basis if the PCA still received them."""
    state = "/v1/model/state/controller/hidden"
    values = np.asarray([[[[99, 40], [1, 0], [2, 0]], [[99, 40], [3, 0], [4, 0]]]], dtype=np.float32)
    dataset = Dataset.from_arrays({
        state: Variable(values, ("condition", "trial", "state_time", "hidden"), units="1"),
    }, coords={
        "condition": Variable(np.asarray(["condition"]), ("condition",)),
        "trial": Variable(np.asarray(["left", "right"]), ("trial",)),
        "state_time": Variable.from_field(np.asarray([0.0, 0.1, 0.2]), rollout_coordinates(None)["state_time"], ("state_time",)),
        "hidden": Variable(np.arange(2), ("hidden",)),
    }, schema_id=STATES_SCHEMA)
    subset = _execute(registry, tmp_path, dataset, dimension="state_time", selection={"kind": "position", "from": 1})
    result = hidden_state_pca(subset, HiddenStatePCAParameters(state=state, n_components=1))
    np.testing.assert_allclose(result.data("mean"), [2.5, 0])
    np.testing.assert_array_equal(result.data("state_time"), [0.1, 0.2])
    assert result.descriptor.attrs["sample_count"] == 4


def test_unknown_numeric_coordinate_reports_an_empty_selection_at_runtime(registry, tmp_path):
    """A range whose values are unavailable to Plan still reports one settings Problem."""
    source = Dataset.from_arrays({"signal": Variable(np.arange(2), ("time",))}, coords={
        "time": Variable(np.asarray([2.0, 3.0]), ("time",), label="Time"),
    }, schema_id="test.runtime.v1")
    with pytest.raises(OperationParametersInvalid) as error:
        _execute(registry, tmp_path, source, dimension="time", selection={
            "kind": "range", "coordinate": "time", "maximum": 1,
        })
    assert [failure.loc for failure in error.value.failures] == [("selection",)]


def test_a_values_selection_refuses_a_missing_member_even_when_others_match(registry, tmp_path):
    source = Dataset.from_arrays({"signal": Variable(np.arange(2), ("time",))}, coords={
        "time": Variable(np.asarray([2.0, 3.0]), ("time",), label="Time"),
    }, schema_id="test.runtime.v1")
    with pytest.raises(OperationParametersInvalid) as error:
        _execute(registry, tmp_path, source, dimension="time", selection={
            "kind": "values", "coordinate": "time", "values": [3.0, 9.0],
        })
    assert [failure.loc for failure in error.value.failures] == [("selection", "values", "values")]


def test_a_range_refuses_text_even_when_the_saved_field_does_not_declare_a_dtype(registry, tmp_path):
    source = Dataset.from_arrays({"signal": Variable(np.arange(2), ("trial",))}, coords={
        "trial": Variable(np.asarray(["first", "second"]), ("trial",), label="Trial"),
    }, schema_id="test.runtime.v1")
    with pytest.raises(OperationParametersInvalid) as error:
        _execute(registry, tmp_path, source, dimension="trial", selection={
            "kind": "range", "coordinate": "trial", "maximum": 1,
        })
    assert [failure.loc for failure in error.value.failures] == [("selection", "range", "coordinate")]


class _NoSettings(StrictModel):
    pass


def _wrong_coordinate(
    dataset: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Input", schema_ids=("test.runtime.v1",))],
    params: _NoSettings,
) -> Annotated[Dataset, DatasetOutput("dataset", DatasetPort(
    schema_ids=("test.runtime.v1",),
    variables={"signal": FieldDescriptor(dims=("trial",), dtype="int", label="Signal")},
    coordinates={"trial": FieldDescriptor(dims=("trial",), dtype="int", label="Trial")},
), label="Output")]:
    return dataset


def test_the_worker_rejects_a_real_array_in_an_output_declared_integer(registry, tmp_path):
    source = Dataset.from_arrays({"signal": Variable(np.arange(2), ("trial",))}, coords={
        "trial": Variable(np.asarray([1.5, 2.5]), ("trial",), label="Trial"),
    }, schema_id="test.runtime.v1")
    operations = OperationRegistry()
    operations.register_declaration(
        _wrong_coordinate, OperationDeclaration(settings_model=_NoSettings, label="Wrong coordinate"),
        key="test.wrong", source=DistributionSource("test", "test", "1"),
    )
    with pytest.raises(ValueError, match="Dataset field 'trial' requires dtype 'int', got 'float'"):
        run_operation(
            operations.resolve("test.wrong"), _NoSettings(), {}, {"dataset": source},
            registry=registry, artifacts=ImmutableArtifactBlobProvider(tmp_path),
        )


def _operation(selection, operation="feedbax.select"):
    return {
        "label": "Choose trials", "operation": operation,
        "inputs": {"dataset": {"input": "states"}},
        "params": {"dimension": "trial", "selection": selection},
    }


def _fixture(operation):
    raw = dynamics_project()
    analysis = raw["documents"]["dynamics-analysis"]["payload"]
    analysis["inputs"] = {"states": {"kind": "dataset"}}
    analysis["operations"] = {"slice": operation}
    analysis["views"] = {}
    raw["steps"]["analyze"]["inputs"] = {"states": {"step": "rollout"}}
    return raw


@pytest.mark.parametrize("keep_outputs", [{}, {"/v1/model/state/": False, "/v1/model/output/": True}])
def test_planned_selection_keeps_schema_and_restricts_known_trial_labels(registry, keep_outputs):
    raw = _fixture(_operation({"kind": "position", "from": 1}))
    raw["steps"]["rollout"]["keep_outputs"] = keep_outputs
    plan = compile_project(Project.model_validate(raw), registry)
    assert not plan.diagnostics, plan.diagnostics
    input_port = plan.row(RunKey("default", "rollout", "default")).dataset_port
    element = plan.elements[ElementKey(RunKey("default", "analyze", "default"), "slice")]
    selected = element.datasets["dataset"]
    assert selected.schema_ids == input_port.schema_ids == (STATES_SCHEMA,)
    assert selected.variables.keys() <= input_port.variables.keys()
    assert selected.coordinates["trial"].inline_values == input_port.coordinates["trial"].inline_values[1:]
    remaining, = selected.coordinates["trial"].inline_values
    assert selected.value_labels["trial"] == {remaining: input_port.value_labels["trial"][remaining]}


def test_known_empty_selection_has_one_plan_problem(registry):
    raw = _fixture(_operation({"kind": "position", "from": 3}))
    plan = compile_project(Project.model_validate(raw), registry)
    problem, = plan.diagnostics
    assert problem.path == "payload.operations.slice.params.selection"
    assert "no members" in problem.detail


def _layer(y, mark="line", group=("member", "trial")):
    return {"data": ["traces"], "layout": {"panel": {"row": 1, "col": 1}}, "layers": {"trace": {
        "role": "traces", "panel": "panel", "mark": mark, "group": list(group),
        "encode": {"x": "transition_end" if mark == "line" else "trial", "y": y},
    }}}


def test_a_reader_of_a_selection_names_only_what_its_job_opens(registry):
    """[issue:ff5803d]: a figure over a select of an Evaluate's runs that names a field the select does not open is
    refused at its input, directly or through a second select; one that names a field it opens compiles, and the
    select's job opens it. Caught: a figure that compiles and then fails in its job for want of the field."""
    raw = _fixture(_operation({"kind": "position", "from": 1}))
    raw["steps"]["second-rollout"] = deepcopy(raw["steps"]["rollout"]) | {"label": "Second rollout"}
    raw["steps"]["analyze"]["inputs"]["states"] = [{"step": "rollout"}, {"step": "second-rollout"}]
    analysis = raw["documents"]["dynamics-analysis"]["payload"]
    analysis["operations"]["again"] = _operation({"kind": "position", "from": 0}) | {
        "label": "Again", "inputs": {"dataset": {"element": "slice", "product": "dataset"}},
    }
    target = {"variable": "/v1/task/output/target_pos", "select": {"xy": {"index": 0}}}
    analysis["views"] = {
        name: {"label": name, "inputs": {"traces": {"element": element, "product": "dataset"}}, "figure": figure}
        for name, element, figure in (
            ("target", "slice", _layer(target)),
            ("target-again", "again", _layer(target)),
            ("total", "slice", _layer("objective/total", mark="points", group=("member",))),
        )
    }
    plan = compile_project(Project.model_validate(raw), registry)
    row = RunKey("default", "analyze", "default")
    refused = {
        problem.element: diagnostic_refusal(problem, declaration="project.json") for problem in plan.diagnostics
    }
    assert refused.keys() == {"target", "target-again"}, plan.diagnostics
    for name, producer in (("target", "slice"), ("target-again", "again")):
        refusal = refused[name]
        assert isinstance(refusal, NoSuchOutput) and refusal.at.path == f"payload.views.{name}.inputs.traces"
        assert refusal.producer == plan.elements[ElementKey(row, producer)].request_id
    selection = plan.elements[ElementKey(row, "slice")]
    assert "objective/total" in selection.datasets["dataset"].variables
    assert "/v1/task/output/target_pos" not in selection.datasets["dataset"].variables
    assert all(binding.items == ("summary",) for binding in selection.inputs["dataset"])
    assert plan.elements[ElementKey(row, "total")].kind == "render"


_ANY = DatasetInputPort(kind="dataset", label="Dataset", schema_ids="any", replicates="all")
_FIXED = DatasetPort(schema_ids=("test.output.v1",))


def _fixed(dataset: Annotated[Dataset, _ANY], params: SelectParameters) -> Annotated[Dataset, DatasetOutput(
    "dataset", _FIXED, label="Fixed",
)]:
    return dataset


def _rename(inputs, params):
    source = inputs["dataset"]
    old, field = next(iter(source.variables.items()))
    return source.model_copy(update={"variables": {key: value for key, value in source.variables.items() if key != old}
                                     | {"renamed": field}})


def _broken(dataset: Annotated[Dataset, _ANY], params: SelectParameters) -> Annotated[Dataset, DatasetOutput(
    "dataset", Restriction(), label="Restricted", carries="dataset", resolve=_rename,
)]:
    raise AssertionError("A defective resolver must prevent the operation running")


def test_restricted_output_waives_variable_selection_but_cannot_rename_a_field():
    declarations = OperationRegistry()
    args = {"key": "test.restrict", "source": DistributionSource("test", "test", "1")}
    declaration = OperationDeclaration(settings_model=SelectParameters, label="Restrict")
    with pytest.raises(TypeError, match="must declare a selected variable"):
        declarations.register_declaration(_fixed, declaration, **args)
    declarations.register_declaration(_broken, declaration, **args)
    raw = _fixture(_operation({"kind": "position", "from": 1}, operation="test.restrict"))
    plan = compile_project(Project.model_validate(raw), application_registries(operations=declarations))
    problem, = plan.diagnostics
    assert problem.path == "payload.operations.slice"
    assert "restricted output must preserve its input schema and fields" in problem.detail
    assert not any(key.name == "slice" for key in plan.elements)


def test_select_publishes_a_host_receipt_for_the_input_schema(inline_host, tmp_path, registry):
    """A successful restriction must become a saved product with the rollout's real schema."""
    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["fixed_steps"] = 3
    task["epochs"]["move"]["end"]["length"] = "3 st"
    slice_step = _operation({"kind": "position", "from": 1})
    slice_step["params"]["dimension"] = "state_time"
    raw["steps"]["subset"] = {
        "kind": "analyze", "label": "After reset",
        "base": {"inline": {
            "inputs": {"states": {"kind": "dataset"}}, "operations": {"slice": slice_step},
        }},
        "inputs": {"states": {"step": "rollout"}},
    }
    folders = ProjectFolderService(tmp_path, registry)
    save_project(folders.root / "select", Project.model_validate(raw))
    settled = folders.read_plan("select", revision=None)
    jobs = JobService(inline_host, registry)
    for name in ("rollout", "subset"):
        key = RunKey("default", name, "default")
        (item,) = jobs.admit_plan(folders, settled, run_keys=(key,), token=token(name)).items
        assert item.disposition == "admitted", item
        job = ended(inline_host, item.job_id)
        assert job["state"] == "succeeded", job["outcome"]
    store = ImmutableArtifactBlobProvider(settled.store_path)
    receipt = SuccessView(store).read_attempt(item.job_id).receipt
    (product,) = receipt.products["dataset"]
    with open_stored_dataset(store, dataset_member(product)) as result:
        assert result.descriptor.schema_id == STATES_SCHEMA
        np.testing.assert_allclose(result.data("state_time"), [0.01, 0.02, 0.03])
