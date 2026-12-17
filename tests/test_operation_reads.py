"""What an operation's declaration says it reads: the dimensions it reads across, the fields it reads for those wanted
of it, its outputs and the roles its settings give its inputs."""

from collections.abc import Mapping
from typing import Annotated

import numpy as np
import pytest

from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry, Resolved
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross
from feedbax.contracts.request_identity import decode_request
from feedbax.dataset import Dataset, Variable
from feedbax.host.light_jobs import validate_light_requirements
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.plugins.declarations import DistributionSource
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.documents import editing
from tests.support.project_analyze_plan import _project

_SOURCE = DistributionSource("tests", "tests", "0")
_KEY = RunKey("default", "analyze", "default")
_SPEED = DatasetPort(
    schema_ids=("tests.speed",),
    variables={
        "speed": FieldDescriptor(dims=("replicate", "condition", "trial", "time"), dtype="float"),
        "effort": FieldDescriptor(dims=("replicate", "condition", "trial", "time"), dtype="float"),
    },
    coordinates={
        "condition": FieldDescriptor(dims=("condition",), dtype="text"),
        "phase": FieldDescriptor(dims=("condition",), dtype="text"),
        "time": FieldDescriptor(dims=("time",), dtype="float"),
    },
)


class _Names(StrictModel):
    names: tuple[str, ...]


class _Variable(StrictModel):
    variable: str


_COUNT = DatasetPort(
    schema_ids=("tests.count.v1",),
    variables={"count": FieldDescriptor(dims=(), dtype="int", units="1", label="Count")},
)
_SCALED = DatasetPort(
    schema_ids=("tests.scaled.v1",), variables={"value": FieldDescriptor(dims=(), dtype="float", label="Value")},
)


def _count(
    datasets: Annotated[
        Mapping[str, Dataset], DatasetInputPort(kind="dataset", label="Datasets", schema_ids="any", family=True, reads_across=ReadsAcross()),
    ],
    params: _Names,
) -> Annotated[Dataset, DatasetOutput("count", _COUNT, label="Count")]:
    return Dataset.from_arrays(
        {"count": Variable(np.asarray(len(datasets)), (), units="1")}, schema_id="tests.count.v1",
    )


def _scaled(
    dataset: Annotated[Dataset, DatasetInputPort(
        kind="dataset",
        label="Dataset", schema_ids="any", selected_variables={"variable": FieldDescriptor(dims=(), dtype="float")},
        reads_across=ReadsAcross(settings=("variable",)),
    )],
    params: _Variable,
) -> Annotated[
    Mapping[str, Dataset], DatasetOutput("once", _SCALED, label="Once"), DatasetOutput("twice", _SCALED, label="Twice"),
]:
    value = np.asarray(dataset.data(params.variable), dtype=float)
    return {
        name: Dataset.from_arrays({"value": Variable(factor * value, ())}, schema_id="tests.scaled.v1")
        for name, factor in (("once", 1.0), ("twice", 2.0))
    }


def _opaque(
    dataset: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Responses", schema_ids=("tests.speed",))],
    params: _Names,
) -> Annotated[Dataset, DatasetOutput("count", _COUNT, label="Count")]:
    raise AssertionError("Only declared.")


class _Renamed(StrictModel):
    variable: str
    name: str
    misnamed: bool = False


def _renamed_port(inputs: Mapping[str, DatasetPort], params) -> DatasetPort:
    source = inputs["dataset"]
    field = source.variables[params.variable]
    return DatasetPort(schema_ids=("tests.renamed.v1",), variables={
        params.name: FieldDescriptor(dims=field.dims, dtype="float", label=params.name),
    }, element_sizes={dim: size for dim, size in source.element_sizes.items() if dim in field.dims})


def _renamed(
    dataset: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Dataset", schema_ids="any", reads_across=ReadsAcross())],
    params: _Renamed,
) -> Annotated[Dataset, DatasetOutput(
    "renamed", Resolved("tests.renamed.v1"), label="Renamed", carries="dataset", resolve=_renamed_port,
)]:
    name = params.variable if params.misnamed else params.name
    field = _renamed_port({"dataset": DatasetPort(schema_ids=("tests.x",), variables={
        params.variable: dataset.descriptor.variables[params.variable],
    })}, params).variables[params.name]
    return Dataset.from_arrays(
        {name: Variable.from_field(np.asarray(dataset.data(params.variable)), field, field.dims)},
        schema_id="tests.renamed.v1",
    )


def _bundle():
    bundle = new_application_registry_bundle()
    for function, settings, key, roles in (
        (_count, _Names, "tests.count", {"datasets": lambda params: params.names}),
        (_scaled, _Variable, "tests.scaled", {}),
        (_opaque, _Names, "tests.opaque", {}),
        (_renamed, _Renamed, "tests.renamed", {}),
    ):
        bundle.operations.register_declaration(
            function, OperationDeclaration(settings_model=settings, input_roles=roles), key=key, source=_SOURCE,
        )
    bundle.seal()
    return bundle


def _operation(key: str, bundle=None):
    return (bundle or application_registries()).operations.resolve(key).value


def _params(key: str, **settings):
    return _operation(key).parameter_model.model_validate(settings)


@pytest.mark.parametrize(("key", "settings", "across"), [
    ("feedbax.summarize", {"variable": "speed", "over": ["trial"], "ddof": 1}, {"trial"}),
    ("feedbax.summarize", {"variable": "speed", "over": ["replicate", "trial"], "ddof": 1}, {"replicate", "trial"}),
    ("feedbax.peak", {"variable": "speed", "over": "time"}, {"time"}),
    ("feedbax.difference", {"variable": "speed", "baseline": {"coordinate": "phase", "value": "go"}}, {"condition"}),
    ("feedbax.select", {"dimension": "trial", "selection": {"kind": "position", "from": 1}}, {"trial"}),
])
def test_a_general_operation_reads_across_what_its_settings_name(key, settings, across):
    assert _operation(key).reads_across("dataset", _params(key, **settings), _SPEED) == across


def test_a_function_written_for_fixed_data_reads_across_all_but_the_replicates_it_is_fed():
    operation = _operation("tests.opaque", _bundle())
    assert operation.reads_across("dataset", _Names(names=()), _SPEED) == _SPEED.dimensions - {"replicate"}


def test_an_operation_reads_the_fields_named_and_those_wanted_through_it():
    select = _operation("feedbax.select")
    params = _params("feedbax.select", dimension="condition", selection={
        "kind": "values", "coordinate": "phase", "values": ["go"],
    })
    (read,) = select.fields_read(params, {"dataset": _SPEED}, {"dataset": {"speed"}}).values()
    assert read is not None and "speed" in read and "phase" in read and "effort" not in read
    assert select.fields_read(params, {"dataset": _SPEED}, {"dataset": None}) == {"dataset": None}
    assert select.fields_read(params, {"dataset": _SPEED}, {}) == {"dataset": frozenset({"phase"})}

    summarize = _operation("feedbax.summarize")
    params = _params("feedbax.summarize", variable="speed", over=["trial"], ddof=1)
    (read,) = summarize.fields_read(params, {"dataset": _SPEED}, {"summary": {"mean", "time"}}).values()
    assert read == {"speed", "time"}
    opaque = _operation("tests.opaque", _bundle())
    assert opaque.fields_read(_Names(names=()), {"dataset": _SPEED}, {"count": None}) == {"dataset": None}


def test_an_operation_with_several_outputs_is_planned_whole_and_run_for_each(tmp_path):
    project = _project()
    with editing(project, "velocity-analysis") as analysis:
        analysis["operations"]["scaled"] = {
            "label": "Scaled", "operation": "tests.scaled", "params": {"variable": "mean"},
            "inputs": {"dataset": {"element": "summarize", "product": "summary"}},
        }
    bundle = _bundle()
    plan = compile_project(project, application_registries(operations=bundle.operations))
    assert not plan.diagnostics
    element = plan.elements[ElementKey(_KEY, "scaled")]
    assert set(element.outputs) == {"once", "twice"}

    request = decode_request(plan.requests[element.request_id], plan.documents.__getitem__)
    assert validate_light_requirements(request, _operation("tests.scaled", bundle).definition) == ("once", "twice")
    data = Dataset.from_arrays({"mean": Variable(np.asarray(3.0), ())}, schema_id="tests.mean")
    outputs = run_operation(
        bundle.operations.resolve("tests.scaled"), _Variable(variable="mean"), {}, {"dataset": data},
        registry=bundle, artifacts=ImmutableArtifactBlobProvider(tmp_path),
    )
    assert {name: output.data("value").item() for name, output in outputs.items()} == {"once": 3.0, "twice": 6.0}

    with pytest.raises(TypeError, match="several outputs"):
        OperationRegistry().register_declaration(
            _one_of_two, OperationDeclaration(settings_model=_Variable), key="tests.one_of_two", source=_SOURCE,
        )


def _one_of_two(
    dataset: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Dataset", schema_ids=("tests.speed",))], params: _Variable,
) -> Annotated[Dataset, DatasetOutput("once", _SCALED, label="Once"), DatasetOutput("twice", _SCALED, label="Twice")]:
    raise AssertionError("Refused at registration.")


def test_a_family_input_takes_one_role_per_name_its_settings_give(tmp_path):
    project = _project()
    with editing(project, "velocity-analysis") as analysis:
        analysis["operations"]["count"] = {
            "label": "Count", "operation": "tests.count", "params": {"names": ["left", "right"]},
            "inputs": {
                "left": {"element": "summarize", "product": "summary"},
                "right": {"element": "align", "product": "velocity"},
            },
        }
    bundle = _bundle()
    plan = compile_project(project, application_registries(operations=bundle.operations))
    assert not plan.diagnostics
    element = plan.elements[ElementKey(_KEY, "count")]
    request = decode_request(plan.requests[element.request_id], plan.documents.__getitem__)
    assert set(request.inputs) == {"left", "right"}
    with editing(project, "velocity-analysis") as analysis:
        analysis["operations"]["count"]["params"]["names"] = ["left"]
    plan = compile_project(project, application_registries(operations=bundle.operations))
    assert [problem.path for problem in plan.diagnostics if problem.element == "count"] == ["payload.operations.count.inputs.right"]

    operation = bundle.operations.resolve("tests.count")
    data = Dataset.from_arrays({"x": Variable(np.zeros(2), ("trial",))}, schema_id="tests.x")
    (counted,) = run_operation(
        operation, _Names(names=("left", "right", "middle")), {}, {"left": data, "right": data, "middle": data},
        registry=bundle, artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    assert counted.data("count").item() == 3


def test_a_resolved_output_takes_its_fields_from_its_resolver_and_the_run_is_held_to_them(tmp_path):
    """Caught: an output whose variables its settings name is refused at registration or Plan, or a run that makes
    other fields than its resolved port is accepted."""
    bundle = _bundle()
    operation = bundle.operations.resolve("tests.renamed")
    assert operation.value.definition.outputs["renamed"].fields == "resolved"
    params = _Renamed(variable="speed", name="pace")
    resolved = operation.value.resolve_output({"dataset": _SPEED}, params)
    assert set(resolved.variables) == {"pace"} and resolved.schema_ids == ("tests.renamed.v1",)

    data = Dataset.from_arrays({"speed": Variable(np.arange(3.0), ("trial",))}, schema_id="tests.x")
    def run(params):
        (renamed,) = run_operation(
            operation, params, {}, {"dataset": data}, registry=bundle, artifacts=ImmutableArtifactBlobProvider(tmp_path),
        ).values()
        return renamed

    np.testing.assert_array_equal(run(params).data("pace"), [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="pace"):
        run(params.model_copy(update={"misnamed": True}))


def test_an_output_keeps_the_sizes_of_the_dimensions_its_operation_does_not_read_across():
    """Caught: a formula after a Select cannot be typed at Plan because the Select's output loses the size of xy, or a
    Select along xy keeps the size it changed."""
    port = DatasetPort(
        schema_ids=("tests.velocity",),
        variables={"velocity": FieldDescriptor(dims=("trial", "xy"), dtype="float")},
        coordinates={"xy": FieldDescriptor(dims=("xy",), dtype="text")},
        element_sizes={"xy": 2},
    )
    select = _operation("feedbax.select")
    along = {"kind": "position", "from": 1}
    assert select.resolve_output({"dataset": port}, _params("feedbax.select", dimension="trial", selection=along)).element_sizes == {"xy": 2}
    assert select.resolve_output({"dataset": port}, _params("feedbax.select", dimension="xy", selection=along)).element_sizes == {}
