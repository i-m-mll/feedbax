"""The settings of an Analyze operation offer the bound dataset's fields and values by their authored names."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Annotated

import pytest
from fastapi.testclient import TestClient
from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry
from feedbax.contracts.analysis_document import AnalysisDocument, OperationElement, StepInput
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.model_address import ModelAddress, WireElement
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.contracts.project import Project
from feedbax.dataset import Dataset
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.plugins.declarations import DistributionSource
from feedbax.web.app import create_app
from feedbax.web.services.analyze_authoring import _states_port
from feedbax.web.services.analyze_choices import setting_choices
from feedbax.web.services.value_lists import ValueLists
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.saved_project import save_project
from tests.support.evaluate_condition_coordinates import BEARING, DISTANCE, DRAW, LOAD, _project
from tests.support.project_analyze_plan import _operations
from tests.support.trial_gain import DRIVE, MODULATION, RESPONSE, managed_project
from tests.support.application_registry import application_registries, installed_component_registry


_NO_MODELS = ModelRegistryPorts(installed_component_registry())


def _choices(raw):
    analysis = raw["documents"]["speed-analysis"]["payload"]
    speed = {"dataset": {"element": "speed", "product": "speed"}}
    analysis["operations"] |= {
        "summary": {"label": "Summary", "operation": "feedbax.summarize", "params": {}, "inputs": speed},
        "change": {"label": "Change", "operation": "feedbax.difference", "params": {}, "inputs": speed},
    }
    operations = _operations()
    plan = compile_project(Project.model_validate(raw), application_registries(operations=operations))
    row = plan.row(RunKey("default", "analyze", "default"))
    return _setting_choices(analysis, operations, row)


def _setting_choices(analysis, operations, row):
    return setting_choices(AnalysisDocument.model_validate(analysis), operations, row, [], _NO_MODELS, ValueLists())


def _named(setting):
    return {choice.value: choice.label for choice in setting.choices}


def _values(setting, coordinate):
    (found,) = (choice for choice in setting.coordinates if choice.value == coordinate)
    return found.values


def test_choices_follow_the_wired_element_and_name_trial_coordinates_before_a_run():
    raw = _project()
    choices = _choices(raw)
    assert _named(choices["summary"]["variable"]) == {"speed": "Speed"}
    assert {DISTANCE: "Reach distance", BEARING: "Bearing", LOAD: "Load bank"}.items() <= _named(choices["summary"]["by"]).items()
    assert {"trial": "Trial", "state_time": "Time"}.items() <= _named(choices["summary"]["over"]).items()
    baseline = choices["change"]["baseline"]
    assert [(value.value, value.label) for value in _values(baseline, LOAD).stated] == [("quiet", "Quiet"), ("shift", "Shifted")]
    assert [(value.value, value.label) for value in _values(baseline, BEARING).stated] == [(-1, "Leftward"), (1, "Rightward")]
    assert [value.value for value in _values(baseline, DISTANCE).stated] == [0.25, 0.75]
    assert all("m" in value.label for value in _values(baseline, DISTANCE).stated)
    trials = _values(baseline, "trial").stated
    assert len(trials) == 8 and all(value.label != value.value for value in trials)

    raw = _project()
    raw["documents"]["loads"]["payload"]["entries"]["quiet"]["label"] = "Calm"
    assert [value.label for value in _values(_choices(raw)["change"]["baseline"], LOAD).stated] == ["Calm", "Shifted"]


def test_a_drawn_coordinate_offers_its_values_only_at_run():
    raw = _project()
    raw["steps"]["rollout"].pop("set_fields")
    raw["steps"]["rollout"]["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["validation_trials"] = {}
    task["variables"]["draw"] = {"label": "Draw", "type": {"base": "real"}, "value": "U(1, 10)"}
    values = _values(_choices(raw)["change"]["baseline"], DRAW)
    assert (values.kind, values.dtype) == ("at_run", "real")


def test_saved_states_add_what_plan_does_not_declare_without_renaming_what_it_does():
    key = RunKey("default", "analyze", "default")
    plan = compile_project(Project.model_validate(_project()), application_registries(operations=_operations()))
    row = plan.row(key)
    planned = row.dataset_inputs["states"]
    position = next(iter(planned.variables))
    extra = FieldDescriptor(dims=("trial",), label="Saved only")
    descriptor = SimpleNamespace(
        schema_id=planned.schema_ids[0],
        variables={position: planned.variables[position].model_copy(update={"label": "Saved name"}), "extra": extra},
        coords={
            "condition": planned.coordinates["condition"].model_copy(update={"inline_values": ("saved",)}),
            "extra_coordinate": extra,
        },
    )
    result = SimpleNamespace(
        job_id="saved", receipt="receipt", outputs=("summary", position, "extra"),
        open=lambda names: nullcontext(SimpleNamespace(descriptor=descriptor)),
    )
    service = SimpleNamespace(jobs=SimpleNamespace(read_listed_evaluation_result=lambda **_: result))
    view = SimpleNamespace(
        settled=SimpleNamespace(project_id="p", store_path=None, plan=plan),
        evaluations=SimpleNamespace(standings={binding.producer: SimpleNamespace(success=SimpleNamespace(
            job_id=result.job_id, successful_receipt=result.receipt, evaluation_detail=lambda: None,
        )) for binding in row.inputs["states"]}),
    )

    offered = _states_port(service, view, row, key, True).port
    assert offered.variables == planned.variables | {"extra": extra}
    assert offered.coordinates["condition"].inline_values == ("saved",)
    assert offered.coordinates["extra_coordinate"] == extra

    unplanned = _states_port(service, view, replace(row, dataset_inputs={}), key, True).port
    assert (unplanned.variables, unplanned.coordinates) == (descriptor.variables, descriptor.coords)


def test_select_offers_distinct_coordinate_choices_for_each_arm_and_dimension(tmp_path):
    raw = _project()
    analysis = raw["documents"]["speed-analysis"]["payload"]
    analysis["operations"]["restrict"] = {
        "label": "Choose samples", "operation": "feedbax.select", "inputs": {"dataset": {"input": "states"}},
        "params": {"dimension": "trial", "selection": {"kind": "position", "from": 1}},
    }
    operations = _operations()
    key = RunKey("default", "analyze", "default")
    project = Project.model_validate(raw)
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / "choices", project)
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        response = client.post("/api/projects/choices/op/readAnalyzeAuthoring", json={
            "revision": folders.read("choices").revision,
            "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
    assert response.status_code == 200, response.text
    reply = response.json()
    offered = reply["choices"]["restrict"]

    ranges = offered["selection.range.coordinate"]
    assert ranges["setting"] == "dimension"
    assert {"state_time", "trial"} <= ranges["by_value"].keys()
    trial_names = {choice["value"] for choice in ranges["by_value"]["trial"]["choices"]}
    assert DISTANCE not in trial_names  # This field also has a condition dimension.
    assert "trial" not in trial_names
    assert ranges["by_value"]["state_time"]["choices"] == [{"value": "state_time", "label": "Time"}]

    choices = offered["selection.values.coordinate"]["by_value"]
    (trials,) = (choice for choice in choices["trial"]["coordinates"] if choice["value"] == "trial")
    assert len(trials["values"]["stated"]) == 8
    assert {choice["value"] for choice in choices["state_time"]["coordinates"]} == {"state_time"}

    selection = {"kind": "range", "coordinate": "state_time", "minimum": 0.0}
    analysis["operations"]["restrict"]["params"]["selection"] = selection
    analysis["operations"]["restrict"]["params"]["dimension"] = "state_time"
    valid = compile_project(Project.model_validate(raw), application_registries(operations=operations))
    assert valid.row(key).requests("restrict")
    analysis["operations"]["restrict"]["params"]["dimension"] = "trial"
    invalid = compile_project(Project.model_validate(raw), application_registries(operations=operations))
    assert [p.path for p in invalid.diagnostics if p.element == "restrict"] == [
        "payload.operations.restrict.params.selection.range.coordinate",
    ]
    analysis["operations"]["restrict"]["params"]["dimension"] = "missing dimension"
    absent = compile_project(Project.model_validate(raw), application_registries(operations=operations))
    assert [p.path for p in absent.diagnostics if p.element == "restrict"] == ["payload.operations.restrict.params.dimension"]


def test_stacked_operation_outputs_offer_trials_in_cohort_order():
    raw = _project()
    documents, steps = raw["documents"], raw["steps"]
    reach = documents["simple-reaches-task"]["payload"]["validation_trials"]["reach"]
    reach["over"]["length"] = "linspace(0.25 m, 0.75 m, 12)"
    steps["rollout-copy"] = steps["rollout"] | {"label": "Second rollout"}
    steps["analyze-copy"] = steps["analyze"] | {
        "label": "Second analysis", "inputs": {"states": {"step": "rollout-copy"}},
    }
    analysis = {
        "inputs": {"speeds": {"kind": "dataset"}},
        "operations": {"change": {
            "label": "Change", "operation": "feedbax.difference",
            "params": {"variable": "speed", "baseline": {"coordinate": "trial", "value": "reach-0-left--load=quiet"}},
            "inputs": {"dataset": {"input": "speeds"}},
        }},
    }
    steps["comparison"] = {
        "label": "Comparison", "kind": "analyze", "base": {"inline": analysis},
        "inputs": {"speeds": [
            {"step": source, "element": "speed", "product": "speed"}
            for source in ("analyze", "analyze-copy")
        ]},
    }
    operations = _operations()
    plan = compile_project(Project.model_validate(raw), application_registries(operations=operations))
    assert not plan.diagnostics, plan.diagnostics
    row = plan.row(RunKey("default", "comparison", "default"))
    baseline = _setting_choices(analysis, operations, row)["change"]["baseline"]
    assert [choice.value for choice in _values(baseline, "trial").stated] == [
        f"reach-{member}-{bearing}--load={load}"
        for member in range(12) for bearing in ("left", "right") for load in ("quiet", "shift")
    ]


class _Settings(StrictModel):
    pass


def test_an_operation_with_an_unlabelled_output_field_is_refused():
    def unnamed(
        data: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Data", schema_ids=("tests.data",))], params: _Settings,
    ) -> Annotated[Dataset, DatasetOutput("result", DatasetPort(
        schema_ids=("tests.result",), variables={"value": FieldDescriptor(dims=(), dtype="float")},
    ), label="Result")]:
        return data

    with pytest.raises(TypeError, match="labels"):
        OperationRegistry().register_declaration(
            unnamed, OperationDeclaration(settings_model=_Settings), key="tests.unnamed",
            source=DistributionSource("tests", "tests", "0"),
        )


@pytest.mark.parametrize(("dtype", "resolved_dtypes", "reason"), [
    (None, frozenset(), "output fields need dtypes"),
    ("int", frozenset({"position"}), "resolved dtypes need untyped declared output fields"),
])
def test_registration_refuses_missing_or_conflicting_output_dtypes(dtype, resolved_dtypes, reason):
    port = DatasetPort(schema_ids=("tests.result",), coordinates={
        "position": FieldDescriptor(dims=("position",), dtype=dtype, label="Position"),
    })

    def declare(
        data: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Data", schema_ids=("tests.data",))], params: _Settings,
    ) -> Annotated[Dataset, DatasetOutput(
        "result", port, label="Result", resolve=lambda _inputs, _params: port, resolved_dtypes=resolved_dtypes,
    )]:
        return data

    with pytest.raises(TypeError, match=rf"{reason}.*position"):
        OperationRegistry().register_declaration(
            declare, OperationDeclaration(settings_model=_Settings), key="tests.position",
            source=DistributionSource("tests", "tests", "0"),
        )


def test_blank_linearizations_offer_authored_signals_and_only_openable_wires(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    raw = managed_project()
    analysis = raw["documents"]["analysis"]["payload"]
    operations = analysis["operations"]
    complete = deepcopy(operations["gain"]["params"])
    operations["gain"]["params"] = {}
    for name, action in (("trajectory", "linearize"), ("roots", "linearize_fixed_points")):
        operations[name] = deepcopy(operations["gain"]) | {"operation": f"feedbax.{action}", "label": name}
    key = RunKey("default", "analyze", "default")
    project = Project.model_validate(raw)
    assert not compile_project(project, application_registries()).row(key).elements
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / "choices", project)
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        response = client.post("/api/projects/choices/op/readAnalyzeAuthoring", json={
            "revision": folders.read("choices").revision,
            "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
    assert response.status_code == 200, response.text
    choices = response.json()["choices"]

    def labels(operation, setting, address):
        value = address.model_dump(mode="json") if isinstance(address, ModelAddress) else address
        return [choice["label"] for choice in choices[operation][setting]["choices"] if choice["value"] == value]

    command = ModelAddress(composites=(), element=WireElement(kind="wire", id="command"))
    boundary = ModelAddress(composites=(), element=WireElement(kind="wire", id="response"))
    for operation in ("gain", "trajectory", "roots"):
        assert labels(operation, "inputs", DRIVE) == ["Force"]
        assert labels(operation, "outputs", RESPONSE) == ["Response"]
        assert choices[operation]["openings"]["kind"] == "model_wires"
        assert labels(operation, "openings", command) == ["Inputs · Force → Command · Operand 1"]
        assert not labels(operation, "openings", boundary)
    for operation in ("gain", "trajectory"):
        assert labels(operation, "hold", MODULATION) == ["Signal dependent disturbance · Output"]
        assert labels(operation, "outputs", "objective") == ["Objective"]
    assert "hold" not in choices["roots"]
    assert not labels("roots", "outputs", "objective")

    operations["trajectory"]["params"] = complete | {"openings": [command.model_dump(mode="json")]}
    operations["gain"]["params"] = complete | {"openings": [boundary.model_dump(mode="json")]}
    plan = compile_project(Project.model_validate(raw), application_registries())
    assert plan.row(key).requests("trajectory")
    assert not plan.row(key).requests("gain")
    assert [problem.path for problem in plan.diagnostics if problem.element == "gain"] == [
        "payload.operations.gain.params.openings.0",
    ]


class _CommandSettings(StrictModel):
    command: str


def test_a_chosen_model_output_meets_a_port_that_declares_its_element_axis():
    """The test bank reads a Model output by name; a field with a second element axis is not a command vector."""
    import numpy as np

    from feedbax.analysis.operation_inputs import verify_dataset
    from feedbax.contracts.operation import chosen_axis
    from feedbax.dataset import Variable
    from feedbax.web.services.analyze_choices import _port_choices

    command, matrix = "/v1/model/output/command", "/v1/model/output/gain"
    expected = DatasetInputPort(kind="dataset", label="Trials", schema_ids=("tests.data",), selected_variables={
        "command": FieldDescriptor(dims=("trial", "transition", chosen_axis(0))),
    })

    def respond(
        data: Annotated[Dataset, expected], params: _CommandSettings,
    ) -> Annotated[Dataset, DatasetOutput("result", DatasetPort(schema_ids=("tests.result",)), label="Result")]:
        return data

    registry = OperationRegistry()
    registry.register_declaration(
        respond, OperationDeclaration(settings_model=_CommandSettings), key="tests.respond",
        source=DistributionSource("tests", "tests", "0"),
    )
    dataset = Dataset.from_arrays({
        command: Variable(np.zeros((3, 4, 2)), ("trial", "transition", f"{command}:axis0")),
        matrix: Variable(np.zeros((3, 4, 2, 2)), ("trial", "transition", f"{matrix}:axis0", f"{matrix}:axis1")),
    }, schema_id="tests.data")
    assert verify_dataset(dataset, expected, _CommandSettings(command=command)) == ()
    with pytest.raises(ValueError):
        verify_dataset(dataset, expected, _CommandSettings(command=matrix))

    registered = registry.resolve("tests.respond").value
    port = DatasetPort(schema_ids=("tests.data",), variables={
        name: field.model_copy(update={"label": name}) for name, field in dataset.descriptor.variables.items()
    })
    assert _named(_port_choices(
        registered, expected, port, StepInput(input="states"),
        OperationElement(operation="tests.respond", label="Respond", inputs={}), [], _NO_MODELS, ValueLists(),
    )["command"]) == {command: command}


def test_fit_offers_the_numeric_variables_and_coordinates_that_share_its_dimension_of_points():
    raw = _project()
    analysis = raw["documents"]["speed-analysis"]["payload"]
    analysis["operations"]["fit"] = {
        "label": "Fit", "operation": "feedbax.fit", "params": {"y": "speed", "over": "trial"},
        "inputs": {"dataset": {"element": "speed", "product": "speed"}},
    }
    operations = _operations()
    plan = compile_project(Project.model_validate(raw), application_registries(operations=operations))
    offered = _setting_choices(analysis, operations, plan.row(RunKey("default", "analyze", "default")))["fit"]["x"]
    assert offered.setting == "over"
    labels = {over: {choice.value: choice.label for choice in found.choices} for over, found in offered.by_value.items()}
    assert {found.kind for found in offered.by_value.values()} == {"field"}
    assert labels["state_time"] == {"speed": "Speed", "state_time": "Time"}
    assert labels["trial"] == {"speed": "Speed", DISTANCE: "Reach distance", BEARING: "Bearing"}
