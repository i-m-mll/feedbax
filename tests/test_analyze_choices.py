"""The settings of an Analyze operation offer the bound dataset's fields and values by their authored names."""

from typing import Annotated

import pytest

from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry
from feedbax.contracts.analysis_document import AnalysisDocument
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.contracts.project import Project
from feedbax.dataset import Dataset
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.plugins.declarations import DistributionSource
from feedbax.web.services.analyze_choices import setting_choices
from tests.test_evaluate_condition_coordinates import BEARING, DISTANCE, DRAW, LOAD, _project
from tests.test_project_analyze_plan import _operations
from tests.test_trial_gain import _managed_project


def _choices(raw):
    analysis = raw["documents"]["speed-analysis"]["payload"]
    speed = {"dataset": {"element": "speed", "product": "speed"}}
    analysis["operations"] |= {
        "summary": {"label": "Summary", "operation": "feedbax.summarize", "params": {}, "inputs": speed},
        "change": {"label": "Change", "operation": "feedbax.difference", "params": {}, "inputs": speed},
    }
    operations = _operations()
    plan = compile_project(Project.model_validate(raw), operations=operations)
    row = plan.row(RunKey("default", "analyze", "default"))
    definitions = {definition.key: definition for definition in operations.definitions()}
    return setting_choices(AnalysisDocument.model_validate(analysis), definitions, row, [])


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
    assert [(value.value, value.label) for value in _values(baseline, LOAD).values] == [("quiet", "Quiet"), ("shift", "Shifted")]
    assert [(value.value, value.label) for value in _values(baseline, BEARING).values] == [(-1, "Leftward"), (1, "Rightward")]
    assert [value.value for value in _values(baseline, DISTANCE).values] == [0.25, 0.75]
    assert all("m" in value.label for value in _values(baseline, DISTANCE).values)
    trials = _values(baseline, "trial").values
    assert len(trials) == 8 and all(value.label != value.value for value in trials)

    raw = _project()
    raw["documents"]["loads"]["payload"]["entries"]["quiet"]["label"] = "Calm"
    assert [value.label for value in _values(_choices(raw)["change"]["baseline"], LOAD).values] == ["Calm", "Shifted"]


def test_a_drawn_coordinate_offers_its_values_only_at_run():
    raw = _project()
    raw["steps"]["rollout"].pop("set_fields")
    raw["steps"]["rollout"]["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["validation_trials"] = {}
    task["variables"]["draw"] = {"label": "Draw", "type": {"base": "real"}, "value": "U(1, 10)"}
    values = _values(_choices(raw)["change"]["baseline"], DRAW)
    assert (values.kind, values.numeric) == ("at_run", True)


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
    plan = compile_project(Project.model_validate(raw), operations=operations)
    assert not plan.diagnostics, plan.diagnostics
    row = plan.row(RunKey("default", "comparison", "default"))
    definitions = {definition.key: definition for definition in operations.definitions()}
    baseline = setting_choices(AnalysisDocument.model_validate(analysis), definitions, row, [])["change"]["baseline"]
    assert [choice.value for choice in _values(baseline, "trial").values] == [
        f"reach-{member}-{bearing}--load={load}"
        for member in range(12) for bearing in ("left", "right") for load in ("quiet", "shift")
    ]


class _Settings(StrictModel):
    pass


def test_an_operation_with_an_unlabelled_output_field_is_refused():
    def unnamed(
        data: Annotated[Dataset, DatasetInputPort(label="Data", schema_ids=("tests.data",))], params: _Settings,
    ) -> Annotated[Dataset, DatasetOutput("result", DatasetPort(
        schema_ids=("tests.result",), variables={"value": FieldDescriptor(dims=())},
    ), label="Result")]:
        return data

    with pytest.raises(TypeError, match="labels"):
        OperationRegistry().register_declaration(
            unnamed, OperationDeclaration(settings_model=_Settings), key="tests.unnamed",
            source=DistributionSource("tests", "tests", "0"),
        )


def test_a_model_signal_setting_offers_the_signals_plan_lists_for_the_element():
    raw = _managed_project()
    operations = _operations()
    row = compile_project(Project.model_validate(raw), operations=operations).row(RunKey("default", "analyze", "default"))
    definitions = {definition.key: definition for definition in operations.definitions()}
    analysis = AnalysisDocument.model_validate(raw["documents"]["analysis"]["payload"])
    hold = setting_choices(analysis, definitions, row, [])["gain"]["hold"]
    assert hold.kind == "model_signals"
    assert [(choice.value, choice.label) for choice in hold.choices] == list(row.model_selector_choices["gain"]["hold"])
