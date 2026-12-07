"""Condition metadata from an authored cohort stays usable by Analyze."""

import re
from typing import Annotated

import jax
import numpy as np
import pytest
from fastapi.testclient import TestClient

from feedbax.analysis.operation_inputs import SampledTask
from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.effective_success import BoundMember
from feedbax.contracts.figure_document import FigureBindingError, StoredFigureDocument
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, JaxOperation, ModelPort, TaskPort
from feedbax.contracts.project import Project
from feedbax.contracts.project_sweep import SweepCoordinate, SweepInputMember
from feedbax.contracts.receipt_validity import CheckConditions, ValidityCheckDelivery
from feedbax.contracts.rollout_dataset import listed_set_entry_key, listed_set_family_key
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.dataset import Dataset, Variable
from feedbax.dataset_sweep import stack_dataset_members
from feedbax.execution.trial_execution import TrialExecution
from feedbax.host.light_jobs import dataset_member
from feedbax.host.check_worker import _check_light
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evaluation_trial_records import read_trial_clock, read_trial_layout, read_trial_record
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.plot.dataset_figure import render
from feedbax.plugins.declarations import DistributionSource
from feedbax.runtime.graph import Graph
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.checked_runs import whole_train_runs
from tests.support.environment_project import rollout_project
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_project_analyze_plan import _operations
from tests.support.trial_replay import trial_rows


@pytest.fixture
def host(inline_host):
    return inline_host


DISTANCE = "/v1/task/variable/distance"
BEARING = "/v1/task/variable/bearing"
HELD_OUT = "/v1/task/variable/held_out"
LOAD = "/v1/task/variable/load"
DRAW = "/v1/task/variable/draw"
_COHORT_VALUES = {
    DISTANCE: (0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75),
    BEARING: (-1, -1, 1, 1, -1, -1, 1, 1),
    HELD_OUT: (False, False, True, True, False, False, True, True),
    LOAD: ("quiet", "shift", "quiet", "shift", "quiet", "shift", "quiet", "shift"),
}


def _project():
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["fixed_steps"] = 3
    task["epochs"]["move"]["end"]["length"] = "3 st"
    task["variables"].update({
        "distance": {"label": "Reach distance", "type": {"base": "real", "dimensions": {"length": 1}}, "value": "1 m"},
        "bearing": {"label": "Bearing", "type": {"base": "integer"}, "value": 0},
        "held_out": {"label": "Held out", "type": {"base": "boolean"}, "value": False},
    })
    task["validation_trials"] = {
        "reach": {
            "label": "Reach",
            "over": {
                "length": "linspace(0.25 m, 0.75 m, 2)",
                "side": {"left": {"value": -1, "label": "Leftward"}, "right": {"value": 1, "label": "Rightward"}},
            },
            "variables": {
                "start": "[0, 0]", "target": "[side * length, 0]",
                "distance": "length", "bearing": "side", "held_out": "side > 0",
            },
        },
    }
    raw["documents"]["loads"] = {
        "label": "Load bank", "schema": SET_DOCUMENT_SCHEMA_ID,
        "payload": {"entries": {"quiet": {"label": "Quiet"}, "shift": {"label": "Shifted"}}},
    }
    raw["steps"]["rollout"]["set_fields"] = {
        "load": {"axis": {"set": "loads"}, "sampling": {"kind": "listed"}},
    }
    analysis = raw["steps"].pop("analysis-0")
    analysis["base"]["inline"]["views"] = {
        "speeds": {
            "label": "Reach speeds",
            "inputs": {"speed": {"element": "speed", "product": "speed"}},
            "figure": {
                "data": ["speed"],
                "layout": {"reach": {"row": 1, "col": 1}},
                "layers": {"samples": {
                    "role": "speed", "panel": "reach", "mark": "points", "group": [BEARING],
                    "style": {"label": "{" + BEARING + "}"},
                    "encode": {
                        "x": DISTANCE,
                        "y": {"variable": "speed", "select": {"state_time": {"index": 1}}},
                    },
                }},
            },
        },
    }
    raw["documents"]["speed-analysis"] = {
        "label": "Reach analysis", "schema": ANALYSIS_SCHEMA, "payload": analysis["base"]["inline"],
    }
    raw["steps"]["analyze"] = analysis | {"base": {"document": "speed-analysis"}}
    return raw


def _with_report(raw):
    raw["documents"]["trials-report"] = {
        "label": "Trials report", "schema": "feedbax.report_document.v1",
        "payload": {"title": "Trials", "blocks": [{"figure": "peaks"}]},
    }
    raw["steps"]["report"] = {
        "kind": "report", "label": "Report", "base": {"document": "trials-report"},
        "inputs": {"peaks": {"step": "analyze", "element": "speeds", "product": "figure"}},
    }
    return raw


def test_analyze_can_plan_a_figure_grouped_by_an_authored_trial_variable():
    """A figure can bind the authored variables even when it reads an operation's product."""
    plan = compile_project(Project.model_validate(_project()), operations=_operations())
    assert not plan.diagnostics, plan.diagnostics
    rollout = plan.row(RunKey("default", "rollout", "default"))
    analysis = plan.row(RunKey("default", "analyze", "default"))
    assert not rollout.problems and not analysis.problems
    for port in (rollout.dataset_port, analysis.dataset_outputs["speed"]["speed"]):
        assert {name: (port.coordinates[name].dims, port.coordinates[name].dtype) for name in (
            DISTANCE, BEARING, HELD_OUT, LOAD,
        )} == {
            DISTANCE: (("condition", "trial"), "float"),
            BEARING: (("condition", "trial"), "int"),
            HELD_OUT: (("condition", "trial"), "bool"),
            LOAD: (("condition", "trial"), "text"),
        }
        assert port.coordinates[DISTANCE].units == "m"
        assert port.coordinates[DISTANCE].label == "Reach distance"
        assert port.coordinates[LOAD].label == "Load bank"
        assert {name: port.coordinates[name].inline_values for name in _COHORT_VALUES} == _COHORT_VALUES
        assert port.value_labels[BEARING] == {"-1": "Leftward", "1": "Rightward"}
        assert port.value_labels[LOAD] == {"quiet": "Quiet", "shift": "Shifted"}
        assert port.value_labels.keys() - {"member", "xy"} == {BEARING, LOAD, listed_set_entry_key("load"), "trial"}
        assert port.value_labels["trial"]["reach-0-left--load=quiet"] == "Reach 0.25 m Leftward · Quiet"
    element = plan.elements[ElementKey(analysis.key, "speeds")]
    assert element.input_names["speed"].fields[BEARING] == "Bearing"


def test_listed_set_family_coordinates_keep_ids_and_current_names(host, tmp_path, monkeypatch):
    """Read the generated family selections in the same order as the Evaluate trials."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    raw = _project()
    entries = raw["documents"]["loads"]["payload"]["entries"]
    entries["shift"]["over"] = {
        "axis": {"x": {"value": "[1, 0]", "label": "Horizontal"}, "y": {"value": "[0, 1]", "label": "Vertical"}},
        "sign": "-1..1",
    }
    entry = listed_set_entry_key("load")
    axis = listed_set_family_key("load", "axis")
    sign = listed_set_family_key("load", "sign")
    want = {
        entry: ("quiet", *("shift",) * 6) * 4,
        axis: (None, *("x",) * 3, *("y",) * 3) * 4,
        sign: (None, -1, 0, 1, -1, 0, 1) * 4,
    }
    analysis = raw["documents"]["speed-analysis"]["payload"]
    analysis["operations"]["loads-summary"] = {
        "label": "Speed by load entry", "operation": "feedbax.summarize",
        "inputs": {"dataset": {"element": "speed", "product": "speed"}},
        "params": {"variable": "speed", "over": ["trial"], "by": [entry], "ddof": 0},
    }
    analysis["views"] = {}
    operations = _operations()
    project = Project.model_validate(raw)

    def plan(*, name="Shifted", by=entry):
        entries["shift"]["label"] = name
        analysis["operations"]["loads-summary"]["params"]["by"] = [by]
        return compile_project(Project.model_validate(raw), operations=operations)

    before = plan()
    after = plan(name="Disturbed")
    assert not before.diagnostics and not after.diagnostics
    key = RunKey("default", "analyze", "default")

    for planned, label in ((before, "Shifted"), (after, "Disturbed")):
        row = planned.row(key)
        speed = row.dataset_outputs["speed"]["speed"]
        summary = row.dataset_outputs["loads-summary"]["summary"]
        assert {name: speed.coordinates[name].inline_values for name in want} == want
        assert summary.coordinates[entry].inline_values == ("quiet", "shift")
        assert summary.coordinates[entry].dims == (entry,)
        assert speed.value_labels[entry] == summary.value_labels[entry] == {"quiet": "Quiet", "shift": label}
        assert speed.value_labels[axis] == {"x": "Horizontal", "y": "Vertical"}
    assert tuple(item.request_id for item in before.elements.values()) == tuple(item.request_id for item in after.elements.values())
    problems = plan(by=axis).diagnostics
    (problem,) = problems
    assert problem.path == "payload.operations.loads-summary.params.by" and "no value for Axis" in problem.detail

    folders = ProjectFolderService(tmp_path)
    _save_project(folders, "listed-set", project)
    url = "/api/projects/listed-set"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(url).raise_for_status().json()["revision"]
        response = client.post(f"{url}/train-runs", json={
            "revision": revision, "token": token("listed-family"),
            "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in ("rollout", "analyze")],
        })
        assert response.status_code == 202, response.text
        items = response.json()["items"]
        assert len(items) == 3, items
        for item in items:
            job = wait_until(lambda: (
                row if (row := job_row(host, item["job_id"])) and row["outcome"] is not None else None
            ))
            assert job["state"] == "succeeded", job["outcome"]

    store = ImmutableArtifactBlobProvider(tmp_path / "listed-set" / "results")
    success = SuccessView(store)
    for item, product in zip(items, ("states", "speed", "summary"), strict=True):
        receipt = success.read_attempt(item["job_id"]).receipt
        with open_stored_dataset(store, dataset_member(receipt.products[product][0])) as data:
            assert "value_labels" not in data.descriptor.json_value()
            if product == "summary":
                assert data.data(entry).tolist() == ["quiet", "shift"]
            else:
                assert {name: tuple(data.data(name, (0,)).tolist()) for name in want} == want


def test_saved_trial_coordinates_feed_analyze_and_use_current_authored_group_names(host, tmp_path, monkeypatch):
    """Dropping a coordinate, permuting trials or freezing an authored name would break the saved view."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    raw = _with_report(_project())
    folders = ProjectFolderService(tmp_path, operations=_operations())
    path = "/api/projects/trials"
    evaluate = RunKey("default", "rollout", "default")
    analyze = RunKey("default", "analyze", "default")
    report = RunKey("default", "report", "default")
    addresses = {key.step: {"variant": key.variant, "step": key.step, "row": key.row}
                 for key in (evaluate, analyze, report)}
    _save_project(folders, "trials", Project.model_validate(raw))
    before = folders.read_plan("trials", revision=None)
    source = before.plan.row(evaluate).request_id
    speed = before.plan.elements[ElementKey(analyze, "speed")].request_id
    figure = before.plan.elements[ElementKey(analyze, "speeds")].request_id
    original_report = before.plan.row(report).request_id

    def expect(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = expect(client.get(path))["revision"]
        def submit(revision, name, steps):
            submission = expect(client.post(f"{path}/train-runs", json={
                "revision": revision, "token": token(name), "run_keys": [addresses[step] for step in steps],
            }), 202)
            jobs = {}
            for item in submission["items"]:
                def finished():
                    job = job_row(host, item["job_id"])
                    return job if job is not None and job["outcome"] is not None else None

                job = wait_until(finished)
                assert job["state"] == "succeeded", job["outcome"]
                jobs[job["request"]] = job["id"]
            return jobs

        jobs = submit(revision, "trial-coordinate-figure", ("rollout", "analyze", "report"))

        store = ImmutableArtifactBlobProvider(tmp_path / "trials" / "results")
        for request, role in ((source, "states"), (speed, "speed")):
            product, = SuccessView(store).read_attempt(jobs[request]).receipt.products[role]
            with open_stored_dataset(store, dataset_member(product)) as data:
                assert "value_labels" not in data.descriptor.json_value()
                assert _COHORT_VALUES.keys() <= data.descriptor.coords.keys()
                assert not _COHORT_VALUES.keys() & data.descriptor.variables.keys()
                assert {name: tuple(data.data(name, (0,)).tolist()) for name in _COHORT_VALUES} == _COHORT_VALUES
                if request == source:
                    layout = read_trial_layout(data.descriptor)
                    trial_id = data.data("trial", (1,)).item()
                    clock = read_trial_clock(data, trial_id, (0, 1), layout)
                    replay = read_trial_record(data, trial_id, (0, 1), layout)
                    assert clock.values["bearing"] == replay.variables["bearing"] == -1
                    assert clock.values["load"] == replay.variables["load"] == "shift"

        # Each replayed trial names the Load bank entry it got, as its recorded Load coordinate does.
        replayed = expect(client.post(f"{path}/evaluate-replay", json={
            "revision": revision, "key": addresses["rollout"], "job_id": jobs[source], "show": {"kind": "trials"},
        }))
        rows = trial_rows(replayed["drawn"])
        assert [[(got["axis"], got["entry"], got["label"]) for got in row["set_entries"]] for row in rows] == [
            [("load", load, {"quiet": "Quiet", "shift": "Shifted"}[load])] for load in _COHORT_VALUES[LOAD]
        ]

        def window(revision):
            return whole_train_runs(client, "trials", revision)["window_map"]

        def traces(revision):
            element, = [item for item in window(revision)["analysis_elements"] if item["name"] == "speeds"]
            request, = element["requests"]
            assert request["request_id"] == figure
            assert request["result"]["job_id"] == jobs[figure]
            return expect(client.get(request["result"]["products"]["figure"]))["data"]

        assert {trace["meta"]["group"][BEARING]: trace["name"] for trace in traces(revision)} == {
            -1: "Leftward", 1: "Rightward",
        }
        raw["documents"]["loads"]["payload"]["entries"]["shift"]["label"] = "Raised"
        _save_project(folders, "trials", Project.model_validate(raw))
        unused = folders.read_plan("trials", revision=None)
        assert unused.plan.requests[original_report] == before.plan.requests[original_report]
        assert unused.plan.row(report).request_id == original_report

        task = raw["documents"]["simple-reaches-task"]["payload"]
        task["validation_trials"]["reach"]["over"]["side"]["left"]["label"] = "Port"
        _save_project(folders, "trials", Project.model_validate(raw))
        after = folders.read_plan("trials", revision=None)
        assert after.plan.requests[source] == before.plan.requests[source]
        assert after.plan.row(evaluate).request_id == source
        speed_port = after.plan.row(analyze).dataset_outputs["speed"]["speed"]
        assert speed_port.value_labels[BEARING]["-1"] == "Port"
        assert speed_port.value_labels[LOAD]["shift"] == "Raised"
        assert {trace["meta"]["group"][BEARING]: trace["name"] for trace in traces(after.revision)} == {
            -1: "Port", 1: "Rightward",
        }
        report_row, = [row for row in window(after.revision)["rows"] if row["key"]["step"] == "report"]
        assert report_row["status"] == "stale"
        assert report_row["light"]["changed"]["place"] == {"part": "input", "role": "peaks"}
        regenerated = submit(after.revision, "rename-trial-coordinate-report", ("report",))
        report_row, = [row for row in window(after.revision)["rows"] if row["key"]["step"] == "report"]
        report_url = report_row["light"]["result"]["products"]["report"]
        html = client.get(report_url)
        assert html.is_success
        asset = re.search(r"figures/[0-9a-f]{64}\.json", html.text).group()
        exported = expect(client.get(f"{report_url.removesuffix('report.html')}{asset}"))
        assert {trace["name"] for trace in exported["data"]} == {"Port", "Rightward"}

        current_request = after.plan.row(report).request_id
        published = SuccessView(store).read_attempt(regenerated[current_request])
        checked = _check_light(ValidityCheckDelivery(
            project_root=tmp_path / "trials", store_root=store.root,
            request_id=current_request, receipt=published.ref,
            checks=("environment",), conditions=CheckConditions(code=(), environment=()),
        ), "trial-coordinate-report-quick-replay")
        assert checked.environment.outcome == "equal", checked


def _runtime_bindings(plan, run, store):
    subjects = {"model": "subject", "task": "task"}
    bindings = {}
    for role, source in subjects.items():
        ref = run.inputs[source].member.reference
        store.store_object(plan.documents[ref.sha256])
        bindings[role] = (BoundMember(key=role, content=ref),)
    return bindings


def test_fixed_points_coordinate_port_matches_the_task_members_in_the_result(tmp_path):
    """A model-consuming operation exposes its Task settings on the same rows as its numerical result."""
    raw = _project()
    analysis = raw["documents"]["speed-analysis"]["payload"]
    analysis["inputs"].update(model={"kind": "model"}, task={"kind": "task"})
    analysis["operations"]["roots"] = {
        "label": "Roots", "operation": "feedbax.fixed_points",
        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
        "params": {"max_updates": 1},
    }
    sources = raw["steps"]["rollout"]["inputs"]
    raw["steps"]["analyze"]["inputs"].update(model=sources["subject"], task=sources["task"])
    registry = new_application_registry_bundle()
    registry.seal()
    plan = compile_project(Project.model_validate(raw), operations=registry.operations)
    assert not plan.diagnostics, plan.diagnostics
    port = plan.row(RunKey("default", "analyze", "default")).dataset_outputs["roots"]["roots"]
    run = plan.row(RunKey("default", "rollout", "default"))
    store = ImmutableArtifactBlobProvider(tmp_path)
    bindings = _runtime_bindings(plan, run, store)
    operation = registry.operations.resolve("feedbax.fixed_points")
    params = operation.value.parameter_model(max_updates=1)
    with jax.enable_x64(True):
        dataset = run_operation(operation, params, bindings, {}, registry=registry, artifacts=store)
    expected = {DISTANCE: [0.25, 0.25, 0.75, 0.75], BEARING: [-1, 1, -1, 1], HELD_OUT: [False, True, False, True]}
    for name in expected:
        assert port.coordinates[name].dims == dataset.descriptor.coords[name].dims == ("condition",)
        assert port.coordinates[name].inline_values == tuple(expected[name])
        assert dataset.data(name).tolist() == expected[name]
    assert port.value_labels[BEARING] == {"-1": "Leftward", "1": "Rightward"}
    assert port.value_labels["condition"].keys() == set(dataset.data("condition").tolist())


def test_task_port_conditions_and_seed_come_from_the_members_an_operation_receives(tmp_path):
    """A Task-coordinate product cannot claim a draw other than the one the operation saw."""
    raw = _project()
    raw["steps"].pop("analyze")
    raw["steps"]["rollout"].pop("set_fields")
    raw["steps"]["rollout"]["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["validation_trials"] = {}
    task["variables"]["draw"] = {"label": "Draw", "type": {"base": "real"}, "value": "U(1, 10)"}
    plan = compile_project(Project.model_validate(raw))
    run = plan.row(RunKey("default", "rollout", "default"))
    assert run.dataset_port.coordinates[DRAW].inline_values is None
    store = ImmutableArtifactBlobProvider(tmp_path)
    bindings = _runtime_bindings(plan, run, store)
    registry = new_application_registry_bundle()

    class Settings(StrictModel):
        seed: int

    port = DatasetPort(
        schema_ids=("test.trials",), variables={"used": FieldDescriptor(dims=("member",), dtype="float", label="Used")},
        coordinates={"member": FieldDescriptor(dims=("member",), dtype="text", label="Member")},
    )

    def sampled(
        model: Annotated[Graph, ModelPort(label="Model")],
        task: Annotated[SampledTask[TrialExecution], TaskPort(label="Task", seed_parameter="seed")],
        params: Settings,
    ) -> Annotated[Dataset, DatasetOutput("trials", port, label="Trials", carries="task", member_dimension="member")]:
        return Dataset.from_arrays(
            {"used": Variable(task.trials.variables["draw"], ("member",))}, schema_id="test.trials",
        )

    def replay(
        model: Annotated[Graph, ModelPort(label="Model")],
        task: Annotated[SampledTask[TrialExecution], TaskPort(label="Task", seed_input="previous")],
        previous: Annotated[Dataset, DatasetInputPort(label="Previous", **port.model_dump())],
        params: Settings,
    ) -> Annotated[Dataset, DatasetOutput("trials", port, label="Trials", carries="task", member_dimension="member")]:
        return sampled(model, task, params)

    ops = OperationRegistry()
    declaration = OperationDeclaration(
        settings_model=Settings, numerical=JaxOperation(backend="cpu", floating_point_bits=64 if jax.config.x64_enabled else 32),
    )
    for function in (sampled, replay):
        ops.register_declaration(
            function, declaration, key=f"test.{function.__name__}", source=DistributionSource("test", "test", "0"),
        )

    def sample(seed, previous=None):
        datasets = {} if previous is None else {"previous": previous}
        key = "test.sampled" if previous is None else "test.replay"
        return run_operation(ops.resolve(key), Settings(seed=seed), bindings, datasets, registry=registry, artifacts=store)

    first = sample(7)
    assert first.data(DRAW).tolist() == first.data("used", (0,)).tolist()
    assert first.data(DRAW).tolist() == sample(7).data(DRAW).tolist()
    assert first.data(DRAW).tolist() != sample(11).data(DRAW).tolist()
    assert sample(11, first).data(DRAW).tolist() == first.data(DRAW).tolist()

    false_members = Dataset.from_arrays(
        {"used": Variable(first.data("used", (0,)), ("member",))},
        coords={"member": Variable(np.array(["other"]), ("member",))},
        attrs=first.descriptor.attrs, schema_id="test.trials",
    )
    with pytest.raises(ValueError, match="members of input 'previous' differ"):
        sample(11, false_members)


def test_figure_splits_stacked_trial_coordinates_only_where_they_vary():
    """A sweep must preserve equal trial coordinates and expose the axis of differing ones."""
    draft = _project()["documents"]["speed-analysis"]["payload"]["views"]["speeds"]["figure"]
    layer = draft["layers"]["samples"]
    layer["group"].append("assay")
    figure = StoredFigureDocument.model_validate(draft).lower()

    def speed(bearings):
        return Dataset.from_arrays(
            {"speed": Variable(np.ones((1, 2, 2)), ("condition", "trial", "state_time"))},
            coords={
                "condition": Variable(np.array(["controlled"]), ("condition",)),
                "trial": Variable(np.array(["a", "b"]), ("trial",)),
                "state_time": Variable(np.array([0.0, 0.1]), ("state_time",)),
                DISTANCE: Variable(np.array([[0.25, 0.75]]), ("condition", "trial")),
                BEARING: Variable(np.array([bearings]), ("condition", "trial")),
            },
        )

    def stack(second, *, outer="assay"):
        return stack_dataset_members([
            (SweepInputMember(name, {outer: SweepCoordinate(name)}), speed(bearings))
            for name, bearings in (("first", [-1, 1]), ("second", second))
        ])

    for second, dims in (([-1, 1], ("condition", "trial")), ([-2, 2], ("assay", "condition", "trial"))):
        stacked = stack(second)
        assert stacked.descriptor.coords[BEARING].dims == dims
        assert {
            (trace.meta["group"]["assay"], trace.meta["group"][BEARING])
            for trace in render(figure, {"speed": stacked}).data
        } == {("first", -1), ("first", 1), ("second", second[0]), ("second", second[1])}

    layer["group"] = [BEARING]
    without_assay = StoredFigureDocument.model_validate(draft).lower()
    with pytest.raises(FigureBindingError, match="Bearing.*Assay") as error:
        render(
            without_assay, {"speed": stack([-2, 2])},
            binding_labels={"speed": {BEARING: "Bearing", "assay": "Assay", "trial": "Trial"}},
        )
    assert error.value.path == "layers.samples.group"
    with pytest.raises(ValueError, match="Member labels collide.*condition"):
        stack([-2, 2], outer="condition")


@pytest.mark.parametrize("held", [
    {"short": {"value": 5, "label": "Short"}, "medium": {"value": 10, "label": "Medium"}, "long": 15},
    "linspace(5, 15, 3)",
], ids=["named", "sequence"])
def test_a_family_index_reaches_operations_as_its_values_and_figures_as_its_labels(held):
    """An index written with scalar values is grouped by those values, and its names are only labels."""
    raw = _project()
    raw["documents"]["loads"]["payload"]["entries"] = {"pulse": {"label": "Pulse", "over": {"held": held}}}
    coordinate = listed_set_family_key("load", "held")
    analysis = raw["documents"]["speed-analysis"]["payload"]
    analysis["operations"]["by-held"] = {
        "label": "Speed by hold", "operation": "feedbax.summarize",
        "inputs": {"dataset": {"element": "speed", "product": "speed"}},
        "params": {"variable": "speed", "over": ["trial"], "by": [coordinate], "ddof": 0},
    }
    analysis["views"] = {}
    plan = compile_project(Project.model_validate(raw), operations=_operations())
    assert not plan.diagnostics, plan.diagnostics
    row = plan.row(RunKey("default", "analyze", "default"))
    speed = row.dataset_outputs["speed"]["speed"]
    summary = row.dataset_outputs["by-held"]["summary"]
    assert speed.coordinates[coordinate].dtype == summary.coordinates[coordinate].dtype == "int"
    assert summary.coordinates[coordinate].inline_values == (5, 10, 15)
    assert set(speed.coordinates[coordinate].inline_values) == {5, 10, 15}
    labels = {"5": "Short", "10": "Medium", "15": "long"} if isinstance(held, dict) else None
    assert speed.value_labels.get(coordinate) == summary.value_labels.get(coordinate) == labels
