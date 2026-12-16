"""Two requests that number the same steps in opposite orders: each shows the names of its own steps, in any field."""

from copy import deepcopy
from contextlib import ExitStack
from dataclasses import replace
import json

from fastapi.testclient import TestClient
import numpy as np
import pytest

from feedbax.contracts.figure_document import STEP_VALUE_STATED
from feedbax.contracts.project import Project
from feedbax.contracts.table_document import TableContent
from feedbax.contracts.step_numbers import StepNumber
from feedbax.dataset import Dataset, Variable
from feedbax.dataset_sweep import renumbered
from feedbax.host import light_worker
from feedbax.web.app import create_app
from tests.support.commands import command_on
from tests.support.host import wait_until
from tests.support.journey import project_id
from tests.support.list_inputs import two_model_definition
from tests.support.map_dims import _compile, operations_of
from tests.support.saved_project import save_project

STEPS = {1: ("Evaluate one", "Train one"), 0.5: ("Evaluate half", "Train half"), 0.25: ("Evaluate quarter", "Train one")}
"""By the mass each Evaluate step gives the plant, the labels of that step and of the Train step it reads."""
FORWARD, BACKWARD = (1, 0.5, 0.25), (1, 0.25, 0.5)
"""The masses in the order each of the two requests reads their steps."""


def _operation(name: str, source: dict, **params) -> dict:
    return {"label": name.capitalize(), "operation": f"feedbax.{name}", "params": params, "inputs": {"dataset": source}}


def _definition() -> dict:
    """``forward`` aligns the states of the Evaluate steps in one order and ``backward`` in another; each then finds the
    step with the highest velocity. ``both`` stacks the two and tabulates the stack, and ``peaks`` the two peaks."""
    definition = two_model_definition({"nominal": ("half", 0.5)})
    documents, steps = definition["documents"], definition["steps"]
    align, summarize = (operations_of(definition)[name] for name in ("align", "summarize"))
    schema = documents["velocity-analysis"]["schema"]
    del steps["report"], steps["analyze"], steps["train_b"]["sweep"]
    del documents["velocity-analysis"], documents["velocity-figure"], documents["velocity-report"]
    for (evaluate, train), (evaluate_label, train_label) in zip(
        (("conditions", "train"), ("conditions_b", "train_b")), STEPS.values(), strict=False,
    ):
        steps[train]["label"], steps[evaluate]["label"] = train_label, evaluate_label
        steps[train]["base"]["inline"]["training_config"]["n_batches"] = 1
        steps[evaluate]["inputs"]["subject"] = {"step": train, "checkpoint": "last"}
        axes = steps[evaluate]["sweep"]["axes"]
        del axes["model"], axes["mass"]["values"]["heavy"]
    steps["train_b"]["base"]["inline"]["training_config"]["batch_size"] = 3
    quarter = steps["conditions_c"] = deepcopy(steps["conditions"]) | {"label": STEPS[0.25][0]}
    masses = quarter["sweep"]["axes"]["mass"]["values"]
    lightest = masses["quarter"] = masses.pop("nominal")
    for value in (lightest, *lightest["patches"].values()):
        value["value"] = 0.25

    evaluates = dict(zip(STEPS, ("conditions", "conditions_b", "conditions_c"), strict=True))
    for name, order in (("forward", FORWARD), ("backward", BACKWARD)):
        documents[f"{name}-analysis"] = {"label": name, "schema": schema, "payload": {
            "inputs": {"states": {"kind": "dataset"}}, "operations": {
                f"align_{name}": align | {"label": f"Align {name}"},
                f"means_{name}": _operation(
                    "summarize", {"element": f"align_{name}", "product": "velocity"}, variable="parallel_velocity",
                    over=["member", "condition", "trial", "state_time"], by=["source"], ddof=0,
                ),
                f"peak_{name}": _operation(
                    "peak", {"element": f"means_{name}", "product": "summary"}, variable="maximum", over="source",
                ) | {"label": f"Peak {name}"},
            },
        }}
        steps[name] = {"label": name, "kind": "analyze", "base": {"document": f"{name}-analysis"},
                       "inputs": {"states": [{"step": evaluates[mass]} for mass in order]}}
    documents["peaks-analysis"] = {"label": "Peaks", "schema": schema, "payload": {
        "inputs": {"peaks": {"kind": "dataset"}},
        "operations": {"peaks": _operation(
            "select", {"input": "peaks"}, dimension="element", selection={"kind": "position", "from": 0},
        )},
        "views": {"fastest": {
            "label": "Fastest", "inputs": {"peaks": {"element": "peaks", "product": "dataset"}},
            "table": {"rows": ["element", "checkpoint"], "columns": [{"value": "element"}, {"value": "peak_at"}]},
        }, "drawn": {
            "label": "Drawn", "inputs": {"peaks": {"element": "peaks", "product": "dataset"}},
            "figure": {
                "data": ["peaks"], "theme": "plotly_white", "layout": {"peaks": {"row": 1, "col": 1}},
                "color_scales": {"step": {"kind": "ordinal"}},
                "layers": {"peaks": {
                    "mark": "points", "role": "peaks", "panel": "peaks", "group": ["member"],
                    "encode": {"x": "peak", "y": "peak", "color": {"field": "peak_at", "scale": "step"}},
                }},
            },
        }},
    }}
    steps["peaks"] = {"label": "Peaks", "kind": "analyze", "base": {"document": "peaks-analysis"}, "inputs": {"peaks": [
        {"step": name, "element": f"peak_{name}", "product": "peak"} for name in ("forward", "backward")
    ]}}
    documents["both-analysis"] = {"label": "Both", "schema": schema, "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"summarize": summarize | {"inputs": {"dataset": {"input": "states"}}}},
        "views": {"values": {
            "label": "Values", "inputs": {"summary": {"element": "summarize", "product": "summary"}},
            "table": {"rows": ["member"], "columns": [{"value": name} for name in ("mass.value", "source", "model")]},
        }},
    }}
    steps["both"] = {"label": "Both", "kind": "analyze", "base": {"document": "both-analysis"}, "inputs": {"states": [
        {"step": name, "element": f"align_{name}", "product": "velocity"} for name in ("forward", "backward")
    ]}}
    return definition


def _with_forward(**operations: dict) -> dict:
    definition = _definition()
    definition["documents"]["forward-analysis"]["payload"]["operations"].update(operations)
    return definition


def _rewritten(run_operation):
    """``run_operation``, where a Summarize with a ``bounds_scale`` of 2 returns its step label as an array of no stated dtype, and a Peak
    of the mean states step 70."""
    def run(operation, parameters, *args, **kwargs):
        return {
            output: changed(operation, parameters, data)
            for output, data in run_operation(operation, parameters, *args, **kwargs).items()
        }

    def changed(operation, parameters, data):
        if getattr(parameters, "bounds_scale", None) == 2:
            name, values = "source", np.asarray(data.data("source").tolist(), dtype=np.int64)
        elif operation.key == "feedbax.peak" and parameters.variable == "mean":
            name, values = "peak_at", np.full(data.descriptor.shape("peak_at"), 70)
        else:
            return data
        variables, coords = (
            {key: Variable.from_field(values if key == name else data.data(key), field, field.dims)
             for key, field in fields.items()}
            for fields in (data.descriptor.variables, data.descriptor.coords)
        )
        if name in coords:
            coords[name] = replace(coords[name], dtype=None, step=None)
        return Dataset.from_arrays(variables, coords=coords, schema_id=data.descriptor.schema_id)

    return run


def test_requests_that_number_the_same_steps_in_opposite_orders_each_show_their_own_names(inline_host, tmp_path, monkeypatch):
    """Caught: a dataset is shown, or read by another request, with numbers that name steps in a different request: a
    row made by one step bears the other's name. The same of a step a Peak found, which no field named by a step label
    holds; of a label stored as an array; and an output that states a step its request does not number is kept."""
    monkeypatch.setattr(light_worker, "run_operation", _rewritten(light_worker.run_operation))
    means = _definition()["documents"]["forward-analysis"]["payload"]["operations"]["means_forward"]
    definition = _with_forward(
        arrays=means | {"params": means["params"] | {"bounds_scale": 2}},
        unnumbered=_operation("peak", {"element": "means_forward", "product": "summary"}, variable="mean", over="source"),
    )
    inline_host.policy(compute=2, light=2)
    projects = tmp_path / "projects"
    folder = save_project(projects / "crossed", Project.model_validate(definition))
    code, said = command_on(inline_host, projects, "run", folder, "--start-long")[:2]
    assert code == 0, said

    with ExitStack() as stack:
        client = stack.enter_context(TestClient(create_app(projects_dir=projects, automatic_run="off", host=inline_host)))
        service = client.app.state.project_plan
        project = project_id(folder)
        jobs = wait_until(lambda: (
            jobs if (jobs := inline_host.jobs(project=project)) and all(job["outcome"] for job in jobs) else None
        ))
        (failed,) = (job for job in jobs if job["state"] != "succeeded")
        assert "'peak_at' holds 70, which its request does not number" in json.dumps(failed["outcome"])
        view = service.read(project, revision=None)
        revision = view.settled.revision
        results = {getattr(key, "name", None): history.result for key, history in view.light.items()}

        def shown(element, output, *fields):
            """Each member of an output, by the fields Studio's dataset page gives."""
            return list(zip(*(service.operation_dataset_page(
                project, revision, results[element].job_id, output, field=field, offset=0, limit=10,
            ).values for field in fields), strict=True))

        def stored(element, output, mass):
            """The number an output's stored dataset gives the Evaluate step of ``mass``."""
            with service._operation_dataset(project, revision, results[element].job_id, output) as (_, dataset):
                return dataset.data("source").tolist()[dataset.data("mass.value").tolist().index(mass)]

        # The two requests give one pair of steps each other's numbers.
        crossed = [stored("align_forward", "velocity", mass) for mass in (0.5, 0.25)]
        assert crossed == [stored("align_backward", "velocity", mass) for mass in (0.25, 0.5)] != crossed[::-1]

        forward, backward = ([(mass, *STEPS[mass]) for mass in order] for order in (FORWARD, BACKWARD))
        assert shown("align_forward", "velocity", "mass.value", "source", "model") == forward
        assert shown("align_backward", "velocity", "mass.value", "source", "model") == backward
        assert shown("summarize", "summary", "mass.value", "source", "model", "element") == [
            *((*row, "Align forward") for row in forward), *((*row, "Align backward") for row in backward),
        ]
        table = TableContent.model_validate_json(
            client.get(results["values"].products["table"]).raise_for_status().content,
        )
        assert [(float(mass), *names) for mass, *names in table.rows] == [*forward, *backward]
        assert sorted(shown("arrays", "summary", "source")) == sorted((STEPS[mass][0],) for mass in STEPS)

        with service._operation_dataset(project, revision, results["align_forward"].job_id, "velocity") as (_, dataset):
            velocity, dims = dataset.data("parallel_velocity"), dataset.descriptor.variables["parallel_velocity"].dims
            highest = np.nanmax(velocity, axis=tuple(axis for axis, dim in enumerate(dims) if dim != "member"))
            fastest, _ = STEPS[dataset.data("mass.value").tolist()[int(highest.argmax())]]
        assert fastest == "Evaluate quarter"
        for element in ("peak_forward", "peak_backward"):
            assert shown(element, "peak", "peak_at") == [(fastest,)]
        assert shown("peaks", "dataset", "peak_at") == [(fastest,), (fastest,)]
        table = TableContent.model_validate_json(
            client.get(results["fastest"].products["table"]).raise_for_status().content,
        )
        assert table.rows == (("Peak forward", fastest), ("Peak backward", fastest))
        figure = client.get(results["drawn"].products["figure"]).raise_for_status().json()
        assert figure["layout"]["coloraxis"]["colorbar"]["ticktext"] == [fastest]

        with service._operation_dataset(project, revision, results["peak_forward"].job_id, "peak") as (_, dataset):
            header = dataset.descriptor.json_value()
        assert {
            name: field["step"] for name, field in (header["variables"] | header["coords"]).items() if "step" in field
        } == {"peak_at": "source"}


def test_a_step_label_is_stored_without_stating_its_step():
    """Caught: a result made again, or converted, gets other bytes than the Store holds of it."""
    labels = {name: Variable(np.array([1, None], dtype=object), ("member",), dtype="int") for name in (
        "element", "model", "source",
    )}
    dataset = Dataset.from_arrays({}, coords=labels)
    assert dataset.descriptor.steps == {name: name for name in labels}
    field = '{"dims":["member"],"dtype":"int","inline_values":[1,null]}'
    assert dataset.descriptor.to_json().decode() == (
        f'{{"attrs":{{}},"coords":{{"element":{field},"model":{field},"source":{field}}},"dimensions":{{"member":2}},'
        '"schema_version":"feedbax.dataset.v1","variables":{}}'
    )
    assert Dataset.bind(json.loads(dataset.descriptor.to_json()), tensor_shapes={}, load_tensor=dataset.data).descriptor == dataset.descriptor


@pytest.mark.parametrize("values", [
    Variable(np.array(["left", "right"]), ("model",), dtype="text"), Variable(np.array([1, 2], dtype=object), ("model",)),
])
def test_only_an_integer_coordinate_named_by_a_step_label_is_a_step(values):
    """Caught: a Train metric's own ``model`` coordinate is renumbered and named as a Train step."""
    assert Dataset.from_arrays({}, coords={"model": values}).descriptor.steps == {}


MEANS = {"element": "means_forward", "product": "summary"}


@pytest.mark.parametrize(("operation", "setting"), [
    (_operation("difference", MEANS, variable="mean", baseline={"coordinate": "source", "value": 1}), "baseline"),
    (_operation("select", MEANS, dimension="source", selection={
        "kind": "values", "coordinate": "source", "values": [1]}), "selection.values.coordinate"),
    (_operation("select", MEANS, dimension="source", selection={
        "kind": "range", "coordinate": "source", "minimum": 1}), "selection.range.coordinate"),
])
def test_a_setting_that_picks_a_step_by_number_is_a_problem(operation, setting):
    """Caught: a document states a step's number, which names another step once the request's inputs change order."""
    (problem,) = _compile(_with_forward(probe=operation)).diagnostics
    assert problem.path == f"payload.operations.probe.params.{setting}"


def test_a_table_that_selects_a_step_by_number_is_a_problem():
    """Caught: the same in a view's selection."""
    definition = _definition()
    table = definition["documents"]["both-analysis"]["payload"]["views"]["values"]["table"]
    table["columns"][0]["value"] = {"variable": "mass.value", "select": {"source": 1}}
    (problem,) = _compile(definition).diagnostics
    assert (problem.path, problem.detail) == (
        "payload.views.values.table.columns.0.value.select.source", STEP_VALUE_STATED,
    )


def test_a_step_field_stored_as_an_array_is_read_in_its_readers_numbers():
    """Caught: a reader takes a producer's numbers for its own where a step variable is an array, whole or in part."""
    found = Variable(np.array([[1, 2], [3, 1]]), ("trial", "time"), dtype="int", step="source")
    count = Variable(np.array([1, 2]), ("trial",), dtype="int")
    read = renumbered(Dataset.from_arrays({"found": found, "count": count}), [StepNumber(n) for n in (4, 2, 7)])
    assert np.asarray(read.data("found")).tolist() == [[4, 2], [7, 4]]
    assert np.asarray(read.data("found", (1, 0))).tolist() == 7
    assert np.asarray(read.data("count")).tolist() == [1, 2]
