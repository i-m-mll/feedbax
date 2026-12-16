"""Two requests that number the same steps in opposite orders: each shows the names of its own steps."""

from contextlib import ExitStack

from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.contracts.table_document import TableContent
from feedbax.web.app import create_app
from tests.support.commands import command_on
from tests.support.host import wait_until
from tests.support.journey import project_id
from tests.support.list_inputs import two_model_definition
from tests.support.map_dims import operations_of
from tests.support.saved_project import save_project

STEPS = {1: ("Evaluate one", "Train one"), 0.5: ("Evaluate half", "Train half")}
"""By the mass each Evaluate step gives the plant, the labels of that step and of the Train step it reads."""


def _definition() -> dict:
    """``forward`` aligns the states of both Evaluate steps in one order and ``backward`` in the other; ``both`` stacks
    the two and tabulates the stack."""
    definition = two_model_definition({"nominal": ("half", 0.5)})
    documents, steps = definition["documents"], definition["steps"]
    align, summarize = (operations_of(definition)[name] for name in ("align", "summarize"))
    schema = documents["velocity-analysis"]["schema"]
    del steps["report"], steps["analyze"], steps["train_b"]["sweep"]
    del documents["velocity-analysis"], documents["velocity-figure"], documents["velocity-report"]
    for (evaluate, train), (evaluate_label, train_label) in zip(
        (("conditions", "train"), ("conditions_b", "train_b")), STEPS.values(), strict=True,
    ):
        steps[train]["label"], steps[evaluate]["label"] = train_label, evaluate_label
        steps[train]["base"]["inline"]["training_config"]["n_batches"] = 1
        steps[evaluate]["inputs"]["subject"] = {"step": train, "checkpoint": "last"}
        axes = steps[evaluate]["sweep"]["axes"]
        del axes["model"], axes["mass"]["values"]["heavy"]
    steps["train_b"]["base"]["inline"]["training_config"]["batch_size"] = 3

    for name, order in (("forward", ("conditions", "conditions_b")), ("backward", ("conditions_b", "conditions"))):
        documents[f"{name}-analysis"] = {"label": name, "schema": schema, "payload": {
            "inputs": {"states": {"kind": "dataset"}}, "operations": {
                f"align_{name}": align | {"label": f"Align {name}"},
            },
        }}
        steps[name] = {"label": name, "kind": "analyze", "base": {"document": f"{name}-analysis"},
                       "inputs": {"states": [{"step": step} for step in order]}}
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


def test_requests_that_number_the_same_steps_in_opposite_orders_each_show_their_own_names(inline_host, tmp_path):
    """Caught: a dataset is shown, or read by another request, with numbers that name steps in a different request: a
    row made by one step bears the other's name."""
    inline_host.policy(compute=2, light=2)
    projects = tmp_path / "projects"
    folder = save_project(projects / "crossed", Project.model_validate(_definition()))
    assert command_on(inline_host, projects, "run", folder, "--start-long")[0] == 0

    with ExitStack() as stack:
        client = stack.enter_context(TestClient(create_app(projects_dir=projects, automatic_run="off", host=inline_host)))
        service = client.app.state.project_plan
        project = project_id(folder)
        jobs = wait_until(lambda: (
            jobs if (jobs := inline_host.jobs(project=project)) and all(job["outcome"] for job in jobs) else None
        ))
        assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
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

        assert [stored("align_forward", "velocity", mass) for mass in STEPS] == [
            stored("align_backward", "velocity", mass) for mass in reversed(STEPS)
        ] != [stored("align_backward", "velocity", mass) for mass in STEPS]

        forward = [(mass, *names) for mass, names in STEPS.items()]
        backward = forward[::-1]
        assert shown("align_forward", "velocity", "mass.value", "source", "model") == forward
        assert shown("align_backward", "velocity", "mass.value", "source", "model") == backward
        assert shown("summarize", "summary", "mass.value", "source", "model", "element") == [
            *((*row, "Align forward") for row in forward), *((*row, "Align backward") for row in backward),
        ]
        table = TableContent.model_validate_json(
            client.get(results["values"].products["table"]).raise_for_status().content,
        )
        assert [(float(mass), *names) for mass, *names in table.rows] == [*forward, *backward]
