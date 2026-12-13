"""Readers of an Analyze swept over its input's members, one run per network, get the entries it makes unswept."""

from copy import deepcopy

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.project import Project
from feedbax.contracts.project_sweep import STEP_LABELS
from feedbax.persistence.dataset import dataset_member
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import PlannedAnalyzeRun
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.commands import command_on
from tests.support.host import wait_until
from tests.support.list_inputs import two_model_definition
from tests.support.map_dims import MASSES, _compile, _plan
from tests.support.saved_project import save_project

READERS = ("single", "list", "axis")


def _definition(*, sweep: bool, reader: str = "single"):
    """An Analyze ``resp`` aligning each Evaluate run of ``conditions``, read whole by the ``analyze`` card."""
    definition = two_model_definition(MASSES)
    documents, steps = definition["documents"], definition["steps"]
    del steps["conditions_b"], steps["report"]
    analysis = documents["velocity-analysis"]["payload"]
    align = analysis["operations"].pop("align")
    del analysis["views"]
    documents["resp-analysis"] = {"label": "Resp", "schema": documents["velocity-analysis"]["schema"], "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"align": deepcopy(align) | {"inputs": {"states": {"input": "states"}}}},
    }}
    steps["resp"] = {"label": "Resp", "kind": "analyze", "base": {"document": "resp-analysis"},
                     "inputs": {"states": {"step": "conditions"}}}
    if sweep:
        steps["resp"]["sweep"] = {"axes": {"network": {"label": "Network", "input": "states"}}}
    analysis["operations"]["summarize"]["inputs"]["dataset"] = {"input": "states"}
    binding = {"step": "resp", "element": "align", "product": "velocity"}
    steps["analyze"]["inputs"]["states"] = binding if reader == "single" else [binding]
    if reader == "axis":
        steps["analyze"]["sweep"] = {"axes": {"each": {"input": "states"}}}
    return definition


def _deep(definition):
    """Give ``analyze`` an axis ``ddof``, and add ``deep``, an Analyze that selects every condition of its summaries."""
    documents, steps = definition["documents"], definition["steps"]
    steps["analyze"].setdefault("sweep", {"axes": {}})["axes"]["ddof"] = {"label": "Ddof", "values": {
        "one": {"patches": {"operations.summarize.params.ddof": {"value": 1}}},
        "zero": {"patches": {"operations.summarize.params.ddof": {"value": 0}}},
    }}
    documents["deep-analysis"] = {"label": "Deep", "schema": documents["resp-analysis"]["schema"], "payload": {
        "inputs": {"summary": {"kind": "dataset"}},
        "operations": {"every": {
            "label": "Every condition", "operation": "feedbax.select", "inputs": {"dataset": {"input": "summary"}},
            "params": {"dimension": "condition", "selection": {"kind": "position"}},
        }},
    }}
    steps["deep"] = {"label": "Deep", "kind": "analyze", "base": {"document": "deep-analysis"},
                     "inputs": {"summary": {"step": "analyze", "element": "summarize", "product": "summary"}}}
    return definition


def _summaries(plan, step="analyze", element="summarize"):
    return [
        made for row in plan.rows if isinstance(row, PlannedAnalyzeRun) and row.key.step == step
        for made in row.requests(element)
    ]


def _entries(plan, labels, step="analyze", element="summarize"):
    """Each entry the reader's summaries stack, by what its step labels name and its other labels' values."""
    return sorted(
        tuple(sorted(
            (label, made.names[label][coordinate.value_id].key if label in STEP_LABELS else coordinate.value_id)
            for label, coordinate in entry.coordinates.items() if label in labels
        ))
        for made in _summaries(plan, step, element) for entry in made.entries
    )


@pytest.mark.parametrize("reader", READERS)
def test_readers_of_a_swept_analyze_plan_the_entries_of_the_unswept_one(reader):
    (unswept,) = _summaries(_plan(_definition(sweep=False)))
    labels = {label for entry in unswept.entries for label in entry.coordinates}
    assert labels >= {"model", "mass", "source"}
    expected = _entries(_plan(_definition(sweep=False)), labels)
    assert len({dict(entry)["model"] for entry in expected}) == 2

    assert _entries(_plan(_definition(sweep=True, reader=reader)), labels) == expected


@pytest.mark.parametrize("reader", READERS)
def test_a_reader_of_a_stack_of_a_swept_analyze_plans_the_entries_of_the_unswept_one(reader):
    """[issue:86e5470]: ``deep`` reads the summaries of ``analyze``, which stacks the elements of ``resp``. Caught:
    ``deep`` is refused, or its entries differ from the unswept chain's, by an ``element`` of ``resp``."""
    unswept = _plan(_deep(_definition(sweep=False)))
    labels = {label for made in _summaries(unswept, "deep", "every") for entry in made.entries for label in entry.coordinates}
    assert labels >= {"model", "mass", "ddof", "element"}
    expected = _entries(unswept, labels | {"element"}, "deep", "every")

    swept = _plan(_deep(_definition(sweep=True, reader=reader)))
    assert _entries(swept, labels | {"element"}, "deep", "every") == expected


@pytest.mark.parametrize("reader", READERS)
def test_renaming_the_train_step_changes_no_request_of_a_swept_analyze_reader(reader):
    definition = _definition(sweep=True, reader=reader)
    renamed = deepcopy(definition)
    steps = renamed["steps"]
    steps["fit"] = steps.pop("train")
    steps["conditions"]["inputs"]["subject"][0]["step"] = "fit"

    def requests(definition):
        return sorted(element.request_id for element in _summaries(_plan(definition)))

    assert requests(renamed) == requests(definition)


def test_a_member_holding_entries_of_another_model_is_refused_at_plan():
    definition = _definition(sweep=True)
    definition["steps"]["train_b"]["label"] = "Train B"
    definition["documents"]["resp-analysis"]["payload"]["inputs"]["pick"] = {"kind": "dataset"}
    nominal = {"step": "conditions", "where": {"rule": "mass=nominal"}}
    resp = definition["steps"]["resp"]
    resp["inputs"] = {"pick": nominal, "states": nominal}
    resp["sweep"] = {"axes": {"network": {"label": "Network", "input": "pick"}}}

    problems = [problem for problem in _compile(definition).diagnostics]
    assert problems and all(problem.step == "analyze" for problem in problems), problems
    assert all("'Train'" in problem.detail and "'Train B'" in problem.detail for problem in problems), problems


def test_a_swept_analyze_reader_summarizes_the_values_of_the_unswept_one(inline_host, probe_operations, tmp_path):
    """One run each of the unswept project, the swept one read by a single binding, and by a list."""
    host = inline_host
    host.policy(compute=2, light=2)
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects, application_registries(operations=probe_operations))

    def summary(name, definition):
        for train in ("train", "train_b"):
            definition["steps"][train]["base"]["inline"]["training_config"]["n_batches"] = 1
        save_project(folders.root / name, Project.model_validate(definition))
        review = folders.read_plan(name, revision=None)
        assert not review.plan.diagnostics, review.plan.diagnostics
        assert command_on(host, projects, "run", projects / name, "--start-long")[0] == 0
        jobs = wait_until(lambda: (
            jobs if (jobs := host.jobs(project=review.project_id)) and all(job["outcome"] for job in jobs) else None
        ))
        assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
        (element,) = _summaries(review.plan)
        (job,) = (job for job in jobs if job["request"] == element.request_id)
        store = ImmutableArtifactBlobProvider(projects / name / "results")
        receipt = SuccessView(store).read_success(ContentObjectRef.model_validate(job["outcome"]["store_success"])).receipt
        with open_stored_dataset(store, dataset_member(receipt.products["summary"][0])) as data:
            descriptor = data.descriptor
            assert descriptor.coords["model"].dims == descriptor.coords["mass"].dims == ("member",)
            models = [element.names["model"][value].key for value in np.asarray(data.data("model")).tolist()]
            masses = np.asarray(data.data("mass")).tolist()
            means = np.asarray(data.data("mean"))
            return descriptor.variables["mean"].dims, {
                (model, mass): means[index] for index, (model, mass) in enumerate(zip(models, masses, strict=True))
            }

    dims, expected = summary("unswept", _definition(sweep=False))
    assert {model for model, _ in expected} == {"train", "train_b"} and len(expected) == 4
    for reader in ("single", "list"):
        swept_dims, values = summary(reader, _definition(sweep=True, reader=reader))
        assert swept_dims == dims
        assert values.keys() == expected.keys()
        for key, value in values.items():
            np.testing.assert_allclose(value, expected[key], rtol=1e-5, err_msg=f"{reader} {key}")
