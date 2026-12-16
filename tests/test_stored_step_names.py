"""What the step labels of a result that nothing planned states any more name, read from its stored request."""

from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.step_numbers import STEP_LABELS
from feedbax.planner.project_plan import LabelName, ProjectPlan
from feedbax.planner.stored_step_names import Maker, RemovedName, stored_step_names
from feedbax.result_accounts import ResultView
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.commands import command_on
from tests.support.host import wait_until
from tests.support.journey import code_installed, journey_definition, project_id
from tests.support.journey_rows import _element_reader, _step_label_readers
from tests.support.list_inputs import two_model_definition
from tests.support.map_dims import MASSES
from tests.support.project_files import changing
from tests.support.saved_project import save_project

pytest_plugins = ["tests.support.journey_rows"]


@pytest.fixture
def planned(journey_code, tmp_path, monkeypatch) -> Callable[..., ProjectPlan]:
    """The plan of the journey project with its readers of step labels: stacks of stacks, mapped operations, swept
    readers of them, and Best and synthesized subjects; each edited first."""
    code_installed(monkeypatch)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())

    def plan(name: str, *edits: Callable[[dict], None]) -> ProjectPlan:
        definition = journey_definition(kept=True)
        for edit in (_element_reader, _step_label_readers, *edits):
            edit(definition)
        save_project(folders.root / name, Project.model_validate(definition))
        return folders.read_plan(name, revision=None).plan

    return plan


def _names(plan: ProjectPlan, before: ProjectPlan) -> dict:
    """For each light request of ``before``, its own names and those ``plan`` gives them from its stored form."""
    def inputs(request):
        return decode_request(before.requests[request], before.documents.__getitem__).inputs

    made = {}
    for run in before.runs:
        made.setdefault(run.request_id, set()).add(Maker(run.key.variant, run.key.step))
    for key, element in before.elements.items():
        made.setdefault(element.request_id, set()).add(Maker(key.run.variant, key.run.step, key.name))
    return {
        key: (node.step_names._names, stored_step_names(
            plan, inputs(node.request_id), read_inputs=inputs,
            made_at=lambda requests: {request: made[request] for request in requests},
        )._names)
        for key, node in before.light_requests.items() if node.kind != "report"
    }


def _every_train(definition: dict) -> None:
    for step in ("train", "train_b"):
        definition["steps"][step]["base"]["inline"]["training_config"]["batch_size"] = 3


def test_a_request_names_its_step_labels_alike_planned_and_stored(planned):
    """Caught: a number is followed to another member's step, or one that came with a member's dataset has no name."""
    plan = planned("project")
    assert not plan.diagnostics, plan.diagnostics
    names = _names(plan, plan)
    assert {label for own, _ in names.values() for label, _ in own} == STEP_LABELS
    for key, (own, stored) in names.items():
        assert stored == own, key


def test_a_request_the_plan_no_longer_has_names_the_steps_that_made_what_it_read(planned):
    """Caught: after every Train changes, a label of an earlier result has no name or another step's."""
    before, after = planned("before"), planned("after", _every_train)
    trained = {run.request_id for run in before.runs if run.key.step in {"train", "train_b", "conditions"}}
    assert trained.isdisjoint(after.requests)
    for key, (own, stored) in _names(after, before).items():
        assert stored == own, key


def _without_second_train(definition: dict) -> None:
    for step in ("train_b", "best"):
        del definition["steps"][step]
    definition["steps"]["conditions"]["inputs"]["subject"].pop()


def test_only_the_labels_of_a_removed_step_lose_their_name(planned):
    """Caught: a removed step's label is shown as another step, or takes a remaining step's name with it."""
    before, after = planned("before"), planned("after", _without_second_train)
    removed = 0
    for key, (own, stored) in _names(after, before).items():
        assert stored.keys() == own.keys()
        for number, name in own.items():
            if name.key == "train_b":
                removed += 1
                assert isinstance(stored[number], RemovedName) and stored[number].kind == "step", (key, number)
            else:
                assert stored[number] == name, (key, number)
        assert len({name for name in stored.values() if isinstance(name, RemovedName)}) <= 1, key
    assert removed


def test_a_previous_result_shows_step_labels_and_a_current_one_reads_no_request(inline_host, tmp_path, monkeypatch):
    """Caught: the previous result of an Analyze whose inputs changed shows a label as a number; the label of a removed
    step is a number or a key; a current result's labels cost a read of a stored request."""
    inline_host.policy(compute=2, light=2)
    definition = two_model_definition(MASSES)
    del definition["steps"]["report"]
    steps = definition["steps"]
    steps["conditions"]["label"], steps["conditions_b"]["label"] = "First", "Second"
    steps["train"]["label"], steps["train_b"]["label"] = "Plain", "Rated"
    steps["train_b"]["sweep"]["axes"]["rate"]["values"].pop("low")
    for train in ("train", "train_b"):
        steps[train]["base"]["inline"]["training_config"]["n_batches"] = 1
    projects = tmp_path / "projects"
    folder = save_project(projects / "previous", Project.model_validate(definition))
    assert command_on(inline_host, projects, "run", folder, "--start-long")[0] == 0

    read = []
    read_request = ResultView.read_request
    monkeypatch.setattr(ResultView, "read_request", lambda view, request: read.append(request) or read_request(view, request))

    with ExitStack() as stack:
        client = stack.enter_context(TestClient(create_app(projects_dir=projects, automatic_run="off", host=inline_host)))
        service = client.app.state.project_plan
        project = project_id(folder)
        wait_until(lambda: all(job["outcome"] for job in inline_host.jobs(project=project)))

        def history():
            view = service.read(project, revision=None)
            (element,) = (history for key, history in view.light.items() if getattr(key, "name", None) == "align")
            return view.settled.revision, element

        def labels(revision, result):
            read.clear()
            descriptor = service.operation_dataset(project, revision, result.job_id, "velocity")
            return {
                name: list(dict.fromkeys(map(repr, descriptor.coords[name].inline_values)))
                for name in ("source", "model")
            }

        def save(edited: dict) -> None:
            gone = [path for path in (folder / "steps").iterdir() if path.stem not in edited["steps"]]
            with changing(*gone):
                for path in gone:
                    path.unlink()
            save_project(folder, Project.model_validate(edited))

        revision, element = history()
        result = element.result
        named = {"source": ["'First'", "'Second'"], "model": ["'Plain'", "'Rated'"]}
        assert labels(revision, result) == named and not read

        changed = deepcopy(definition)
        for step in ("conditions", "conditions_b"):
            changed["steps"][step]["base"]["inline"]["params"]["seed"] = 99
        save(changed)
        revision, element = history()
        assert element.result is None and element.previous.job_id == result.job_id
        assert labels(revision, element.previous) == named and read

        del changed["steps"]["conditions_b"], changed["steps"]["train_b"]
        changed["steps"]["conditions"]["inputs"]["subject"].pop()
        changed["steps"]["analyze"]["inputs"]["states"].pop()
        save(changed)
        revision, element = history()
        assert element.previous.job_id == result.job_id
        assert labels(revision, element.previous) == {
            "source": ["'First'", repr({"removed": "step", "number": 2})],
            "model": ["'Plain'", repr({"removed": "step", "number": 1})],
        }
