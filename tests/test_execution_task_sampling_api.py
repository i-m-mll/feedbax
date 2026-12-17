from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
import os
import subprocess
import sys

import jax
import numpy as np
import pytest
from fastapi.testclient import TestClient

from feedbax.examples import load_shipped_projects
from feedbax.host.io import JAX_CACHE_ENV
from feedbax.web.app import create_app
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.hang import HANG_SECONDS
from tests.support.trial_replay import trial_rows
from tests.support.document_task_parity import model_payload, pair_model, example
from feedbax.contracts.expression_values import LENGTH, CallValue, NameValue, ValueBase, ValueType
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.objective_document import ObjectiveDocument, ObjectiveTerm, StoredObjectiveDocument
from feedbax.contracts.project import Project
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID, StoredTaskDocument
from feedbax.contracts.window import Window, WindowEpoch
from feedbax.execution.trial_draw import DRAWS
from feedbax.execution.trial_resolution import PAIRS, pair_trial_source
from feedbax.expression_builtins import register_builtins
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.planner.compile_counts import counting
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.checked_runs import whole_train_runs
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project
from tests.support.saved_project import save_project


@pytest.fixture
def expression_functions():
    registry = FunctionRegistry()
    register_builtins(registry)
    registry.seal()
    return registry


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(projects_dir=tmp_path)) as test_client:
        yield test_client


def authored_preview(kind, expression_functions):
    interface, _ = pair_model()
    document, _ = example(kind, expression_functions, interface=interface)
    return {
        "model": model_payload(),
        "task": document.model_dump(mode="json"),
        "input_bindings": {"task-input": "target_pos"},
        "seed": 17,
        "count": 4,
    }


@pytest.mark.parametrize("kind", ["simple", "delayed", "stabilization"])
def test_sample_task_trials_returns_the_authored_trial(client, expression_functions, kind):
    payload = authored_preview(kind, expression_functions)
    first = client.post("/api/execution/task-trials/sample", json=payload)
    second = client.post("/api/execution/task-trials/sample", json=payload)
    assert first.status_code == second.status_code == 200, first.text
    result = first.json()
    assert result == second.json()
    assert result["task"] == kind
    assert result["n_steps"] == 80
    assert len(trial_rows(result["drawn"])) == 4
    trial = trial_rows(result["drawn"])[0]
    assert len(trial["inputs"]["target_pos"]) == result["n_steps"]
    assert list(trial["inits"].values()) == [trial["variables"]["start"]]
    assert trial["timeline"][0]["start"] == 0
    assert trial["timeline"][-1]["end"] == result["n_steps"]


_SAMPLE_WITH_MONITORING = """
from collections import Counter
import json
import os
import sys

import jax.monitoring
from fastapi.testclient import TestClient

from feedbax.tasks.document import DocumentTask
from feedbax.web.app import create_studio_app

if os.environ.get("DRAW_LITERALS_AS_CONSTANTS"):
    DocumentTask.field_literals = {}
events = Counter()
cache = "/jax/compilation_cache/"
jax.monitoring.register_event_listener(lambda name, **_: events.update([name]))
drawn = []
with TestClient(create_studio_app()) as studio:
    for payload in json.load(sys.stdin):
        for seed in (17, 41):
            events.clear()
            response = studio.post("/api/execution/task-trials/sample", json=payload | {"seed": seed})
            response.raise_for_status()
            drawn.append({
                "trials": response.json()["drawn"],
                **{name: events[cache + event] for name, event in (
                    ("programs", "compile_requests_use_cache"), ("hits", "cache_hits"), ("misses", "cache_misses"),
                )},
            })
print(json.dumps(drawn))
"""


@pytest.mark.real_process("A new process must find the programs an earlier one compiled in JAX's cache on disk.")
def test_a_draw_is_compiled_once_for_every_seed_and_process(tmp_path, expression_functions):
    """Caught: a draw compiled again for another seed, or in a new process, because its program differs between
    processes or is not kept on disk."""
    cache = tmp_path / "cache"
    project = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    trial = project["steps"]["train"]["base"]["inline"]["trial_documents"]
    model, task, objective = (
        project["documents"][trial[role]["document"]]["payload"] for role in ("model", "task", "objective")
    )
    list(task["epochs"].values())[-1]["end"] = {
        "kind": "until", "condition": "norm(outputs.command) > 1e9", "limit": "20 st",
    }
    until = {
        "model": StoredModelDocument.model_validate(model).lower().model_dump(mode="json"),
        "task": StoredTaskDocument.model_validate(task).lower().model_dump(mode="json"),
        "objective": StoredObjectiveDocument.model_validate(objective).lower().model_dump(mode="json"),
        "input_bindings": trial.get("input_bindings", {}), "count": 4,
    }

    def drawn(process: int):
        result = subprocess.run(
            [sys.executable, "-c", _SAMPLE_WITH_MONITORING],
            input=json.dumps([authored_preview("delayed", expression_functions), until]),
            env=os.environ | {
                "FEEDBAX_WEB_DATA": str(tmp_path / f"web-{process}"),
                "FEEDBAX_HOST_ROOT": str(tmp_path / f"host-{process}"),
                JAX_CACHE_ENV: str(cache), "PYTHONHASHSEED": str(process),
            },
            capture_output=True, text=True, timeout=HANG_SECONDS,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout.splitlines()[-1])

    first, again = drawn(1), drawn(2)
    for made, loaded in ((first[index], again[index]) for index in (0, 2)):
        assert made["misses"] and made["programs"] == made["hits"] + made["misses"], made
        assert (loaded["misses"], loaded["hits"]) == (0, made["programs"]), loaded
    assert all(draw["programs"] == 0 for draws in (first, again) for draw in draws[1::2])
    assert [draw["trials"] for draw in again] == [draw["trials"] for draw in first]
    assert first[0]["trials"] != first[1]["trials"]


def _edited_tasks(base):
    """The Task with one number of a variable's draw edited, with one number of a signal edited, and with a variable
    added to a signal's expression."""
    number, signal, structure = (deepcopy(base) for _ in range(3))
    number["task"]["variables"][0]["value"]["args"][0]["args"][0]["value"] += 0.1
    next(item for item in signal["task"]["signals"] if item["id"] == "fixation")["cells"][0]["value"]["value"] = 0.5
    cell = next(item for item in structure["task"]["signals"] if item["id"] == "target_pos")["cells"][0]
    cell["value"] = {
        "kind": "call", "function": "add", "kwargs": {},
        "args": [{"kind": "name", "reference": "target"}, {"kind": "name", "reference": "start"}],
    }
    return number, signal, structure


@pytest.mark.real_process("A new process must find the programs an earlier one compiled in JAX's cache on disk.")
def test_an_edit_to_a_number_of_a_task_draws_with_the_program_it_had(tmp_path, expression_functions):
    """Caught: a number of a Task that returns to the draw's program as a constant, so that an edit to it compiles a
    program no cache holds; a field given the literals of another; a structural edit that finds a program of the
    Task before it."""
    base = authored_preview("delayed", expression_functions)
    payloads = [base, *_edited_tasks(base)]

    def drawn(name: str, **env):
        result = subprocess.run(
            [sys.executable, "-c", _SAMPLE_WITH_MONITORING], input=json.dumps(payloads),
            env=os.environ | {
                "FEEDBAX_WEB_DATA": str(tmp_path / f"web-{name}"), "FEEDBAX_HOST_ROOT": str(tmp_path / f"host-{name}"),
                JAX_CACHE_ENV: str(tmp_path / f"cache-{name}"), **env,
            },
            capture_output=True, text=True, timeout=HANG_SECONDS,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout.splitlines()[-1])[::2]

    given, constants = drawn("given"), drawn("constants", DRAW_LITERALS_AS_CONSTANTS="1")
    first, *numbers, structure = given
    assert first["misses"] and first["programs"] == first["hits"] + first["misses"], first
    for edit in numbers:
        assert (edit["misses"], edit["hits"]) == (0, edit["programs"]) and edit["programs"], edit
    one_draw = numbers[0]["programs"]
    assert (structure["misses"], structure["hits"], structure["programs"]) == (one_draw, 0, one_draw), structure
    assert [draw["trials"] for draw in given] == [draw["trials"] for draw in constants]
    assert len({json.dumps(draw["trials"]) for draw in given}) == len(given)


# Catches an aggregate that counts every trial as in an epoch whose end is drawn (or none), and percentiles taken over
# steps where the signal is absent.
def test_aggregate_of_delayed_reaches_shares_the_drawn_epoch(client, expression_functions):
    payload = authored_preview("delayed", expression_functions) | {"count": 64, "seed": 0, "aggregate": True}
    response = client.post("/api/execution/task-trials/sample", json=payload)
    assert response.status_code == 200, response.text
    drawn = response.json()["drawn"]
    assert drawn["kind"] == "aggregate"
    hold = next(epoch["share"] for epoch in drawn["epochs"] if epoch["epoch"] == "hold")
    assert hold[:5] == [1.0] * 5
    assert all(0 < share < 1 for share in hold[6:14])
    assert hold[14:] == [0.0] * (len(hold) - 14)
    target = drawn["signals"]["target_pos"]
    absent = [step for step, share in enumerate(target["presence"]) if share == 0]
    assert absent and all(target["percentiles"][step] is None for step in absent)
    present = target["percentiles"][-1]
    assert len(present) == 2 and all(low <= high for component in present for low, high in zip(component, component[1:]))
    catch = drawn["variables"]["catch"]
    assert (catch["least"], catch["greatest"]) == (False, True)


def test_preview_returns_active_samples_at_the_source_intervention_address(client, expression_functions):
    payload = authored_preview("delayed", expression_functions) | {"nominal": True}
    owner = {"kind": "port", "end": {"owner": "inputs", "port": "task-input"}}
    address = ModelAddress.model_validate({
        "composites": [], "element": {"kind": "attachment", "id": "pulse", "parent": owner},
    }).to_text()
    payload["model"]["interior"]["attachments"] = {"sources": {"task-input": [{
        "kind": "intervention", "id": "pulse", "operation": "add", "operands": {"value": {"kind": "value", "value": [0.1, 0.0]}},
        "window": {"spans": [{
            "kind": "interval", "start": {
                "anchor": {"kind": "epoch", "epoch": "move", "edge": "start"},
                "offset": {"value": 2, "unit": "st"},
            }, "end": {"offset": {"value": 0.03, "unit": "s"}},
        }]},
    }]}}
    response = client.post("/api/execution/task-trials/sample", json=payload)
    assert response.status_code == 200, response.text
    (trial,) = trial_rows(response.json()["drawn"])
    first = next(epoch["start"] for epoch in trial["timeline"] if epoch["epoch"] == "move") + 2
    assert np.flatnonzero(trial["intervention_windows"][address]).tolist() == list(range(first, first + 3))


def test_a_saved_evaluate_sample_uses_its_own_window(tmp_path):
    from tests.support.model_documents import read_changed_model

    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["steps"]["late"] = managed_evaluation_step("train")
    owner = {"composites": [], "element": {"kind": "wire", "id": "drive"}}
    read_changed_model(raw, "late", [{
        "op": "add", "after": None,
        "address": owner | {"element": {"kind": "attachment", "parent": owner["element"], "id": "pulse"}},
        "attachment": {
            "kind": "intervention", "operation": "add", "operands": {"value": {"kind": "value", "value": "vector(0.5, 0)"}},
            "window": {"spans": [{
                "kind": "interval",
                "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": "0.2 s"},
                "end": {"offset": "2 st"},
            }]},
        },
    }], base="point-mass", components=new_application_registry_bundle().components)
    save_project(ProjectFolderService(tmp_path, application_registries()).root / "timed", Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path)) as studio:
        revision = studio.post("/api/projects/timed/op/readProject", json={}).json()["revision"]
        body = {
            "project_id": "timed", "revision": revision,
            "run": {"variant": "default", "step": "late", "row": "default"}, "nominal": True,
        }
        route = "/api/execution/task-trials/sample"
        sampled = studio.post(route, json=body)
        assert sampled.status_code == 200, sampled.text
        assert studio.post(route, json=body | {"revision": "0" * 64}).status_code == 409
    trial, = trial_rows(sampled.json()["drawn"])
    address = ModelAddress.model_validate(owner | {
        "element": {"kind": "attachment", "id": "pulse", "parent": owner["element"]},
    }).to_text()
    assert np.flatnonzero(trial["intervention_windows"][address]).tolist() == [20, 21]


def test_a_binding_problem_does_not_hide_the_trial(client, expression_functions):
    payload = authored_preview("simple", expression_functions)
    payload["input_bindings"] = {"task-input": "target_vel"}
    response = client.post("/api/execution/task-trials/sample", json=payload)
    assert response.status_code == 200, response.text
    trial = trial_rows(response.json()["drawn"])[0]
    assert trial["inputs"]["target_pos"]


def test_a_link_to_a_missing_model_field_does_not_hide_the_trial(client, expression_functions):
    payload = authored_preview("delayed", expression_functions)
    missing = ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": "missing"}, "path": ["position"]},
    }).to_text()
    payload["task"]["links"].append({"model_field": missing, "variable": "start"})
    response = client.post("/api/execution/task-trials/sample", json=payload)
    assert response.status_code == 200, response.text
    trial = trial_rows(response.json()["drawn"])[0]
    assert list(trial["inits"].values()) == [trial["variables"]["start"]]
    assert missing not in trial["inits"]


def test_preview_marks_the_model_period_without_an_http_error(client, expression_functions):
    payload = authored_preview("delayed", expression_functions)
    del payload["model"]["step_seconds"]
    response = client.post("/api/execution/task-trials/sample", json=payload)
    assert response.status_code == 200, response.text
    drawn = response.json()["drawn"]
    assert drawn["kind"] == "problems"
    assert drawn["problems"][0]["path"] == ["model", "step_seconds"]


def test_delayed_reaches_term_applies_where_move_and_target_overlap(client, expression_functions):
    payload = authored_preview("delayed", expression_functions)
    measure = CallValue(function="sqnorm", args=(NameValue(reference="target_pos"),))
    measure_type = ValueType(base=ValueBase.REAL, dimensions=LENGTH.raised(2))
    payload["objective"] = ObjectiveDocument(id="reach", terms=(
        ObjectiveTerm(id="target", measure=measure, measure_type=measure_type, window=Window(spans=(WindowEpoch(kind="epoch", epoch="move"),))),
        ObjectiveTerm(id="absent", measure=measure, measure_type=measure_type, window=Window(spans=(WindowEpoch(kind="epoch", epoch="hold"),))),
    )).model_dump(mode="json")
    response = client.post("/api/execution/task-trials/sample", json=payload)
    assert response.status_code == 200, response.text
    trial = trial_rows(response.json()["drawn"])[0]
    (move,) = [cue for cue in trial["timeline"] if cue["epoch"] == "move"]
    expected = [present and move["start"] <= step < move["end"]
                for step, present in enumerate(trial["present"]["target_pos"])]
    assert any(expected) and not all(expected)
    np.testing.assert_array_equal(trial["terms"]["target"]["steps"], expected)
    assert trial["terms"]["target"]["covered"]
    assert not any(trial["terms"]["absent"]["steps"])
    assert not trial["terms"]["absent"]["covered"]


def test_nominal_trial_uses_representative_values_and_the_same_task_timeline(client, expression_functions):
    """The nominal trial must keep its values and bars when the sampler controls change."""
    payload = authored_preview("delayed", expression_functions) | {"nominal": True}
    response = client.post("/api/execution/task-trials/sample", json=payload)
    changed_controls = client.post("/api/execution/task-trials/sample", json=payload | {"seed": 2, "count": 10})
    assert response.status_code == changed_controls.status_code == 200, response.text
    assert response.json() == changed_controls.json()
    (trial,) = trial_rows(response.json()["drawn"])
    assert trial["id"] == "nominal"
    assert trial["variables"]["start"] == pytest.approx([0.05, 0.075])
    assert trial["variables"]["catch"] is False
    assert [(cue["epoch"], cue["start"], cue["end"]) for cue in trial["timeline"]] == [
        ("hold", 0, 10), ("cue", 10, 25), ("move", 25, 80),
    ]
    assert trial["present"]["target_pos"] == [False] * 10 + [True] * 70


@pytest.mark.parametrize("kind", ["simple-reaches", "delayed-reaches"])
def test_shipped_nominal_reach_has_a_target_apart_from_the_hand(client, kind):
    """Relate must have distinct hand and target positions in the first trial Studio draws."""
    documents = load_shipped_projects()["point-mass-reaching"].documents
    model = StoredModelDocument.model_validate(documents["point-mass"].payload).lower()
    task = StoredTaskDocument.model_validate(documents[f"{kind}-task"].payload).lower()
    response = client.post("/api/execution/task-trials/sample", json={
        "model": model.model_dump(mode="json"),
        "task": task.model_dump(mode="json"),
        "input_bindings": {"target_pos": "target_pos"},
        "nominal": True, "seed": 0, "count": 1,
    })
    assert response.status_code == 200, response.text
    (trial,) = trial_rows(response.json()["drawn"])
    start, target = (trial["variables"][name] for name in ("start", "target"))
    assert start != pytest.approx(target)
    assert list(trial["inits"].values()) == [start]


def test_term_preview_distinguishes_compile_problem_from_empty_window(client, expression_functions):
    """A term with a bad measure type must be marked even if its shelf row has no bars."""
    payload = authored_preview("delayed", expression_functions) | {"count": 2}
    measure = CallValue(function="sqnorm", args=(NameValue(reference="target_pos"),))
    payload["objective"] = ObjectiveDocument(id="reach", terms=(
        ObjectiveTerm(id="bad-measure", measure=measure, window=Window(spans=(WindowEpoch(kind="epoch", epoch="move"),))),
        ObjectiveTerm(
            id="valid-without-coverage", measure=measure, window=Window(spans=(WindowEpoch(kind="epoch", epoch="hold"),)),
            measure_type=ValueType(base=ValueBase.REAL, dimensions=LENGTH.raised(2)),
        ),
    )).model_dump(mode="json")

    for controls in ({}, {"nominal": True}, {"aggregate": True}):
        response = client.post("/api/execution/task-trials/sample", json=payload | controls)
        assert response.status_code == 200, response.text
        drawn = response.json()["drawn"]
        records = [drawn] if drawn["kind"] == "aggregate" else trial_rows(drawn)
        for record in records:
            broken = record["terms"]["bad-measure"]
            absent = record["terms"]["valid-without-coverage"]
            assert not any(broken["steps"]) and not any(absent["steps"])
            assert not broken["covered"] and not absent["covered"]
            (problem,) = broken["problems"]
            assert problem["code"] == "unit_mismatch"
            assert problem["path"][:4] == ["objective", "terms", "bad-measure", "measure"]
            assert absent["problems"] == []


@contextmanager
def drawing():
    """Count the traces and XLA compiles made while the block runs, and the Models and Tasks paired."""
    counts = Counter()

    def record(event, _seconds, **_):
        if event in ("/jax/core/compile/jaxpr_trace_duration", "/jax/core/compile/backend_compile_duration"):
            counts[event.rsplit("/", 1)[-1]] += 1

    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        with counting(pair_trial_source) as paired:
            yield counts
    finally:
        jax.monitoring.unregister_event_duration_listener(record)
    if pairs := paired["pair_trial_source"].calls:
        counts["pairs"] = pairs


@pytest.mark.parametrize("reads_model", [False, True], ids=["fixed", "until"])
@pytest.mark.parametrize("controls", [{"nominal": True}, {"seed": 3, "count": 2}], ids=["nominal", "drawn"])
def test_steps_that_share_a_task_draw_it_for_the_traces_of_one(tmp_path, reads_model, controls):
    """Caught: a sample traced or compiled again for a repeat, or for another step of the same Task, Model and Objective,
    or one request that pairs its Model and Task more than once."""
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    (task,) = (document for document in raw["documents"].values() if document["schema"] == STORED_TASK_DOCUMENT_SCHEMA_ID)
    if reads_model:
        epoch = list(task["payload"]["epochs"].values())[-1]
        epoch["end"] = {"kind": "until", "condition": "norm(outputs.command) > 1e9", "limit": "20 st"}
    for number, rate in enumerate((0.002, 0.003)):
        other = raw["steps"][f"train-{number}"] = deepcopy(raw["steps"]["train"])
        other["base"]["inline"]["settings"]["optimizer"]["learning_rate"] = {"type": "constant_schedule", "value": rate}
    raw["steps"]["evaluate"] = managed_evaluation_step("train")
    save_project(ProjectFolderService(tmp_path, application_registries()).root / "shared", Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path)) as studio:
        revision = studio.post("/api/projects/shared/op/readProject", json={}).json()["revision"]
        whole_train_runs(studio, "shared", revision)

        def draw(step):
            with drawing() as counts:
                response = studio.post("/api/execution/task-trials/sample", json={
                    "project_id": "shared", "revision": revision,
                    "run": {"variant": "default", "step": step, "row": "default"}, **controls,
                })
            assert response.status_code == 200, response.text
            assert response.json()["drawn"]["kind"] == "trials", response.json()["drawn"]
            return response.json()["drawn"], counts

        DRAWS.clear()
        PAIRS.clear()
        first, cold = draw("train")
        assert cold["pairs"] == 1 and cold["jaxpr_trace_duration"] and cold["backend_compile_duration"], cold
        for step in ("train", "train-0", "train-1"):
            assert draw(step) == (first, Counter())
        PAIRS.clear()
        assert draw("evaluate")[1]["pairs"] == 1
