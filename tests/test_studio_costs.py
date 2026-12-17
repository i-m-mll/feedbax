"""What Studio's requests cost, counted on one project at two sizes, so a cost that grows with the project fails.

A count does not depend on the machine's load. The cost of a cold open is checked in `tests/test_studio_budgets.py`.
"""

from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial, reduce, wraps
import gc
import io
import json
import logging
from operator import getitem
import os
import pickle
import re
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest
from pydantic import BaseModel

from feedbax.persistence.liveness import Days
from tests.support.store_opens import opened as _opened
from feedbax.analysis.operations import RegisteredOperation
from feedbax.compiler.model_document import COMPLETED
from feedbax.compiler.model_signals import model_wire_paths
from feedbax.contracts._request_codec import encode
from feedbax.contracts.request_specs import TrialDocuments
from feedbax.contracts.jobs import JobStatus
from feedbax.contracts.model_address import _address_text
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.analysis_document import StepInput
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.expression_check import CHECKED
from feedbax.contracts.identity import content_digest
from feedbax.contracts.expression_text import _parsed_stored_text, parse_stored_expression
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.project import Project
from feedbax.contracts.studio_project import StudioProjectFilePatch, StudioProjectPatchBatch
from feedbax.contracts.train_guard import Guard
from feedbax.contracts.project_resolution import StepTemplate, compose_step
from feedbax.contracts.task_document import ValidationTrial, Variable
from feedbax.contracts.request_identity import decode_request, encode_request, restore_encoded_spec
from feedbax.execution.trial_resolution import PAIRED_TASKS, PAIRS
from feedbax.expression_compile import COMPILED
from feedbax.home import WEB_DATA_VARIABLE
from feedbax.host.client import HostClient
from feedbax.jobs import PlanJobAttempt, PlanJobAttempts
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.compile_counts import UNDIGESTED, Derivation, Target, counting, distinct_arguments
from feedbax.planner.project_analyze import lower_analyze
from feedbax.planner.project_plan import ProjectPlan, compile_project, row_inputs
from feedbax.planner.trial_names import trial_labels
from feedbax.project_folder import _SAVED_PLAN_CACHE_SIZE, ProjectFolder, SavedPlanMemo
from feedbax.result_accounts import EvaluationDetail
from feedbax.web.app import create_app
from feedbax.web.services.figure_choices import figure_port
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import step_trials
from feedbax.web.services.value_lists import ValueLists
from tests.support.hang import HANG_SECONDS
from tests.support.host import job_row, wait_until, stream_start
from tests.support.object_memo import forget_read_objects, in_host_process
from tests.support.checked_runs import whole_train_runs
from tests.support.compile_projects import analyzed_model, kept_runs, repeated_report, shared_rows
from tests.support.device_number import boot
from tests.support.kept_values import kept_groups
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project
from tests.support.populated_project import NAME, SMALL, clone
from tests.support.project_files import changing
from tests.support.studio_costs import URL, _plan, studio
from tests.support.studio_costs import absent_host  # noqa: F401 -- autouse pytest fixture
from tests.support.saved_project import save_project
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.validity.admission import LONG_RUN_THRESHOLD
from tests.support.application_registry import application_registries
from tests.support.plan_steps import subscribed_steps
from tests.support.refusals import placed
from tests.support.commands import command
from tests.support.silent_files import silent_backend_files

pytestmark = pytest.mark.count

LARGE = 2 * SMALL
"""The larger size compared: a cost that grows with the project doubles between the two."""


def _row(step: str) -> dict:
    return {"variant": "default", "step": step, "row": "default"}


_COMPILE_WORK = (compose_step, StepTemplate.resolve, lower_analyze, encode_request)


@contextmanager
def _compiled(composed: Counter[str] | None = None) -> Iterator[Counter[str]]:
    """Count the steps composed, rows resolved, Analyze rows lowered and requests encoded while the block runs.

    A call counts by the code it ran, whatever name its caller imported the function by. ``composed`` also counts the
    compositions by step.
    """
    work: Counter[str] = Counter()
    by_step = Derivation(compose_step, key=lambda arguments: arguments["step"])
    with counting(by_step, *_COMPILE_WORK[1:]) as counts:
        yield work
    work.update({name.rsplit(".", 1)[-1]: count.calls for name, count in counts.derivations.items() if count.calls})
    if composed is not None:
        composed.update(counts["compose_step"].inputs)


def _saved_results(window: dict, steps: int) -> list[dict]:
    """The project's saved results, every one of them current."""
    results = [
        *(row["result"] for row in window["evaluations"]),
        *(request["result"] for element in window["analysis_elements"] for request in element["requests"]),
        *(row["light"]["result"] for row in window["rows"] if row["key"]["step"].startswith("report-")),
    ]
    assert len(window["steps"]) == steps and not window["problems"]
    assert len(results) == 8 * (steps // 5)
    assert {result["validity"]["state"] for result in results} == {"current"}
    return results


def test_a_repeated_plan_read_compiles_nothing_and_opens_no_object(tmp_path, monkeypatch):
    """Caught: each plan read takes seconds, since it compiles the project or reads every saved result again.

    A plan read may open validity records, pinned Trains and loaded models each time. This project has none, so
    each object it has belongs to a saved result. A repeat that does no work does none at any size.
    """
    steps = SMALL
    with studio(tmp_path, steps) as (client, store, revision):
        with _compiled() as first_work, _opened(store, monkeypatch) as first_opened:
            first = _plan(client, revision)
        _saved_results(first, steps)
        assert first_work.keys() == {function.__name__ for function in _COMPILE_WORK} and first_opened

        with _compiled() as work, _opened(store, monkeypatch) as opened:
            assert _plan(client, revision) == first
    assert (dict(work), opened.total()) == ({}, 0)


def test_a_repeated_plan_read_decodes_no_request_of_an_evaluate(tmp_path, monkeypatch):
    """Caught: each plan read decodes every Evaluate's request and its Train's, or loses why one cannot run.

    Decoding a request encodes it again, so the encodes count it. The saved project's Evaluates read no Train.
    """
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    refused = managed_evaluation_step("train")
    refused["base"]["inline"]["evaluation_type"] = "test.unavailable"
    raw["steps"] |= {f"evaluate-{index}": managed_evaluation_step("train") for index in range(3)} | {"refused": refused}
    root = tmp_path / "projects" / NAME
    save_project(root, Project.model_validate(raw), name=NAME)
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    with TestClient(create_app(projects_dir=root.parent, automatic_run="off")) as client:
        revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
        first = _plan(client, revision)
        assert len(first["evaluations"]) == 4
        assert ("refused", "/evaluation_type") in {(placed(problem, "step"), placed(problem, "path")) for problem in first["problems"]}
        with _compiled() as work:
            assert _plan(client, revision) == first
    assert dict(work) == {}


def test_a_results_check_of_evaluate_rows_decodes_no_request(tmp_path, monkeypatch):
    """Caught: checking the saved results of k Evaluate rows decodes each row's request to find its Model, which the
    plan holds; or a row whose request cannot run loses its Problem, or states it twice."""
    import feedbax.persistence.canonical_evaluate as canonical_evaluate
    import feedbax.web.services.project_plan as project_plan

    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    refused = managed_evaluation_step("train")
    refused["base"]["inline"]["evaluation_type"] = "test.unavailable"
    raw["steps"] |= {f"evaluate-{index}": managed_evaluation_step("train") for index in range(3)} | {"refused": refused}
    root = tmp_path / "projects" / NAME
    save_project(root, Project.model_validate(raw))
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    decoded: Counter[str] = Counter()
    decode = canonical_evaluate.decode_rollout_request

    def counted(request_id, raw):
        decoded[request_id] += 1
        return decode(request_id, raw)

    monkeypatch.setattr(canonical_evaluate, "decode_rollout_request", counted)
    monkeypatch.setattr(project_plan, "decode_rollout_request", counted)
    with TestClient(create_app(projects_dir=root.parent, automatic_run="off")) as client:
        plan = _plan(client, client.post(URL + "/op/readProject", json={}).json()["revision"])
    assert len(plan["evaluations"]) == 4 and not decoded, decoded
    problems = [(placed(problem, "step"), placed(problem, "path")) for problem in plan["problems"] if placed(problem, "step") == "refused"]
    assert problems == [("refused", "/evaluation_type")], problems


_STEP_READS = {
    "train-form": ("op/readTrainAuthoring", "train-0", 1),
    "task": ("op/readTrialAuthoring", "train-0", 1),
    "conditions": ("op/readTrialAuthoring", "evaluate-0", 1),
    "analysis": ("op/readAnalyzeAuthoring", "wide-analysis-0", 3),
}
"""Each read's route, its step, and the number of requests that step makes."""


@pytest.mark.parametrize("read", _STEP_READS)
def test_the_first_read_of_a_step_compiles_at_most_that_step_at_either_size(read, tmp_path, monkeypatch):
    """Caught: selecting a step waits for the project's other steps to be compiled again."""
    path, step, requests = _STEP_READS[read]
    resolves = 2 if read == "train-form" else 1  # The form resolves its own step besides its run.
    composed, calls = {SMALL: Counter(), LARGE: Counter()}, {}
    for steps in (SMALL, LARGE):
        with studio(tmp_path / str(steps), steps) as (client, _, revision):
            _plan(client, revision)
            if read == "analysis":
                # The read opens its producer's result, whose detail checks re-encode its request; that is not compile.
                shown = client.post(f"{URL}/run-details", json={"revision": revision, "keys": [_row("evaluate-0")]})
                assert shown.status_code == 200, shown.text
            with _compiled(composed[steps]) as work:
                response = client.post(f"{URL}/{path}", json={
                    "revision": revision, ("key" if path.endswith("AnalyzeAuthoring") else "run"): _row(step),
                } | ({"step": step} if path.endswith("readTrainAuthoring") else {}))
            assert response.status_code == 200, response.text
        assert work["resolve"] <= resolves, work
        assert work["lower_analyze"] <= (read == "analysis") and work["encode_request"] <= requests, work
        assert composed[steps].keys() <= {step}, composed
        calls[steps] = work
    assert calls[SMALL] == calls[LARGE]


def test_a_field_edit_reads_the_saved_plan_once(tmp_path, monkeypatch):
    """Caught: an edit waits for every input of the saved plan to be read again, once for each part of its check."""
    reads = []
    read_plan = ProjectFolder.read_plan
    monkeypatch.setattr(ProjectFolder, "read_plan", lambda *args, **kwargs: reads.append(1) or read_plan(*args, **kwargs))
    with studio(tmp_path, SMALL) as (client, _, revision):
        _plan(client, revision)
        reads.clear()
        response = client.post(f"{URL}/op/readTrainFields", json={
            "step": "train-0",
            "revision": revision, "run": _row("train-0"), "field": "/seed", "edit": {"kind": "text", "text": "7"},
        })
    assert response.status_code == 200 and response.json()["files"], response.text
    assert len(reads) == 1


def test_the_first_figure_read_opens_only_that_figures_result_at_either_size(tmp_path, monkeypatch):
    """Caught: a figure waits for every saved result of the project to be read."""
    others, opens = {}, {}
    for steps in (SMALL, LARGE):
        with studio(tmp_path / f"shown-{steps}", steps) as (client, _, revision):
            window = _plan(client, revision)
            _saved_results(window, steps)
            (url,) = {
                request["result"]["products"]["figure"]
                for element in window["analysis_elements"]
                if element["kind"] == "render" and element["key"]["step"] == "velocity-analysis-0"
                for request in element["requests"]
            }
        job = url.split("/")[-3]

        with studio(tmp_path / f"read-{steps}", steps) as (client, store, _):
            attempts = SuccessView(ImmutableArtifactBlobProvider(store)).attempt_refs()
            receipts = {ref.sha256 for ref in attempts.values()}
            assert len(receipts) == 7 * (steps // 5)
            with _opened(store, monkeypatch) as opened:
                # A copy has an id of its own, and the name that both copies have also selects it.
                response = client.get(f"{URL}/light-results/{url.split('/light-results/')[1]}")
            assert response.status_code == 200 and response.json()["data"], response.text
        own = attempts[job].sha256
        assert own in opened
        others[steps], opens[steps] = len(opened.keys() & receipts - {own}), opened.total()
    assert others == {SMALL: 0, LARGE: 0} and opens[SMALL] == opens[LARGE], (others, opens)


@pytest.mark.parametrize("file", ("report.html", "plotly.min.js"))
def test_a_report_file_compiles_nothing_and_opens_each_object_once_whatever_the_rest_and_history(
    file, tmp_path, monkeypatch,
):
    """Caught: a Report's page or script waits for the plan to compile, or for saved results other than its own.

    Varies the rest of the project (the Report asked for is always `report-0`) and its history (revisions saved and
    read before the one the file is served at).
    """
    from tests.support.populated_project import populated_project

    opens = {}
    for steps, revisions in ((SMALL, 1), (LARGE, 1), (SMALL, 10)):
        root = tmp_path / f"{steps}-{revisions}"
        with studio(root, steps) as (client, store, revision):
            project, seen = populated_project(steps), {revision}
            for number in range(1, revisions):
                project.steps["train-0"].label = f"Train 0, saved {number}"
                save_project(root / NAME, project)
                revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
                _plan(client, revision)
                seen.add(revision)
            assert len(seen) == revisions
            window = _plan(client, revision)
            (report,) = (
                row["light"]["result"]["products"]["report"] for row in window["rows"]
                if row["key"]["step"] == "report-0"
            )
            with _compiled() as work, _opened(store, monkeypatch) as opened:
                response = client.get(report.replace("report.html", file))
            assert response.status_code == 200 and response.content, response.text
            assert dict(work) == {} and set(opened.values()) == {1}, (work, opened)
            opens[steps, revisions] = opened.total()
    assert len(set(opens.values())) == 1, opens


_MODEL_WORK = (
    "feedbax.component_registry.registry:ComponentRegistry.resolve_component_spec",
    "feedbax.compiler.model_document:_lower_model_document",
    "feedbax.compiler.resolution:_Completion.__init__",
    "feedbax.contracts.stored_model:StoredModelDocument.lower",
    "feedbax.compiler.set_fields:_Union.entry",
    "feedbax.contracts.member_family:family_selections",
    "feedbax.planner.trial_names:trial_name_parts",
)


def _model_work(first_compile, entries: int, rows: int) -> dict[str, int]:
    from feedbax.planner.project_plan import compile_project
    from tests.support.compile_projects import set_entries

    project = set_entries(entries, rows)
    first_compile()
    with counting(*_MODEL_WORK) as counts:
        plan = compile_project(project, application_registries())
    assert not plan.diagnostics, plan.diagnostics
    return {name.rsplit(".", 1)[-1]: count.calls for name, count in counts.derivations.items()}


def test_an_evaluates_set_entries_and_rows_share_the_model_set_and_trial_names_they_change(first_compile):
    """Rows resolve their shared Model, lower their shared Set and name their trials once; an entry adds the resolution
    of its own components, its own lowering and its own family selections, and no row or entry repeats the rest."""
    _model_work(first_compile, 1, 1)
    two, four, eight = (_model_work(first_compile, entries, 1) for entries in (2, 4, 8))
    assert _model_work(first_compile, 2, 4) == two
    for name in ("_lower_model_document", "__init__", "trial_name_parts"):
        assert four[name] == eight[name] == two[name], (name, two, four, eight)
    assert (two["entry"], four["entry"], eight["entry"]) == (2, 4, 8)
    for name in ("resolve_component_spec", "family_selections"):
        each = (four[name] - two[name]) / 2
        assert eight[name] - four[name] == 4 * each, (name, two, four, eight)


def test_runs_that_put_a_set_in_trials_share_its_lowering_and_the_others_do_no_set_work(first_compile):
    """Caught: a Set an axis value puts in trials is lowered again for each run that uses it, or a run without it lowers
    the Model and names its trials apart from the runs that use it."""
    from feedbax.planner.project_plan import compile_project
    from tests.support.compile_projects import patched_set_entries

    def work(rows: int) -> dict[str, int]:
        first_compile()
        project = patched_set_entries(2, rows)
        with counting(*_MODEL_WORK) as counts:
            plan = compile_project(project, application_registries())
        assert not plan.diagnostics, plan.diagnostics
        return {name.rsplit(".", 1)[-1]: count.calls for name, count in counts.derivations.items()}

    work(1)  # The first compile in a process resolves components that no later one does.
    one, four = work(1), work(4)
    assert one == four, (one, four)
    assert one["entry"] == 2, one


def test_listed_model_documents_are_lowered_once_each_whatever_the_runs_that_read_them(first_compile):
    """Caught: an Evaluate over listed Model documents lowers a document again for each run that reads it, or compiles
    the step more than once."""
    from feedbax.planner.project_plan import compile_project
    from tests.support.compile_projects import listed_subjects

    def work(rows: int) -> dict[str, int]:
        first_compile()
        project = listed_subjects(rows)
        with counting(*_MODEL_WORK, _STEP_COMPILES) as counts:
            plan = compile_project(project, application_registries())
        assert not plan.diagnostics, plan.diagnostics
        assert len(plan.runs) == 2 * rows
        return {name.rsplit(".", 1)[-1]: count.calls for name, count in counts.derivations.items()}

    one, four = work(1), work(4)
    assert one["compile_step"] == four["compile_step"] == 1
    assert one["_lower_model_document"] == 2, one
    # Each run still finds its Model's anchored outputs again (`rollout_places`), as every document-subject run does.
    del one["resolve_component_spec"], four["resolve_component_spec"]
    assert one == four, (one, four)


_INTERFACE_WORK = (
    "feedbax.compiler.model_document:_resolved_interface",
    "feedbax.compiler.model_signals:resolve_model_signals",
    "feedbax.tasks.document:compile_task",
    "feedbax.compiler.graph_schema:validate_graph_connection_schema",
    "feedbax.planner.project_plan:_evaluation_field_port",
)
"""What reads a Model's interface, and never the rest of it."""
_PLACEMENT = "feedbax.compiler.set_fields:lower_trial_sets"
"""Reads the wires a Set's entries change and the components they name."""


def _swept_models(masses: int, *, widths: tuple[int, ...] = (2,), steps: int = 1) -> Project:
    """`many_models` over ``masses``, its Model given a component `spare` whose number of inputs is ``widths``."""
    from tests.support.compile_projects import many_models

    raw = many_models(steps, 1, 1, masses).model_dump(mode="json", by_alias=True, exclude_unset=True)
    interior = raw["documents"]["point-mass"]["payload"]["interior"]
    interior["components"]["spare"] = {
        "kind": "leaf", "label": "Spare", "type": "feedbax.Concatenate", "fields": {"n_inputs": 2},
    }
    for port in ("in_0", "in_1"):
        interior["wires"][f"spare-{port}"] = {
            "source": {"owner": "component", "component": "cell", "port": "output"},
            "target": {"owner": "component", "component": "spare", "port": port},
        }
    raw["steps"]["evaluate-0"]["sweep"]["axes"]["width"] = {
        "path": "{component.spare.fields.n_inputs}", "values": list(widths),
    }
    return Project.model_validate(raw)


def test_a_model_number_repeats_no_work_on_the_interface_and_a_port_count_repeats_it_once(first_compile):
    """Caught: what reads a Model's interface, or places a Set in its trials, is keyed on the whole Model, so each
    number in it repeats the work; or a value that changes the ports is taken for one that does not.

    Varies the values asked for, the project's other Evaluates and the revisions compiled before.
    """
    def work(project: Project, *earlier: Project) -> dict[str, int]:
        first_compile()
        for revision in earlier:
            compile_project(revision, application_registries())
        with counting(*_INTERFACE_WORK, _PLACEMENT) as counts:
            plan = compile_project(project, application_registries())
        assert not plan.diagnostics, plan.diagnostics
        return {name.rsplit(".", 1)[-1]: count.calls for name, count in counts.derivations.items()}

    one = work(_swept_models(1))
    assert all(one.values()), one
    assert work(_swept_models(4)) == one
    assert work(_swept_models(4, steps=3)) == one
    # Every compile checks its graphs and states its steps' fields again, once; the rest is kept from an earlier one.
    again = work(_swept_models(2), _swept_models(1))
    assert again == {name: int(name in ("validate_graph_connection_schema", "_evaluation_field_port")) for name in one}
    assert work(_swept_models(4), _swept_models(1), _swept_models(2), _swept_models(3)) == again
    # `spare` is no component an entry names, so the placement does not read its ports.
    wider = {name: calls + (name != "lower_trial_sets") for name, calls in one.items()}
    assert work(_swept_models(1, widths=(2, 3))) == wider
    assert work(_swept_models(4, widths=(2, 3))) == wider


_EXPRESSION_WORK = (
    "feedbax.contracts.expression_text:_parsed_stored_text",
    "feedbax.contracts.expression_check:check",
    "feedbax.expression_compile:compile_expression",
)


def test_a_compile_parses_checks_and_compiles_each_expression_once_whatever_its_rows():
    """Caught: rows that share a Task and Objective parse, check or compile the same expression again, or a parse is
    copied for each use."""
    compile_project(shared_rows(1), application_registries())
    work = {}
    for rows in (2, 5):
        _parsed_stored_text.cache_clear()
        CHECKED.clear()
        COMPILED.clear()
        PAIRS.clear()
        PAIRED_TASKS.clear()
        with counting(*_EXPRESSION_WORK) as counts:
            compile_project(shared_rows(rows), application_registries())
        work[rows] = {name: count.calls for name, count in counts.derivations.items()}
    assert work[2] == work[5] and all(work[2].values()), work
    assert parse_stored_expression("a + 1").value is parse_stored_expression("a + 1").value


def test_rows_that_share_a_model_walk_it_for_its_identity_once_whatever_their_number():
    """Caught: the Model a row encodes or pairs is rebuilt for each row, or cannot keep its identity, so every row walks
    its content again."""
    def project(rows: int) -> Project:
        project = shared_rows(rows)
        return project.model_copy(update={"steps": {
            name: step for name, step in project.steps.items() if name in ("train", "conditions")
        }})

    compile_project(project(1), application_registries())
    walks = {}
    for rows in (2, 5):
        COMPLETED.clear()
        PAIRS.clear()
        model_walks = Derivation("feedbax.contracts.identity:_walked", key=lambda arguments: arguments["kind"])
        with counting(model_walks) as counts:
            compile_project(project(rows), application_registries())
        walks[rows] = counts["_walked"].inputs[ModelDocument]
    assert walks[2] == walks[5], walks


_SHARED_MEMBERS = ("GraphSpec", "ComponentSpec", "WireSpec", "ModelDocument", "TaskDocument", "ScopedValue", "CallValue")
"""What a row's memo keys reach through the documents and scopes every row shares."""


def test_rows_that_share_their_documents_walk_them_and_their_scopes_for_keys_once_whatever_their_number(first_compile):
    """Caught: a graph, Task, Model or scope of names that every row keys is rebuilt or left unfrozen, so each row walks
    its content again."""
    def kind(arguments) -> str:
        return arguments["kind"].__name__

    # Builds the application's registries, which a compile does not repeat.
    compile_project(shared_rows(1), application_registries())
    walks = {
        rows: _compile_cold(partial(shared_rows, rows), first_compile, Derivation("feedbax.contracts.identity:_walked", key=kind))
        ["_walked"].inputs
        for rows in (2, 5)
    }
    assert all(walks[2][name] for name in _SHARED_MEMBERS), walks[2]
    assert {name: walks[5][name] for name in _SHARED_MEMBERS} == {name: walks[2][name] for name in _SHARED_MEMBERS}


_STEP_COMPILES = Derivation("feedbax.planner.project_plan:_Compiler.compile_step", key=lambda arguments: arguments["name"])


def test_a_step_that_keeps_some_runs_of_its_base_does_work_only_for_the_runs_it_keeps(first_compile):
    """Caught: a base rule that composes or compiles a step again, or resolves, lowers or encodes the runs it drops,
    including the base's optional runs the step does not take."""
    def kept(arguments) -> bool:
        spec = arguments.get("spec")
        return getattr(getattr(spec, "training_config", None), "n_batches", None) == 7

    def work(rows: int, copies: int = 0) -> Counter[str]:
        counts = _compile_cold(
            partial(kept_runs, rows, copies), first_compile, Derivation(compose_step, key=lambda arguments: arguments["step"]), _STEP_COMPILES,
            Derivation(StepTemplate.resolve, key=lambda arguments: arguments["self"].name),
            Derivation(lower_analyze), Derivation(encode_request, key=kept),
        )
        assert dict(counts["compose_step"].inputs) == dict(counts["_Compiler.compile_step"].inputs) == dict.fromkeys(
            kept_runs(rows, copies).steps, 1,
        )
        return Counter({
            "resolve": counts["StepTemplate.resolve"].inputs["kept"], "lower_analyze": counts["lower_analyze"].calls,
            "encode_request": counts["encode_request"].inputs[True],
        })

    small, large = work(SMALL), work(LARGE)
    assert small["resolve"] and small["encode_request"], small
    assert large == small
    assert work(SMALL, copies=LARGE) == small


def test_an_update_axis_on_some_subjects_selects_once_per_update_whatever_their_runs(first_compile):
    """Caught: a run that reads another checkpoint selects its role's members again for each run, rather than once
    for each update its axis writes, or the axis compiles its step more than once."""
    from tests.support.list_inputs import checkpointed, two_model_definition

    def work(rates: int) -> Counter[str]:
        definition = checkpointed(two_model_definition())
        definition["steps"]["train_b"]["sweep"]["axes"]["rate"] = {
            "path": "settings.optimizer.learning_rate.value", "values": [0.001 * (1 + rate) for rate in range(rates)],
        }
        del definition["steps"]["conditions"]["inputs"]["subject"][1]["where"]
        definition["steps"]["analyze"]["inputs"]["states"] = [{"step": "conditions", "where": {"rule": "without update"}}]
        definition["steps"]["conditions"]["sweep"]["axes"]["update"] = {
            "optional": True, "where": {"rule": "model=train_b"}, "checkpoint_rule": [{"at": 2}, {"at": 4}],
        }
        counts = _compile_cold(
            partial(Project.model_validate, definition), first_compile, _STEP_COMPILES,
            Derivation("feedbax.planner.project_plan:_Compiler.select_input", key=lambda arguments: arguments["name"]),
        )
        return Counter({
            name: counts[name].inputs["conditions"] for name in ("_Compiler.compile_step", "_Compiler.select_input")
        })

    one, four = work(1), work(4)
    assert one == four, (one, four)
    assert one == Counter({"_Compiler.compile_step": 1, "_Compiler.select_input": 3}), one


def test_a_repeated_report_block_is_one_request_however_many_runs_it_draws(first_compile):
    """Caught: a repeated block that selects its role once per run, or makes a Report request per value."""
    def report(arguments) -> bool:
        return type(arguments.get("spec")).__name__ == "ReportRequestSpec"

    def work(rows: int) -> Counter[str]:
        counts = _compile_cold(
            partial(repeated_report, rows), first_compile, _STEP_COMPILES, Derivation(encode_request, key=report),
            Derivation("feedbax.planner.project_plan:_Compiler.select_input", key=lambda arguments: arguments["name"]),
        )
        plan = compile_project(repeated_report(rows), application_registries())
        (run,) = (run for run in plan.runs if run.kind == "report")
        assert len(run.repeated["velocity_summary"]) == rows
        return Counter({
            "compile_step": counts["_Compiler.compile_step"].inputs["report"],
            "encode_request": counts["encode_request"].inputs[True],
            "select_input": counts["_Compiler.select_input"].inputs["report"],
        })

    small, large = work(SMALL), work(LARGE)
    assert small == Counter({"compile_step": 1, "encode_request": 1, "select_input": 1}), small
    assert large == small


def test_step_family_advice_composes_each_step_once_and_compares_only_steps_that_could_share_an_anchor():
    """Caught: the step advices compose the project's steps again each, or the followable search compares every
    pair of steps of a kind rather than those reading one producer through one input or sweeping one axis."""
    from feedbax.bin.family_advice import _related, step_family_advice
    from feedbax.bin.label_advice import redundant_label_advice
    from tests.support.followed_bindings import _member, read_family

    raw = read_family()
    for name in ("one", "two"):
        _member(raw, name, {"kind": "loaded_model", "source": {"document": f"model-{name}"}}, "calibration-low")
        del raw["steps"][name]["inputs"]["budget"]
    project = Project.model_validate(raw)
    regions = StoredRegionRegistries(application_registries())
    by_step = Derivation(compose_step, key=lambda arguments: arguments["step"])
    by_pair = Derivation(_related, key=lambda arguments: frozenset((arguments["a"], arguments["b"])))
    with counting(by_step, by_pair) as counts:
        step_family_advice(project, regions)
        redundant_label_advice(project)
    assert dict(counts["compose_step"].inputs) == dict.fromkeys(project.steps, 1)
    assert set(counts["_related"].inputs) == {
        frozenset(("low", "high")), frozenset(("low", "side")), frozenset(("high", "side")),
    }


def _branching_folder(root: Path) -> tuple[ProjectFolder, str]:
    """`branching()` saved as the project ``branching`` under ``root``, and a folder service over ``root``."""
    from tests.support.compile_projects import branching

    save_project(root / "branching", branching())
    return ProjectFolder(root, application_registries()), "branching"


def test_asking_for_one_step_compiles_the_steps_it_reads_and_then_each_step_once(tmp_path):
    """Caught: a request for one step waits for steps it does not read, or the compile after it repeats a step."""
    from tests.support.compile_projects import BRANCHES, CHAIN

    folders, project = _branching_folder(tmp_path)
    revision = folders.read(project).revision
    with counting(_STEP_COMPILES) as counts:
        asked = folders.read_plan(project, revision=revision, steps={("default", CHAIN[-1])}).plan
        whole = folders.read_plan(project, revision=revision).plan
    assert {step for _, step in asked.steps} == set(CHAIN)
    assert {step for _, step in whole.steps} == {*CHAIN, "wide", *(step for branch in BRANCHES for step in branch)}
    assert dict(counts["_Compiler.compile_step"].inputs) == dict.fromkeys((step for _, step in whole.steps), 1)


def test_a_resume_compiles_its_runs_step_and_the_steps_it_reads_whatever_the_rest_and_history(tmp_path, monkeypatch):
    """Caught: a Resume compiled the whole saved Plan to find the row that holds its attempt's request.

    Varies the rest of the project (the Resume asked for is always of `train`, which reads no step) and its history
    (revisions saved and read before the one resumed at). The Resume is refused once its run is read; what it compiled
    by then is all a Resume compiles, since `JobService.resume` is given the run and reads no plan.
    """
    from feedbax.host.client import HostClient
    from feedbax.job_requests import JobConflict
    from feedbax.jobs import JobService
    from feedbax.planner.compile_session import CompileSession
    from tests.support.compile_projects import BRANCHES, branching

    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    asked: list = []

    def refused(self, run, job_id, token, **options):
        asked.append(run)
        raise JobConflict("Counted.")

    monkeypatch.setattr(JobService, "resume", refused)
    # The attempt has no job here, so it is the saved row's, not a side run's.
    monkeypatch.setattr(HostClient, "jobs", lambda self, **query: [])
    compiled = {}
    for rest, revisions in (("chain", 1), ("branching", 1), ("chain", 3)):
        root = tmp_path / f"{rest}-{revisions}" / "projects"
        project = branching()
        if rest == "chain":
            for step in ("wide", *(step for branch in BRANCHES for step in branch)):
                del project.steps[step]
        save_project(root / "branching", project)
        monkeypatch.setenv(WEB_DATA_VARIABLE, str(root.parent / "home"))
        with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
            for number in range(revisions):
                project.steps["train"].label = f"Train, saved {number}"
                save_project(root / "branching", project)
                assert client.post("/api/projects/branching/op/readProject", json={}).status_code == 200
                client.app.state.project_folders.read_plan("branching", revision=None)
            project.steps["train"].label = "Train, resumed"
            save_project(root / "branching", project)
            with counting(_STEP_COMPILES) as counts:
                response = client.post("/api/projects/branching/jobs/attempt/resume", json={
                    "run": _row("train"), "token": "resume",
                })
            assert response.status_code == 409, response.text
        compiled[rest, revisions] = dict(counts["_Compiler.compile_step"].inputs)
    assert [run.request.startswith("train:") for run in asked] == [True] * 3
    assert set(map(str, compiled.values())) == {str({"train": 1})}, compiled


def test_a_request_being_answered_holds_the_background_compile_and_its_end_resumes_it(tmp_path, monkeypatch):
    """Caught: a step that nothing waits for starts while a request is being answered, so every request is slowed for
    its length; or the background compile does not continue when the request ends; or the app does not count a
    request until its response starts."""
    from queue import Queue

    from feedbax.planner.compile_session import HELD, CompileSession, answering, _requests
    from tests.support.compile_projects import CHAIN

    folders, project = _branching_folder(tmp_path)
    revision = folders.read(project).revision
    decided: Queue = Queue()
    next_step = CompileSession._next
    monkeypatch.setattr(CompileSession, "_next", lambda self: decided.put(found := next_step(self)) or found)
    with counting(_STEP_COMPILES) as counts:
        with answering():
            folders.read_plan(project, revision=revision, steps={("default", CHAIN[-1])})
            while (found := decided.get(timeout=HANG_SECONDS)) in {("default", step) for step in CHAIN}:
                pass
            assert found is HELD
            assert set(counts["_Compiler.compile_step"].inputs) == set(CHAIN)
        whole = folders.read_plan(project, revision=revision).plan
    assert dict(counts["_Compiler.compile_step"].inputs) == dict.fromkeys((step for _, step in whole.steps), 1)

    app = create_app(projects_dir=tmp_path / "projects", automatic_run="off")
    app.get("/answering")(lambda: _requests.count)
    with TestClient(app) as client:
        assert client.get("/answering").json() == 1
    assert _requests.count == 0


@pytest.mark.parametrize("gone", (0, 5, 50))
def test_a_read_whose_client_goes_while_it_is_queued_starts_no_handler_and_a_write_always_runs(gone):
    """Caught: the reads of pages a window has left run before those of the page it shows; a read that still has its
    client is dropped; or a write is held behind the reads, or dropped."""
    import asyncio
    from threading import Event

    from fastapi import APIRouter, FastAPI

    from feedbax.keeping import READS_AT_ONCE
    from feedbax.web.boundary import CLIENT_GONE
    from feedbax.web.reads import StudioRoute, read
    from tests.support.asgi_client import Asked, until

    app, router, release = FastAPI(), APIRouter(route_class=StudioRoute), Event()
    started: list[str] = []
    written: list[str] = []

    @router.get("/read/{name}")
    @read
    def reading(name: str) -> None:
        started.append(name)
        assert release.wait(HANG_SECONDS)

    @router.post("/write")
    def write() -> None:
        written.append("started")
        assert release.wait(HANG_SECONDS)
        written.append("done")

    app.include_router(router)

    async def ask() -> None:
        running = [Asked(app, f"/read/running-{number}") for number in range(READS_AT_ONCE)]
        await until(lambda: len(started) == READS_AT_ONCE)
        left = [Asked(app, f"/read/left-{number}") for number in range(gone)]
        shown = [Asked(app, f"/read/shown-{number}") for number in range(2)]
        writing = Asked(app, "/write", "POST")
        await until(lambda: written)
        for each in (*left, writing):
            each.leave()
        assert [await each.ended() for each in left] == [CLIENT_GONE] * gone
        release.set()
        assert [await each.ended() for each in (*running, *shown, writing)] == [200] * (READS_AT_ONCE + 3)

    try:
        asyncio.run(ask())
    finally:
        release.set()
    assert sorted(started) == sorted([*(f"running-{number}" for number in range(READS_AT_ONCE)), "shown-0", "shown-1"])
    assert written == ["started", "done"]


def test_a_batch_of_statuses_starts_once_no_read_computes(tmp_path, monkeypatch):
    """Caught: the statuses of a whole project are read beside the reads of the page a window shows."""
    from threading import Event

    from feedbax.keeping import Read
    from feedbax.web.services import project_plan

    order: list[str] = []
    held, checked = Event(), Event()
    wait = project_plan.wait_for_reads
    monkeypatch.setattr(project_plan, "wait_for_reads", lambda ended: held.set() or wait(ended))
    check_steps = project_plan.ProjectPlanService._check_steps

    def checking(*args, **kwargs):
        order.append("statuses")
        try:
            check_steps(*args, **kwargs)
        finally:
            checked.set()

    monkeypatch.setattr(project_plan.ProjectPlanService, "_check_steps", checking)
    with studio(tmp_path, SMALL) as (client, _, revision):
        computing = Read(lambda: None)
        computing.ask()
        try:
            assert client.get(f"{URL}/train-runs", params={"revision": revision}).status_code == 200
            assert held.wait(HANG_SECONDS)
            order.append("read")
        finally:
            computing.end()
        assert checked.wait(HANG_SECONDS)
    assert order[:2] == ["read", "statuses"]


def test_a_train_runs_read_dropped_at_any_wait_starts_no_check_and_the_next_read_checks_every_step(tmp_path, monkeypatch):
    """Caught: a read whose client has gone ends at a wait, of the project's lock or one added later, after it has
    marked the check as being drained, so no later read starts it and the revision's statuses stay pending for good; or
    the automatic runs a dropped read asked for are never admitted, or are admitted twice."""
    from feedbax import keeping, phases
    from feedbax.jobs import AutomaticRuns
    from feedbax.web.boundary import CLIENT_GONE

    admitted: list = []
    waits: list[None] = []
    leaves_at = 0
    given_up = phases.permit_given_up

    @contextmanager
    def leaving(*, drops: bool) -> Iterator[None]:
        with given_up(drops=drops):
            if (read := keeping._read.get()) is not None:
                waits.append(None)
                if len(waits) == leaves_at:
                    read.leave()
            yield

    with studio(tmp_path, SMALL) as (client, _, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        service = client.app.state.project_plan
        monkeypatch.setattr(service.jobs, "choose_automatic_runs", lambda settled, attempts, reads, steps=None: (
            AutomaticRuns(tuple(run.key for run in settled.plan.runs_of(steps)))
        ))
        monkeypatch.setattr(service.jobs, "admit_automatic", lambda folders, settled, runs: admitted.extend(runs.keys))
        plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
        # Only a check that finds compiled steps is marked as being drained by the read.
        wait_until(lambda: any(set(plan.steps) <= set(kept.published) for kept in service._structures.values()))
        monkeypatch.setattr(phases, "permit_given_up", leaving)

        def status() -> int:
            waits.clear()
            return client.get(f"{URL}/train-runs", params={"revision": revision}).status_code

        # Each read's client goes at one wait later than the last's, until a read ends before that wait: it is answered.
        leaves_at = 1
        while (answered := status()) == CLIENT_GONE:
            assert all(kept.check is None for kept in service._structures.values()), f"wait {leaves_at}"
            leaves_at += 1
        assert answered == 200 and leaves_at > 1

        def checked() -> bool:
            kept = service._shown[project]
            return bool(kept.order) and set(kept.order) <= kept.checked.keys() and _drained(client)

        wait_until(checked)
    assert Counter(admitted) == Counter(run.key for run in plan.runs_of(None))


_TRAINED = "trained-pairs"
"""The xdist group of the tests that read the trained projects, so that one worker trains them."""


@pytest.fixture(scope="module")
def _trained_once(module_inline_host, tmp_path_factory) -> Path:
    """The projects of trained pairs (`tests.support.trained_pairs`) the module's tests read, each Train with a
    checkpoint at every update: in `small`, two pairs of 3 updates; in `large`, three pairs of 12 updates, the first
    run again, stopped and resumed twice, with its Evaluate run again."""
    from tests.support.trained_pairs import trained_pairs

    root = tmp_path_factory.mktemp("trained")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("JAX_PLATFORMS", "cpu")
        trained_pairs(root / "small", module_inline_host, pairs=2, history=False, updates=3, every=1)
        trained_pairs(root / "large", module_inline_host, pairs=3, history=True, updates=12, every=1)
    return root


@pytest.fixture
def trained(_trained_once, inline_host, monkeypatch) -> tuple[Path, Path]:
    """The folders of the small and the large project of trained pairs, read through the Host that ran them; a test
    changes neither. A copy is another project, whose runs that Host does not know."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    return _trained_once / "small", _trained_once / "large"


@pytest.mark.xdist_group(_TRAINED)
def test_the_read_after_an_update_gives_way_before_each_result(trained, monkeypatch, inline_host):
    """Caught: the read after an update reads every result of a step while a window waits."""
    from feedbax.desktop.read_again import read_again
    from feedbax.planner import compile_session
    from tests.support.commands import backend
    from tests.support.trained_pairs import NAME as PAIRS

    small, _ = trained
    gave_way: list[None] = []
    quiet = compile_session.wait_for_quiet
    monkeypatch.setattr(compile_session, "wait_for_quiet", lambda ended: gave_way.append(None) or quiet(ended))
    with backend(small, host=inline_host) as state:
        state.project_plan.read(PAIRS, revision=None)
        assert not gave_way, "a read that something asked for waits for nothing"
        read_again(state, PAIRS)
    results = steps = 4
    between_steps = steps + 2
    assert len(gave_way) >= between_steps + results


def test_a_model_field_read_compiles_its_step_and_an_edit_that_asks_for_users_compiles_the_variants(tmp_path, monkeypatch):
    """Caught: an edit that chooses between a document and a document based on it reads its users from a plan that
    lacks some of the variant's steps, or a Model field read waits for steps other than its own."""
    from feedbax.contracts.model_address import ModelAddress
    from feedbax.planner.compile_session import CompileSession

    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    fit = raw["steps"]["fit"] = raw["steps"].pop("train")
    raw["steps"]["other"] = deepcopy(fit)
    raw["sweep"] = {"rows": {"base": {}, "compare": {"from": "base", "patches": {
        "steps.fit.base.inline.training_config.n_batches": {"value": 3},
    }}}}
    root = tmp_path / "projects" / NAME
    save_project(root, Project.model_validate(raw), name=NAME)
    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    # The saved revision's compile session, not the previews an edit compiles of its candidates.
    by_step = Derivation("feedbax.planner.compile_session:CompileSession._step", key=lambda arguments: arguments["at"])
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    with TestClient(create_app(projects_dir=root.parent, automatic_run="off")) as client:
        revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
        row = client.app.state.project_folders.read_plan(NAME, revision=revision, steps={("compare", "fit")}).plan
        row = next(planned.key.row for planned in row.rows if (planned.key.variant, planned.key.step) == ("compare", "fit"))
        owner = {"composites": [], "element": {"kind": "component", "id": "plant"}}
        field = ModelAddress.model_validate(owner | {"element": {
            "kind": "field", "parent": owner["element"], "path": ["fields", "mass"],
        }})
        body = {
            "revision": revision, "run": {"variant": "compare", "step": "fit", "row": row},
            "document": fit["base"]["inline"]["trial_documents"]["model"]["document"], "owner": owner,
        }
        with counting(by_step) as read:
            assert client.post(f"{URL}/op/readModelFields", json=body).status_code == 200
        with counting(by_step) as edited:
            narrowed = client.post(f"{URL}/op/readModelFields", json=body | {
                "address": field.model_dump(mode="json"), "edit": {"kind": "text", "text": "3"}, "chosen_steps": ["fit"],
            })
            assert narrowed.status_code == 200, narrowed.text
    assert dict(read["CompileSession._step"].inputs) == {}
    # The users are read from every step of the run's variant; the store choice reads only the steps naming what
    # each store changes, all of them in that variant.
    assert dict(edited["CompileSession._step"].inputs) == {("compare", "other"): 1}
    choices = {item["kind"]: item for item in narrowed.json()["store_choices"]}
    assert choices["selected_readers"]["steps"] == ["fit"]


def test_a_new_revision_compiles_only_the_step_it_changed(tmp_path):
    """Caught: an edit to one step compiles the project's other steps again."""
    from tests.support.compile_projects import branching

    folders, project = _branching_folder(tmp_path)
    folders.read_plan(project, revision=folders.read(project).revision)
    edited = branching()
    edited.steps["alone"].label = "Alone, renamed"
    save_project(tmp_path / project, edited)
    revision = folders.read(project).revision
    by_step = Derivation(compose_step, key=lambda arguments: arguments["step"])
    with counting(by_step) as counts:
        plan = folders.read_plan(project, revision=revision).plan
    assert plan.steps["default", "alone"].label == "Alone, renamed"
    assert dict(counts["compose_step"].inputs) == {"alone": 1}


def test_one_session_compiles_a_project_and_its_states_alive_stay_within_the_memos_bound_however_many_revisions_are_saved(
    tmp_path,
):
    """Caught: a state keeps the state it advanced from, or each revision starts a session, so a backend's memory grows
    with every revision saved."""
    from feedbax.planner.compile_session import CompileState
    from tests.support.compile_projects import branching

    folders, project = _branching_folder(tmp_path)
    edited = branching()
    for number in range(3 * _SAVED_PLAN_CACHE_SIZE):
        edited.steps["alone"].label = f"Alone {number}"
        save_project(tmp_path / project, edited)
        folders.read_plan(project, revision=folders.read(project).revision)
    # A cancelled session's thread holds it until the step it is compiling ends.
    for thread in threading.enumerate():
        if thread.name == "compile-session":
            thread.join(HANG_SECONDS)
    gc.collect()
    (session,) = folders._sessions._open
    alive = [item for item in gc.get_objects() if isinstance(item, CompileState) and item._session is session]
    assert len(alive) <= _SAVED_PLAN_CACHE_SIZE


def test_a_first_compile_collects_only_new_objects_and_a_compile_of_an_edit_collects_older_ones(tmp_path, monkeypatch):
    """Caught: a project's first compile walks again what it has kept, at a cost that grows with the square of the
    project; or the compiles of saved edits never free the results they replace, so a backend's memory grows."""
    from feedbax.planner import collection
    from feedbax.planner.project_plan import _Compiler
    from tests.support.compile_projects import branching

    wait_until(lambda: not collection._from_nothing)
    stepping = threading.local()
    collected: list[int] = []

    def seen(phase: str, info: dict[str, int]) -> None:
        if phase == "start" and getattr(stepping, "now", False):
            collected.append(info["generation"])

    compile_step = _Compiler.compile_step

    def watched(*arguments):
        outer, stepping.now = getattr(stepping, "now", False), True
        try:
            return compile_step(*arguments)
        finally:
            stepping.now = outer

    monkeypatch.setattr(_Compiler, "compile_step", watched)
    monkeypatch.setattr(collection, "_YOUNG_THRESHOLD", 100)
    usual = gc.get_threshold()
    gc.set_threshold(100, 10, 10)
    gc.callbacks.append(seen)
    try:
        folders, project = _branching_folder(tmp_path)
        folders.read_plan(project, revision=folders.read(project).revision)
        first = Counter(collected)
        wait_until(lambda: not collection._from_nothing)
        collected.clear()
        edited = branching()
        edited.steps["train"].base.inline["seed"] = 5
        save_project(tmp_path / project, edited)
        folders.read_plan(project, revision=folders.read(project).revision)
        wait_until(lambda: not collection._from_nothing)
    finally:
        gc.callbacks.remove(seen)
        gc.set_threshold(*usual)
    assert first[0] > 11 and first.keys() == {0}
    assert Counter(collected).keys() > {0}


def test_the_identity_table_follows_the_models_alive_however_many_revisions_are_saved(tmp_path):
    """Caught: every model keyed stays held by the identity table, so a backend's memory grows with each revision saved."""
    from feedbax.contracts import identity
    from tests.support.compile_projects import branching

    folders, project = _branching_folder(tmp_path)
    edited = branching()
    held = []
    for number in range(4 * _SAVED_PLAN_CACHE_SIZE):
        edited.steps["alone"].label = f"Alone {number}"
        save_project(tmp_path / project, edited)
        folders.read_plan(project, revision=folders.read(project).revision)
        if number in (2 * _SAVED_PLAN_CACHE_SIZE, 4 * _SAVED_PLAN_CACHE_SIZE - 1):
            gc.collect()
            held.append(len(identity._MODELS))
    assert held[1] == held[0]


def test_every_table_a_backend_keeps_by_content_is_as_large_after_twice_the_edits(tmp_path, monkeypatch):
    """Caught: an entry of an identity table, or of what a session's compiles share, outlives the value, request or step
    it is about, so a backend's memory grows with each edit that makes a new request or reads another Train
    from the Store."""
    from feedbax._recent import forget_every_recent
    from feedbax.contracts import identity
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.effective_success import Product, TerminalTrainSubject
    from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
    from feedbax.contracts.project_resolution import TerminalTrainSource
    from feedbax.contracts.request_refs import ContentRef
    from tests.support.compile_projects import branching
    from tests.support.populated_project import evaluate_step

    folders, project = _branching_folder(tmp_path)
    edited = branching()
    planned = compile_project(edited, application_registries())
    (train,) = (run for run in planned.runs if run.key.step == "train")
    trained = decode_request(planned.requests[train.request_id], planned.documents.__getitem__).spec
    digest = "a" * 64
    subject = TerminalTrainSubject(receipt=ContentObjectRef((digest, 1)), model=Product(
        name="model", content=ContentRef(sha256=digest, size=1, media_type=MODEL_TREE_MEDIA_TYPE, tree=True),
    ))
    monkeypatch.setattr(
        "feedbax.project_folder.terminal_train_reader", lambda _store: lambda run: TerminalTrainSource(run, subject, trained),
    )
    del planned, train
    held = []
    for number in range(4 * _SAVED_PLAN_CACHE_SIZE):
        edited.steps["train"].base.inline["seed"] = 10 + number
        edited.steps["stored"] = Project.model_validate({"documents": {}, "steps": {
            "stored": evaluate_step("Stored", 0, {"run": f"train:{number:064x}"}),
        }}).steps["stored"]
        save_project(tmp_path / project, edited)
        read = folders.read_plan(project, revision=folders.read(project).revision)
        # The thread that compiled holds the revision it compiled last until it ends, and a later step removes the
        # entries of the outputs collected before it.
        wait_until(lambda: not any(thread.name == "compile-session" for thread in threading.enumerate()))
        gc.collect()
        if number in (2 * _SAVED_PLAN_CACHE_SIZE, 4 * _SAVED_PLAN_CACHE_SIZE - 1):
            # What a `Recent` keeps ends by its own size.
            forget_every_recent()
            gc.collect()
            assert len(folders.plan_memo(read.project_id).states) == _SAVED_PLAN_CACHE_SIZE
            shared = folders.plan_memo(read.project_id)._shared
            held.append({
                **{name: len(getattr(identity, name)) for name in ("_MODELS", "_SHARED", "_READS")},
                **{name: len(getattr(shared, name)) for name in ("requests", "documents", "decoded_specs")},
                **{f"edges.{name}": len(index) for name, index in vars(shared.edges).items()},
                "asked": len(read.plan.requests),
            })
            assert not [row for row in read.plan.rows if row.problems]
    assert held[1] == held[0]
    assert held[0]["edges.terminals"] > 1
    assert held[0]["requests"] > held[0]["asked"]
    folders.close()


_DOCUMENT_VALUES = (
    "LeafComponent", "ModelWire", "GraphInterior", "ModelDocument", "ComponentSpec", "WireSpec", "GraphSpec",
    "ModelAddress", "TaskDocument", "Signal", "ObjectiveDocument", "CallValue", "LiteralValue",
    "NameValue", "ValueType",
)
"""What the Models, Tasks and Objectives of a project's runs are made of, as authored, lowered and compiled."""


def _new_models(compile_: Callable[[], object]) -> tuple[object, Counter[str]]:
    """What ``compile_`` returns, and the models it made that are alive with it, by class."""
    gc.collect()
    before = gc.get_objects()
    held = {id(value) for value in before}
    result = compile_()
    gc.collect()
    return result, Counter(
        type(value).__name__ for value in gc.get_objects() if id(value) not in held and isinstance(value, BaseModel)
    )


def test_a_compile_keeps_one_of_each_document_value_whatever_its_seeds_and_adds_what_differs_for_each_model(first_compile):
    """Caught: each run holding its own copy of its Model, Task, Objective or edits, so that memory follows the runs."""
    from tests.support.compile_projects import many_models
    from tests.support.incremental_compile import Incremental

    def kept(seeds: int, masses: int) -> Counter[str]:
        first_compile()
        compiler = Incremental()
        _, made = _new_models(lambda: compiler(many_models(2, 2, seeds, masses), application_registries()))
        return Counter({name: made[name] for name in _DOCUMENT_VALUES})

    # Builds the application's registries, and what the process keeps of any compile.
    kept(2, 2)
    small = kept(2, 2)
    assert all(small.values()), small
    assert kept(4, 2) == small
    # Each of the 2 Evaluates writes 2 more masses: a plant for each as written, with its label and named by its key, and
    # the values that lead to it.
    few, many = kept(2, 4), kept(2, 6)
    assert many - few == few - small
    grown = few - small
    assert grown["LeafComponent"] == 12, grown
    assert grown.keys() == {
        "LeafComponent", "GraphInterior", "ModelDocument", "ComponentSpec", "GraphSpec",
    }, grown


def test_an_edit_to_one_step_adds_models_for_its_rows_only(first_compile):
    """Caught: an edit making again the values of the steps it does not touch, so each edit adds a copy of the project."""
    from tests.support.compile_projects import many_models
    from tests.support.incremental_compile import Incremental

    def added(steps: int, seeds: int, earlier: int) -> Counter[str]:
        first_compile()
        compiler = Incremental()
        for number in range(earlier + 1):
            project = many_models(steps, 1, seeds, 2)
            project.steps["evaluate-0"].sweep.axes["mass"].values[0] = 3 + number / 64
            compiler(project, application_registries())
        edited = many_models(steps, 1, seeds, 2)
        edited.steps["evaluate-0"].sweep.axes["mass"].values[0] = 5
        return _new_models(lambda: compiler(edited, application_registries()))[1]

    small = added(2, 1, 0)
    assert small
    assert added(4, 1, 0) == small
    assert added(2, 1, 4) == small
    assert added(2, 3, 0).total() > small.total()


def test_equal_models_keyed_either_side_of_a_collection_share_a_number_and_a_different_one_does_not():
    """Caught: an entry outliving its model hands a new model that reuses its address the old model's number."""
    from pydantic import ConfigDict

    from feedbax.contracts.identity import content_key

    class Point(BaseModel):
        model_config = ConfigDict(frozen=True)
        x: int

    first = content_key(Point(x=1))
    gc.collect()
    others = [Point(x=number) for number in range(2, 50)]
    assert [content_key(other) for other in others] == [content_key(Point(x=number)) for number in range(2, 50)]
    assert first not in {content_key(other) for other in others}
    assert content_key(Point(x=1)) == first


def test_moving_a_group_composes_no_step(tmp_path):
    """Caught: renaming or moving a group composes again every step beneath it, though no derivation reads a group."""
    from tests.support.compile_projects import branching

    grouped = branching()
    beneath = ("evaluate", "velocity", "wide")
    for name in beneath:
        grouped.steps[name].group = ["Study", "Test bank", "Responses"]
    save_project(tmp_path / "branching", grouped)
    folders, project = ProjectFolder(tmp_path, application_registries()), "branching"
    folders.read_plan(project, revision=folders.read(project).revision)
    for name in beneath:
        grouped.steps[name].group = ["Other study", "Responses"]
    save_project(tmp_path / project, grouped)
    revision = folders.read(project).revision
    with counting(compose_step) as counts:
        plan = folders.read_plan(project, revision=revision).plan
    assert plan.steps["default", "wide"].group == ("Other study", "Responses")
    assert counts["compose_step"].calls == 0


def _relabelled(revision: str, documents: list[str], label: str) -> StudioProjectPatchBatch:
    """A save of ``label`` as the label of each of ``documents``."""
    return StudioProjectPatchBatch(revision=revision, files=[
        StudioProjectFilePatch.model_validate({"address": {"kind": "document", "id": name}, "patches": [
            {"op": "replace", "path": "/label", "value": label},
        ]}) for name in documents
    ])


@pytest.mark.parametrize(("written", "analyzes", "saved", "owners"), [
    (1, 2, 1, 0), (3, 2, 1, 0), (1, 8, 1, 0), (1, 2, 10, 0), (1, 8, 1, 4),
])
def test_a_save_reads_the_files_it_writes_and_composes_the_documents_based_on_them(
    written, analyzes, saved, owners, tmp_path,
):
    """Caught: a save reads, validates or composes the whole project, a whole snapshot, or every Analyze step of the
    project to name its elements, so every save's cost grows with the project or its history; or its reply leaves out
    a document whose composed value the save changed.

    Writing still composes once each document a step is based on, to find the fields its file keeps
    (`protected_project_fields`): that term follows the number of such documents, ``owners`` beyond the fixture's,
    and nothing else."""
    from feedbax.contracts.project_io import parse_text_project_member
    from feedbax.contracts.project_resolution import compose_document
    from feedbax.contracts.project_inputs import DocumentReference
    from tests.support.compile_projects import branching

    grown = branching()
    for number in range(analyzes - 2):
        grown.steps[f"analysis-{number}"] = grown.steps["wide"].model_copy(update={"label": f"Analysis {number}"})
    for number in range(owners):
        grown.documents[f"owner-{number}"] = grown.documents["velocity-analysis"]
        step = grown.steps[f"analysis-{number}"]
        grown.steps[f"analysis-{number}"] = step.model_copy(update={
            "base": step.base.model_copy(update={"document": f"owner-{number}"}),
        })
    save_project(tmp_path / "branching", grown)
    based_on = {step.base.document for step in grown.steps.values() if isinstance(step.base, DocumentReference)}
    assert len(based_on) == 3 + owners
    folders, project = ProjectFolder(tmp_path, application_registries()), "branching"
    # `wide-analysis` is the one document based on another, `velocity-analysis`.
    documents = ["velocity-analysis", "simple-reaches-task", "simple-reaches-objective"][:written]
    revision = folders.read(project).revision
    for number in range(saved):
        revision = folders.patch(project, _relabelled(revision, documents[:1], f"Earlier {number}")).revision
    composing = Derivation(compose_document, key=lambda arguments: arguments["name"])
    with counting(parse_text_project_member, composing, compose_step, ProjectFolder._snapshot) as counts:
        reply = folders.patch(project, _relabelled(revision, documents, "Saved"))
    assert {name: counts[name].calls for name in (
        "parse_text_project_member", "compose_step", "ProjectFolder._snapshot",
    )} == {"parse_text_project_member": written, "compose_step": 0, "ProjectFolder._snapshot": 0}
    # The reply composes the one based document; the writing composes each document a step is based on.
    assert counts["compose_document"].inputs == Counter(["wide-analysis"]) + Counter(based_on)
    assert counts.deep_model_copies == 0
    assert set(reply.documents) == set(documents) and set(reply.recomposed) == {*documents, "wide-analysis"}
    read = folders.read(project)
    assert read.revision == reply.revision
    assert reply.composed["wide-analysis"] == read.composed["wide-analysis"]
    assert {read.project.documents[name].label for name in documents} == {"Saved"}
    folders.close()


def _create(folders: ProjectFolder, project: str, snapshot, written: list[str]):
    from feedbax.contracts.studio_project import StudioProjectCreateFiles

    task = snapshot.project.documents["simple-reaches-task"]
    return folders.create_files(project, StudioProjectCreateFiles.model_validate({
        "revision": snapshot.revision,
        "files": [{"kind": "document", "id": f"new-{name}", "document": task} for name in written],
    }))


def _replay(folders: ProjectFolder, project: str, snapshot, written: list[str]):
    from base64 import b64encode

    from feedbax.contracts.studio_project import StudioProjectReplay

    revisions = {entry.address.id: entry.revision for entry in snapshot.file_revisions}
    files = []
    for name in written:
        body = json.loads((folders.root / project / "documents" / f"{name}.json").read_bytes())
        body["label"] = "Replayed"
        files.append({
            "address": {"kind": "document", "id": name}, "before": revisions[name],
            "after": b64encode(json.dumps(body).encode()).decode(),
        })
    return folders.replay(project, StudioProjectReplay.model_validate({"revision": snapshot.revision, "files": files}))


def _rename(folders: ProjectFolder, project: str, snapshot, written: list[str]):
    from feedbax.contracts.studio_project import StudioMemberCommand

    (name,) = written
    return folders.member_command(project, StudioMemberCommand.model_validate({
        "revision": snapshot.revision, "presentation_revision": snapshot.presentation_revision,
        "command": {"kind": "rename", "family": "documents", "member": name, "label": "Renamed"},
    })).members


def _present(folders: ProjectFolder, project: str, snapshot, written: list[str]):
    from feedbax.contracts.studio_project import StudioPresentationWrite

    assert not written
    return folders.write_presentation(project, StudioPresentationWrite.model_validate({
        "revision": snapshot.presentation_revision,
        "presentation": {"steps": {"wide": {"sweep_order": []}}},
    }))


@pytest.mark.parametrize(("writer", "written"), [
    (_create, 1), (_create, 3), (_replay, 1), (_replay, 3), (_rename, 1), (_present, 0),
])
@pytest.mark.parametrize(("analyzes", "saved"), [(2, 1), (8, 1), (2, 10)])
def test_each_writer_reads_and_validates_only_the_files_it_writes(writer, written, analyzes, saved, tmp_path):
    """Caught: a writer other than the patch (file creation, history replay, a member command, a presentation write)
    reads or validates every file of the project, or builds a whole snapshot for its reply, so its cost grows with the
    project or its history; or its reply is not the project the folder then holds."""
    from feedbax.contracts.project_io import parse_text_project_member
    from tests.support.compile_projects import branching

    grown = branching()
    for number in range(analyzes - 2):
        grown.steps[f"analysis-{number}"] = grown.steps["wide"].model_copy(update={"label": f"Analysis {number}"})
    save_project(tmp_path / "branching", grown)
    folders, project = ProjectFolder(tmp_path, application_registries()), "branching"
    documents = ["simple-reaches-task", "simple-reaches-objective", "velocity-analysis"][:written]
    revision = folders.read(project).revision
    for number in range(saved):
        revision = folders.patch(project, _relabelled(revision, ["wide-analysis"], f"Earlier {number}")).revision
    before = folders.read(project)
    with counting(parse_text_project_member, ProjectFolder._snapshot) as counts:
        reply = writer(folders, project, before, documents)
    assert {name: counts[name].calls for name in ("parse_text_project_member", "ProjectFolder._snapshot")} == {
        "parse_text_project_member": written, "ProjectFolder._snapshot": 0,
    }
    read = folders.read(project)
    assert (reply.revision, reply.presentation_revision) == (read.revision, read.presentation_revision)
    assert {name: read.project.documents[name] for name in reply.documents} == reply.documents
    folders.close()


@pytest.mark.parametrize("analyzes", [2, 8])
def test_a_store_command_on_a_warm_backend_reads_no_unchanged_authored_file(analyzes, tmp_path):
    """Caught: `feedbax store` reads and validates the whole project from disk on every command, so a warm backend's
    command costs as much as the project; or it answers from a project its files no longer make."""
    from feedbax import project_folder
    from feedbax.contracts.project_io import parse_text_project_member
    from tests.support.commands import backend
    from tests.support.compile_projects import branching

    grown = branching()
    for number in range(analyzes - 2):
        grown.steps[f"analysis-{number}"] = grown.steps["wide"].model_copy(update={"label": f"Analysis {number}"})
    save_project(tmp_path / "branching", grown)
    with backend(tmp_path) as state:
        assert command(state, "store", "retired", "--project-dir", "branching", cwd=tmp_path)[0] == 0
        with counting(parse_text_project_member, project_folder._read_held) as counts:
            code, _, err = command(state, "store", "retired", "--project-dir", "branching", cwd=tmp_path)
        assert code == 0, err
        assert (counts["parse_text_project_member"].calls, counts["_read_held"].calls) == (0, 0)
        (tmp_path / "branching/documents/velocity-analysis.json").write_text("{")
        code, _, err = command(state, "store", "retired", "--project-dir", "branching", cwd=tmp_path)
        assert code == 2 and "velocity-analysis" in err, err


@pytest.mark.parametrize("analyzes", [2, 8])
def test_a_collection_plan_on_a_warm_backend_compiles_no_step(analyzes, tmp_path):
    """Caught: `feedbax store gc` compiles the whole project again beside the project's compile session, so each
    report costs a compile of every step."""
    from tests.support.commands import backend
    from tests.support.compile_projects import branching

    grown = branching()
    for number in range(analyzes - 2):
        grown.steps[f"analysis-{number}"] = grown.steps["wide"].model_copy(update={"label": f"Analysis {number}"})
    save_project(tmp_path / "branching", grown)
    ImmutableArtifactBlobProvider(tmp_path / "branching/results").store_object(b"seed")
    with backend(tmp_path) as state:
        assert command(state, "store", "gc", "--json", "branching", cwd=tmp_path)[0] == 0
        with counting(_STEP_COMPILES) as counts:
            code, out, err = command(state, "store", "gc", "--json", "branching", cwd=tmp_path)
        assert code == 0 and out, err
        assert json.loads(out)["plan"]
        assert counts["_Compiler.compile_step"].calls == 0


@pytest.mark.parametrize(("asked", "closure"), [("alone", {"alone"}), ("evaluate-b", {"train-b", "evaluate-b"})])
@pytest.mark.parametrize(("analyzes", "saved"), [(2, 1), (8, 1), (2, 4)])
def test_a_command_naming_a_step_composes_only_the_steps_it_reads_whatever_the_rest_and_history(
    asked, closure, analyzes, saved, tmp_path, monkeypatch,
):
    """Caught: resolving a step's name composes every Analyze card to see whether the name is also an element, so a
    command's cost grows with the number of Analyze steps in the project.

    Varies what is asked (a step that reads nothing, and one that reads one step; no step reads either), the rest of the project (Analyze
    steps beyond the fixture's) and its history (revisions saved before the command)."""
    from feedbax.planner.compile_session import CompileSession
    from tests.support.commands import backend
    from tests.support.compile_projects import branching

    session = CompileSession.__init__
    monkeypatch.setattr(
        CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}),
    )
    grown = branching()
    for number in range(analyzes - 2):
        grown.steps[f"analysis-{number}"] = grown.steps["wide"].model_copy(update={"label": f"Analysis {number}"})
    save_project(tmp_path / "branching", grown)
    with backend(tmp_path) as state:
        folders = state.project_folders
        for number in range(saved):
            grown.steps["train"].label = f"Train, saved {number}"
            save_project(tmp_path / "branching", grown)
            folders.read_plan("branching", revision=None, steps=())
        with counting(Derivation(compose_step, key=lambda arguments: arguments["step"])) as counts:
            code, _, err = command(state, "result", "outputs", asked, "--project-dir", "branching", cwd=tmp_path)
        assert code == 0, err
    assert set(counts["compose_step"].inputs) == closure


def test_an_edit_that_changes_no_value_writes_nothing(tmp_path):
    """Caught: a save rewrites a file whose canonical bytes are already on disk, moving its revision and telling every
    window of a change."""
    from tests.support.compile_projects import branching

    save_project(tmp_path / "branching", branching())
    folders, project = ProjectFolder(tmp_path, application_registries()), "branching"
    before = folders.read(project)
    path = tmp_path / "branching/documents/velocity-analysis.json"
    data, stamp = path.read_bytes(), path.stat().st_mtime_ns
    label = before.project.documents["velocity-analysis"].label
    reply = folders.patch(project, _relabelled(before.revision, ["velocity-analysis"], label))
    assert (reply.revision, path.read_bytes(), path.stat().st_mtime_ns) == (before.revision, data, stamp)
    folders.close()


@contextmanager
def _held_steps(monkeypatch) -> Iterator[Callable[[], None]]:
    """Hold every compile session's steps until the function given is called."""
    from threading import Event

    from feedbax.planner.compile_session import CompileSession

    released = Event()
    step = CompileSession._step

    def held(self, at):
        assert released.wait(HANG_SECONDS)
        return step(self, at)

    monkeypatch.setattr(CompileSession, "_step", held)
    try:
        yield released.set
    finally:
        released.set()


def test_the_plan_structure_answers_before_any_step_and_the_step_events_complete_it(tmp_path, monkeypatch):
    """Caught: the plan structure waits for the compile, or its reply and the steps sent after it do not add up to the
    whole plan structure."""
    from feedbax.contracts.jobs import StudioPlanStructure
    from feedbax.web.services.project_plan import plan_structure

    folders, project = _branching_folder(tmp_path / "projects")
    with _held_steps(monkeypatch) as release, TestClient(create_app(
        projects_dir=tmp_path / "projects", automatic_run="off",
    )) as client:
        opened = client.post(f"/api/projects/{project}/op/readProject", json={}).json()
        project, revision = opened["project_id"], opened["revision"]
        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as compiled_steps, counting(compose_step) as counts:
            reply = client.get(f"/api/projects/{project}/plan-structure", params={"revision": revision})
            assert reply.status_code == 200, reply.text
            assert counts["compose_step"].calls == 0
            release()
            whole = plan_structure(
                client.app.state.project_folders.read_plan(project, revision=revision),
                evaluation_tasks=client.app.state.job_service.registries.python_tasks,
            )
            events = compiled_steps()
    partial = StudioPlanStructure.model_validate(reply.json())
    assert partial.window_map.steps == [] and len(partial.pending) == len(whole.window_map.steps)
    merged = partial.model_dump(mode="json")
    pending = {(step["variant"], step["step_id"]) for step in merged.pop("pending")}
    for event in events:
        assert event.project_id == project and event.structure.revision == revision
        pending.remove((event.step.variant, event.step.step_id))
        part = event.structure.model_dump(mode="json")
        merged["rows"] += part["rows"]
        for name, items in part["window_map"].items():
            if name not in ("variants", "regroup_refused"):
                merged["window_map"].setdefault(name, []).extend(items)
    assert not pending
    expected = whole.model_dump(mode="json")
    merged, expected = _unordered(merged), _unordered(expected)
    for name in expected["window_map"]:
        assert merged["window_map"][name] == expected["window_map"][name], name
    assert merged == expected


def test_a_step_read_of_the_plan_structure_is_that_steps_event(tmp_path, monkeypatch):
    """Caught: a read that asks the compile session for one step answers with a share other than the one its
    ``plan_step`` event carries, which the page merges in its place."""
    from tests.support.compile_projects import CHAIN

    from feedbax.contracts.jobs import StudioPlanStepCompiled

    _branching_folder(tmp_path / "projects")
    with TestClient(create_app(projects_dir=tmp_path / "projects", automatic_run="off")) as client:
        opened = client.post("/api/projects/branching/op/readProject", json={}).json()
        project, revision = opened["project_id"], opened["revision"]
        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as compiled_steps:
            reply = client.get(f"/api/projects/{project}/plan-step", params={
                "revision": revision, "variant": "default", "step": CHAIN[-1],
            })
            assert reply.status_code == 200, reply.text
            client.app.state.project_folders.read_plan(project, revision=revision)
            events = compiled_steps()
        absent = client.get(f"/api/projects/{project}/plan-step", params={
            "revision": revision, "variant": "default", "step": "absent",
        })
    (event,) = [event for event in events if event.step.step_id == CHAIN[-1]]
    assert StudioPlanStepCompiled.model_validate(reply.json()) == event
    assert absent.status_code == 422, absent.text


def _unordered(structure: dict) -> dict:
    """``structure`` with each list a sorted list of its items' JSON."""
    import json

    def items(value):
        return sorted(json.dumps(item, sort_keys=True) for item in value)

    return {
        "revision": structure["revision"], "rows": items(structure["rows"]),
        "window_map": {name: items(value) for name, value in structure["window_map"].items()},
    }


_SHARED_DOCUMENT_WORK = (
    "feedbax.contracts.stored_model:StoredModelDocument.lower",
    "feedbax.contracts.task_document:StoredTaskDocument.lower",
    "feedbax.contracts.objective_document:StoredObjectiveDocument.lower",
    "feedbax.contracts.figure_document:StoredFigureDocument.lower",
    "feedbax.contracts.stored_members:project_member",
    "feedbax.contracts.project:check_typed_payload",
    "feedbax.contracts.project:apply_differences",
)


def _compile_cold(project: Callable[[], Project], forget: Callable[[], None], *derivations: Target):
    """The work of building ``project`` and compiling it, with no value of an earlier build or compile alive."""
    forget()
    with counting(*derivations) as counts:
        assert not compile_project(project(), application_registries()).diagnostics
    return counts


def test_documents_every_row_shares_are_read_lowered_and_composed_once_whatever_the_rows(first_compile):
    """Caught: a Model, Task, Objective or Analysis that every row uses validated, lowered or composed again per row."""
    small, large = (_compile_cold(partial(shared_rows, rows), first_compile, *_SHARED_DOCUMENT_WORK) for rows in (2, 4))
    assert {name: count.calls for name, count in large.derivations.items()} == {
        name: count.calls for name, count in small.derivations.items()
    }


_EVALUATE_WORK = (
    "feedbax.contracts.task_document:StoredTaskDocument.lower",
    "feedbax.contracts.rollout:resolve_trial_ids",
    "feedbax.planner.trial_names:trial_coordinate_value_names",
    "feedbax.objectives.document:compile_objective",
    "feedbax.planner.project_plan:_evaluation_field_port",
)
"""What an Evaluate run derives from its Task, trials, Objective and paired Model."""
_PRODUCER_VALUES = (
    "feedbax.contracts.request_identity:restore_encoded_spec",
    "feedbax.contracts.rollout:RolloutParameters.condition_id",
    "feedbax.contracts.project_sweep:sweep_value_identity_bytes",
)
"""What an Analyze row derives from each Evaluate it reads, and the identities of their axis values."""


def test_a_swept_evaluate_and_its_analysis_derive_each_distinct_input_once_whatever_the_sweeps(first_compile):
    """Caught: an Evaluate run lowering its Task, resolving and naming its trials, compiling its Objective or declaring
    its dataset again when another run already did for the same input, so a sweep that changes none of them (the
    seed) multiplies them; or an Analyze row reading a producer's parameters or comparing an axis value again for each
    use."""
    from tests.support.compile_projects import swept_evaluate

    def work(entries: int, seeds: int, masses: int) -> dict[str, tuple[int, int]]:
        counts = _compile_cold(
            partial(swept_evaluate, entries, seeds, masses), first_compile,
            *(Derivation(name, distinct_arguments) for name in (*_EVALUATE_WORK, *_PRODUCER_VALUES)),
        )
        return {
            name.rsplit(".", 1)[-1].rsplit(":", 1)[-1]: (count.calls, len(count.inputs.keys() - {UNDIGESTED}))
            for name, count in counts.derivations.items()
        }

    # Builds the application's registries, which a compile does not repeat.
    compile_project(swept_evaluate(1, 1, 1), application_registries())
    sizes = {size: work(*size) for size in ((2, 2, 2), (4, 2, 2), (2, 4, 2), (2, 2, 4))}
    for size, counted in sizes.items():
        repeated = {
            name: calls for name, (calls, distinct) in counted.items() if calls != distinct and name != "lower"
        }
        assert not repeated, (size, counted)
        assert counted["lower"][0] == sizes[2, 2, 2]["lower"][0], (size, counted)
        assert counted["trial_coordinate_value_names"][0] == 1, (size, counted)
    seeded = {name: sizes[2, 4, 2][name] for name in ("resolve_trial_ids", "compile_objective", "_evaluation_field_port")}
    assert seeded == {name: sizes[2, 2, 2][name] for name in seeded}, sizes
    assert sizes[2, 4, 2]["restore_encoded_spec"][0] == 2 * sizes[2, 2, 2]["restore_encoded_spec"][0] - 1, sizes


_LOWERED_MEMBERS = ("lower_model_component", "lower_model_wire")


def test_models_that_differ_in_one_member_share_their_other_members_their_task_and_its_addresses(first_compile):
    """Caught: each Model an Evaluate derives lowers every component and wire of its source again, or reads and walks for
    its key its own copy of the one Task they all run, or an address is spelled again for each row or Model."""
    from tests.support.compile_projects import swept_evaluate

    def work(entries: int, seeds: int, masses: int) -> dict[str, int]:
        _address_text.cache_clear()
        counts = _compile_cold(
            partial(swept_evaluate, entries, seeds, masses), first_compile,
            "feedbax.contracts.stored_members:project_member", _address_text,
            *(f"feedbax.contracts.stored_model:{name}" for name in _LOWERED_MEMBERS),
            Derivation("feedbax.contracts.identity:_walked", key=lambda arguments: arguments["kind"]),
        )
        walks = counts["_walked"].inputs
        return {name: count.calls for name, count in counts.derivations.items() if name != "_walked"} | {
            f"walks of {kind.__name__}": walks[kind] for kind in (Variable, ValidationTrial)
        }

    # Builds the application's registries, which a compile does not repeat.
    compile_project(swept_evaluate(1, 1, 1), application_registries())
    small = work(2, 2, 2)
    assert all(small.values()), small
    assert work(2, 4, 2) == small
    assert work(2, 2, 4) == small
    more_entries = work(4, 2, 2)
    # An entry changes one wire of the Model, and nothing else of it.
    assert more_entries["lower_model_wire"] == small["lower_model_wire"] + 2, (small, more_entries)
    del small["lower_model_wire"], more_entries["lower_model_wire"], small["project_member"], more_entries["project_member"]
    assert more_entries == small


def test_a_compile_walks_no_node_of_a_payload_that_passes_its_checks(first_compile):
    """Caught: reading a payload steps through its nodes in Python to check its keys and text, so each seed, Model value
    or entry adds a walk of all the settings and Models its rows read; or other steps or an earlier compile do."""
    from tests.support.compile_projects import many_models

    walkers = tuple(
        f"feedbax.contracts.canonical_json:{name}" for name in ("_find_non_string_key", "refuse_unspellable_text")
    )
    small = partial(many_models, 1, 1, 1, 1)
    sizes = {
        "small": small, "seeds": partial(many_models, 1, 1, 2, 1), "Model values": partial(many_models, 1, 1, 1, 2),
        "entries": partial(many_models, 1, 2, 1, 1), "rest": partial(many_models, 2, 1, 1, 1),
    }
    walked = {
        name: sum(count.calls for count in _compile_cold(project, first_compile, *walkers).derivations.values())
        for name, project in sizes.items()
    }
    walked["history"] = sum(count.calls for count in _compile_cold(small, lambda: None, *walkers).derivations.values())
    assert not any(walked.values()), walked


def test_a_compile_deep_copies_nothing(first_compile):
    """Caught: a compile protecting a shared value by copying it, rather than never changing it."""
    # Builds the application's registries, which a compile does not repeat.
    compile_project(shared_rows(1), application_registries())
    # Built outside the count: the fixture copies the definition it varies.
    project = shared_rows(2)
    counts = _compile_cold(lambda: project, first_compile)
    assert (counts.deepcopies, counts.deep_model_copies) == (0, 0)


_PRODUCER_WORK = (restore_encoded_spec, RegisteredOperation.signal_choices, model_wire_paths)
"""The producer-dependent work of an Analyze row: decoding the producer's request, and the Model choices it offers."""


def test_analyze_rows_of_one_producer_decode_its_request_and_offer_its_model_choices_once(first_compile):
    """Caught: an Analyze row decoding its producer's request, or listing its Model's signals and wires, again per row."""
    once, many = (
        Counter({name: count.calls for name, count in _compile_cold(
            partial(analyzed_model, rows), first_compile, *_PRODUCER_WORK,
        ).derivations.items()})
        for rows in (1, 4)
    )
    assert once["restore_encoded_spec"] == 1 and all(once.values()), once
    assert many == once


_ANALYZE_ROW_WORK = (
    "feedbax.contracts.identity:read_payload",
    "feedbax.contracts.request_identity:_shared_item",
    "feedbax.contracts.rollout:RolloutParameters.condition_id",
    "feedbax.contracts.figure_document:StoredFigureDocument.lower",
    "feedbax.planner.project_analyze:_operation_spec",
)
"""What an Analyze row reads of its producer's decoded request and of its own document."""


def test_an_analyze_row_reads_nothing_again_that_its_producers_seed_does_not_change(first_compile):
    """Caught: an Analyze row reading its document, or its producer's edits, again because the producer's seed differs.

    Varies the rows asked, by their seeds; the rest of the project, by steps not asked; and history, by an earlier
    compile in the process."""
    from tests.support.compile_projects import many_models

    def compile_step(project: Project, step: str) -> Counter[str]:
        with counting(*_ANALYZE_ROW_WORK) as counts:
            assert not compile_project(project, application_registries(), steps=[("default", step)]).diagnostics
        return Counter({name: count.calls for name, count in counts.derivations.items()})

    def work(seeds: int, steps: int = 1, earlier: int = 0) -> dict[str, int]:
        project = many_models(steps, 1, seeds, 2)
        calls = []
        for step in ("velocity-0", "evaluate-0"):
            first_compile()
            for masses in range(3, 3 + earlier):
                compile_project(many_models(1, 1, 1, masses), application_registries())
            calls.append(compile_step(project, step))
        analyzed, evaluated = calls
        return {name: analyzed[name] - evaluated[name] for name in analyzed}

    # Builds the application's registries, which a compile does not repeat.
    compile_project(many_models(1, 1, 1, 1), application_registries())
    small = work(1)
    assert all(small.values()), small
    assert work(4) == small
    assert work(1, steps=3) == small
    later = work(1, earlier=1)
    assert all(later[name] <= small[name] for name in small), (small, later)


def test_rows_that_share_their_edits_encode_them_once_and_add_only_the_objects_that_name_the_seed(first_compile):
    """Caught: each seed encoding its Task and Model edits again, or keeping its own JSON of them in its request."""
    from feedbax.contracts.dataset import FieldDescriptor
    from tests.support.compile_projects import many_models

    def names(arguments) -> tuple[str, ...] | None:
        value = arguments["value"]
        # A port's fields are no request's JSON, and its labels name each run and seed under a key that holds a digest.
        if not isinstance(value, dict) or any(
            isinstance(item, FieldDescriptor) or re.search("[0-9a-f]{64}", key) for key, item in value.items()
        ):
            return None
        return tuple(value)

    def made(seeds: int) -> tuple[int, Counter[tuple[str, ...]]]:
        counts = _compile_cold(
            partial(many_models, 2, 2, seeds, 2), first_compile, "feedbax.contracts.base:SharedModel.encoded",
            Derivation("feedbax.contracts.identity:_hold", key=names),
        )
        objects = Counter(counts["_hold"].inputs)
        del objects[None]
        return counts["SharedModel.encoded"].calls, objects

    (small, few), (encoded, more), (_, most) = made(2), made(4), made(6)
    assert small and encoded == small
    added = more - few
    assert most - more == added
    assert all({"seed", "params"} & set(keys) for keys in added), added


def test_producers_decode_to_one_value_for_each_edit_they_share(first_compile):
    """Caught: each decoded Evaluate request holding its own copy of the Task and Set edits its siblings also make."""
    from tests.support.compile_projects import many_models

    plan = compile_project(many_models(1, 1, 2, 2), application_registries())
    first_compile()
    specs = [decode_request(data, plan.documents.__getitem__).spec for request, data in plan.requests.items()
             if request.startswith("evaluate:")]
    variations = [spec.params["variation"] for spec in specs]
    assert len(specs) == 4
    assert len({id(variation) for variation in variations}) == 2
    tasks = [edit for variation in variations for edit in variation if edit["path"] == "task"]
    assert len(tasks) == 4 and len({id(edit) for edit in tasks}) == 1


def test_train_rows_that_share_their_trial_documents_encode_them_once(first_compile):
    """Caught: a Train row encoding the trial documents an earlier row of the compile already encoded."""
    projected = Derivation(encode, key=lambda arguments: type(arguments["value"]))
    encoded = (
        _compile_cold(partial(shared_rows, rows), first_compile, projected)["encode"].inputs[TrialDocuments] for rows in (1, 3)
    )
    assert tuple(encoded) == (1, 1)


_ENCODED_INPUTS = "feedbax.contracts.model_input:_encode_document_input"


def test_analyze_rows_encode_an_input_document_once_and_a_recompile_encodes_none_it_did_not_change(first_compile):
    """Caught: an Analyze row encoding a document input that another row or an earlier compile already encoded."""
    once, many = (
        _compile_cold(partial(analyzed_model, rows), first_compile, _ENCODED_INPUTS)["_encode_document_input"].calls
        for rows in (1, 4)
    )
    edited = analyzed_model(4)
    analysis = edited.documents["gain-analysis"]
    operations = analysis.payload["operations"]
    edited.documents["gain-analysis"] = analysis.model_copy(update={"payload": analysis.payload | {"operations": {
        "gain": operations["gain"] | {"label": "Gain, renamed"},
    }}})
    with counting(_ENCODED_INPUTS) as counts:
        assert not compile_project(edited, application_registries()).diagnostics
    assert once == many > 0 and counts["_encode_document_input"].calls == 0, (once, many, counts)


@pytest.mark.parametrize("base", ["document", "inline"])
def test_a_composite_placed_again_derives_its_operations_once_and_encodes_only_its_requests(first_compile, base):
    """Caught: each placement of a composite reading its operations' settings or fitting their outputs again, so a
    document of many placements costs what as many documents would."""
    from tests.support.project_analyze_plan import _operations
    from tests.support.project_report_plan import _compile
    from tests.support.composite_projects import STATES, composite_project, interior
    from tests.support.composite_projects import placed as placing

    operations = _operations()
    base_of = {"document": {"document": "reach-frame"}, "inline": {"inline": interior()}}[base]
    derived = ("feedbax.planner.project_analyze:_operation_spec", "feedbax.planner.project_analyze:_fitted_outputs")

    def work(placements: int) -> dict[str, int]:
        project = composite_project(
            placing(**{f"frame-{index}": {"base": base_of, "inputs": STATES} for index in range(placements)}),
            **{"reach-frame": interior()},
        )
        first_compile()
        with counting(*derived, "feedbax.contracts.request_identity:encode_request") as counts:
            assert not _compile(project, operations).diagnostics
        return {str(name).rsplit(":", 1)[-1]: count.calls for name, count in counts.derivations.items()}

    one, four = work(1), work(4)
    assert {name: four[name] for name in ("_operation_spec", "_fitted_outputs")} == {
        name: one[name] for name in ("_operation_spec", "_fitted_outputs")
    }
    assert four["encode_request"] - one["encode_request"] == 3 * len(interior()["operations"])


def test_an_edit_inside_a_placement_costs_what_the_same_edit_written_flat_costs(first_compile):
    """Caught: a difference on one placement of a composite re-reading the settings, fitting the outputs or encoding
    the requests of the other placements beyond what the same edit to operations written flat does.

    Varies the rest of the project (the other placements, or their flat operations); what is asked is one
    placement's edit. An Analyze step is lowered whole, so its encodes follow the step's requests in both forms."""
    from copy import deepcopy

    from tests.support.project_analyze_plan import _operations
    from tests.support.project_report_plan import _compile
    from tests.support.composite_projects import STATES, composite_project, flat_analysis, interior
    from tests.support.composite_projects import placed as placing

    operations = _operations()
    derived = ("feedbax.planner.project_analyze:_operation_spec", "feedbax.planner.project_analyze:_fitted_outputs")
    ddof = {"/operations/summarize/params/ddof": {"value": 0}}

    def placed(placements: int, edited: bool):
        elements = {f"frame-{index}": {"base": {"document": "reach-frame"}, "inputs": STATES} for index in range(placements)}
        if edited:
            elements["frame-0"] = elements["frame-0"] | {"differences": ddof}
        return composite_project(placing(**elements), **{"reach-frame": interior()})

    def flat(placements: int, edited: bool):
        analysis = flat_analysis()
        operations_of = {}
        for index in range(placements):
            align, summarize = deepcopy(analysis["operations"]["align"]), deepcopy(analysis["operations"]["summarize"])
            summarize["inputs"] = {"dataset": {"element": f"align-{index}", "product": "velocity"}}
            if edited and index == 0:
                summarize["params"]["ddof"] = 0
            operations_of |= {f"align-{index}": align, f"summarize-{index}": summarize}
        analysis["operations"] = operations_of
        analysis["views"]["profile"]["inputs"] = {"summary": {"element": "summarize-0", "product": "summary"}}
        return composite_project(analysis)

    def work(form, placements: int) -> dict[str, int]:
        first_compile()
        assert not _compile(form(placements, False), operations).diagnostics
        with counting(*derived, "feedbax.contracts.request_identity:encode_request") as counts:
            assert not _compile(form(placements, True), operations).diagnostics
        return {str(name).rsplit(":", 1)[-1]: count.calls for name, count in counts.derivations.items()}

    for placements in (1, 4):
        assert work(placed, placements) == work(flat, placements)


def test_keep_adds_no_derivation_and_no_encode_and_changes_no_request(first_compile):
    """Caught: whether an output is kept entering a request's identity, or composing, lowering or encoding anything a
    compile without it would not; or a node or step setting not reaching its planned requests."""
    def kept(step: bool, node: bool | None) -> Project:
        project = analyzed_model(2)
        analysis = project.documents["gain-analysis"]
        gain = analysis.payload["operations"]["gain"] | ({} if node is None else {"keep": node})
        documents = project.documents | {"gain-analysis": analysis.model_copy(update={"payload": analysis.payload | {
            "operations": {"gain": gain},
        }})}
        steps = project.steps | {"gain": project.steps["gain"].model_copy(update={"keep": step})}
        return project.model_copy(update={"documents": documents, "steps": steps})

    work = (*_COMPILE_WORK, *_SHARED_DOCUMENT_WORK, encode)
    # Builds the application's registries, which a compile does not repeat.
    compile_project(kept(True, None), application_registries())
    plans, counts = {}, {}
    for setting in ((True, None), (False, None), (False, True), (True, False)):
        project = kept(*setting)
        first_compile()
        with counting(*work) as counted:
            plans[setting] = compile_project(project, application_registries())
        assert not plans[setting].diagnostics
        counts[setting] = {name: count.calls for name, count in counted.derivations.items()}
    assert all(count == counts[True, None] for count in counts.values()), {
        setting: {name: (calls, counts[True, None][name]) for name, calls in count.items() if calls != counts[True, None][name]}
        for setting, count in counts.items()
    }
    assert len({frozenset(plan.requests) for plan in plans.values()}) == 1
    kept_by_setting = {
        setting: {element.keep for row in plan.rows if row.key.step == "gain" for element in row.elements.values()}
        for setting, plan in plans.items()
    }
    assert kept_by_setting == {(True, None): {True}, (False, None): {False}, (False, True): {True}, (True, False): {False}}


def test_refusing_a_train_that_reads_an_output_not_kept_adds_no_derivation(budget_bundle, first_compile):
    """Caught: the check that a Train reads no output not kept composing, lowering or encoding anything, or failing
    to refuse it."""
    from tests.support.train_dataset_inputs import budget_project, compile_budget

    work = (*_COMPILE_WORK, *_SHARED_DOCUMENT_WORK, encode)
    compile_budget(budget_bundle, budget_project())  # Builds the application's registries, which a compile does not repeat.
    counts, refused = {}, {}
    for keep in (True, False):
        raw = budget_project()
        raw["steps"]["calibration-low"]["keep"] = keep
        plan = None  # What the last plan holds is not made again.
        first_compile()
        with counting(*work) as counted:
            plan = compile_budget(budget_bundle, raw)
        counts[keep] = {name: count.calls for name, count in counted.derivations.items()}
        refused[keep] = sum(bool(run.problems) for run in plan.rows if run.key.step == "campaign")
    assert counts[True] == counts[False]
    assert refused == {True: 0, False: 2}


def test_a_plan_read_of_results_not_kept_calls_the_host_and_opens_objects_as_one_of_kept_results(
    inline_host, tmp_path, monkeypatch, first_compile,
):
    """Caught: showing whether an output is held, or whether a run made a different output than the run it
    superseded, asking the Host again or opening the output's descriptor or bytes, or a receipt the read reads no other
    way."""
    from feedbax.host.client import HostClient
    from tests.support.held_outputs import PRODUCER, _session

    calls: Counter[str] = Counter()
    call = HostClient._call

    def counted(self, op, **request):
        calls[op] += 1
        return call(self, op, **request)

    monkeypatch.setattr(HostClient, "_call", counted)
    costs, not_kept = {}, None
    for kept in (True, False):
        with _session(
            tmp_path / str(kept), inline_host, monkeypatch, "kept" if kept else "held", producer_kept=kept,
        ) as session:
            jobs = session.submit("first")
            again = session.again("again")
            assert {job["state"] for job in (*jobs.values(), *again.values())} == {"succeeded"}
            if not kept:
                not_kept = session.produced(session.element(again, PRODUCER))
            store = session.store.root
            folders = tmp_path / str(kept)
        first_compile()
        calls.clear()
        with TestClient(create_app(projects_dir=folders, automatic_run="off")) as client:
            revision = client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
            calls.clear()
            with _opened(store, monkeypatch) as opened:
                whole_train_runs(client, session.project, revision)
        costs[kept] = (dict(calls), opened.total())
    assert not_kept is not None and not_kept.descriptor_object.sha256 not in opened
    assert costs[True] == costs[False] and costs[True][0] == {"jobs_snapshot": 1}, costs


def test_a_plan_read_states_where_each_attempt_runs_and_what_it_allows_with_no_read_more(tmp_path, inline_host, monkeypatch):
    """Caught: what a run's commands read of its attempt, on this Mac or held from a machine, asking the Host or the
    home backend for more than the read's own evidence."""
    from dataclasses import replace
    from uuid import uuid4

    from tests.support.failed_openings import CountedOwner, FailedOpenings
    from tests.support.held import interrupted
    from tests.support.host import admit, held_until_released, inline_job, token

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    controller = FailedOpenings(tmp_path / "controller")
    owner = CountedOwner((controller.driver.root,))
    with studio(tmp_path / "projects", LARGE, owner) as (client, store, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        settled = client.app.state.project_folders.read_plan(project, revision=revision)
        requests = {run.key.step: run.request_id for run in settled.plan.runs}

        def read() -> tuple[dict, Counter[str], int]:
            calls: Counter[str] = Counter()
            call, asked = HostClient._call, owner.asked

            def counted(self, op, **request):
                calls[op] += 1
                return call(self, op, **request)

            with monkeypatch.context() as patch:
                patch.setattr(HostClient, "_call", counted)
                forget_read_objects(patch)
                runs = whole_train_runs(client, project, revision)
            return {row["key"]["step"]: row["attempts"] for row in runs["rows"]}, calls, owner.asked - asked

        read()  # The first read opens the project's evidence.
        release = tmp_path / "release"
        job = replace(
            inline_job("live", held_until_released(release), project=project, request=requests["train-0"]),
            data={"manifest_root": str(store), "label": "Train"},
        )
        admit(inline_host, token("live"), job)
        try:
            wait_until(lambda: job_row(inline_host, job.id, "running"))
            session = uuid4()
            held = interrupted("held") | {"project": project, "request": requests["train-1"]}
            held["data"]["target"] = {
                "kind": "session", "profile": "cpu", "driver": "local", "session_id": str(session),
            }
            controller.history.record_custody(session, held, store=store, sha256="0" * 64)
            rows, host, machines = read()
        finally:
            release.touch()
    (live,), (lost,) = rows["train-0"], rows["train-1"]
    assert "target" not in live and live["allowed_actions"] == ["checkpoint", "force"]
    assert lost["job_id"] == "held" and "allowed_actions" not in lost and lost["target"]["kind"] == "session", lost
    # What any read asks after a job has moved: which requests did, and the jobs of those it reads.
    assert host == {"touched_requests": 1, "jobs_snapshot": 1} and machines == 0, (host, machines)


@pytest.mark.parametrize("kept", [True, False])
@pytest.mark.parametrize(("twin", "steps"), [
    (False, ("baseline", "analyze")),
    (True, ("baseline", "analyze")),
    (True, ("baseline", "analyze", "twin-baseline", "twin")),
], ids=["small", "larger project", "more light runs"])
def test_a_light_submission_calls_the_host_as_often_as_before_outputs_could_be_not_kept(
    kept, twin, steps, inline_host, tmp_path, monkeypatch,
):
    """Caught: admitting light runs, or counting their outputs against the volumes, reading the Host again, at a cost
    that follows the project's job history, its size or the light runs submitted. The counts are those develop made at
    94d2cc6f4, before stage 1 of 7d36171 was merged into it, for the same submissions of a kept producer, with one
    call more: the admission reads the bytes the Host holds, which no event of the project names."""
    from feedbax.host.client import HostClient
    from tests.support.host import token
    from tests.support.held_outputs import _session

    calls: Counter[str] = Counter()
    call = HostClient._call

    def counted(self, op, **request):
        calls[op] += 1
        return call(self, op, **request)

    monkeypatch.setattr(HostClient, "_call", counted)
    with _session(tmp_path, inline_host, monkeypatch, producer_kept=kept, twin=twin) as session:
        revision = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
        whole_train_runs(session.client, session.project, revision)
        counts = []
        for name, submitted, again in ((("first", steps, False), ("again", ("analyze",), True))):
            revision = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
            calls.clear()
            response = session.client.post(f"/api/projects/{session.project}/train-runs", json={
                "revision": revision, "token": token(f"{session.project}-{kept}-{name}"), "again": again,
                "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in submitted],
            })
            assert response.status_code == 202, response.text
            counts.append(dict(calls))
            session.settle(response.json())
    assert counts == [
        {"touched_requests": 2, "submissions": 1, "held_totals": 1, "admit": 1, "warm": 1},
        {"jobs_snapshot": 1, "touched_requests": 1, "submissions": 1, "held_totals": 1, "admit": 1, "warm": 1},
    ], counts


def test_producers_with_equal_models_decode_to_one_model(first_compile):
    """Caught: each decoded Train request holding its own copy of a Model that other requests also hold, so every reader
    keys and lowers it again."""
    plan = compile_project(shared_rows(2), application_registries())
    first_compile()
    trains = [decode_request(data, plan.documents.__getitem__) for request, data in plan.requests.items()
              if request.startswith("train:")]
    assert len(trains) == 2
    other = trains[0].spec.model_copy(update={"trial_documents": trains[0].spec.trial_documents.model_copy(update={
        "objective": trains[0].spec.trial_documents.objective.model_copy(update={"id": "other"}),
    })})
    encoded = encode_request(other, trains[0].inputs)
    other = restore_encoded_spec(encoded.data, (encoded.documents | dict(plan.documents)).__getitem__)
    decoded = [*(restore_encoded_spec(plan.requests[train.id], plan.documents.__getitem__) for train in trains), other]
    assert other.trial_documents.objective != decoded[0].trial_documents.objective
    assert len({id(spec.trial_documents.model) for spec in decoded}) == 1


def test_the_checked_reply_answers_before_any_step_and_the_step_checks_complete_it(tmp_path, monkeypatch, inline_host):
    """Caught: `train-runs` waits for the compile, or its reply and the steps checked after it do not add up to the
    whole check that Run reads, for any kind of step and status."""
    from dataclasses import replace
    from threading import Event

    from tests.support.checked_runs import sent_event, with_step_checked
    from tests.support.host import admit, inline_job, job_row, token, wait_until

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    with studio(tmp_path, SMALL) as (client, _, revision):
        # Beside the Trains, Evaluates fed by them and Analyses: a Train with no Objective, which cannot run, and a
        # Train whose run failed.
        project = client.post(URL + "/op/readProject", json={}).json()
        steps = project["project"]["steps"]
        unrunnable = deepcopy(steps["train-0"])
        del unrunnable["base"]["inline"]["trial_documents"]["objective"]
        failing = deepcopy(steps["train-0"])
        failing["base"]["inline"]["seed"] = 99
        added = client.post(f"{URL}/op/createProjectFiles", json={"revision": revision, "files": [
            {"kind": "step", "id": "unrunnable", "step": unrunnable}, {"kind": "step", "id": "failing", "step": failing},
        ]})
        assert added.status_code == 200, added.text
        revision = added.json()["revision"]
        settled = client.app.state.project_folders.read_plan(project["project_id"], revision=revision)
        (run,) = (run for run in settled.plan.runs if run.key.step == "failing")
        job = replace(
            inline_job("failing", "raise RuntimeError('Loss became NaN.')", project=settled.project_id, request=run.request_id),
            data={"manifest_root": str(settled.store_path), "label": "Failing"},
        )
        admit(inline_host, token("failing"), job)
        wait_until(lambda: job_row(inline_host, job.id, "failed"))
        with _held_steps(monkeypatch) as release:
            # An Evaluate whose subject is a Train reads the Train's metrics into its own share, and its checkpoint
            # rule's `from` is a field stored under another name, which a reply and an event must spell alike.
            subject = {"step": "train-0", "checkpoint": [{"every": 1, "from": 1}]}
            edited = client.patch(URL, json={"revision": revision, "address": {"kind": "step", "id": "evaluate-0"},
                                              "patches": [{"op": "replace", "path": "/inputs/subject", "value": subject}]})
            assert edited.status_code == 200, edited.text
            revision = edited.json()["revision"]
            checked = Event()
            with subscribed_steps(client.app.state.project_folders.step_events, [project["project_id"]], checked.set) as events:
                with counting(compose_step) as counts:
                    reply = client.get(f"{URL}/train-runs", params={"revision": revision})
                    assert reply.status_code == 200, reply.text
                    assert counts["compose_step"].calls == 0
                runs = reply.json()
                assert "step_checks" not in runs and len(runs["pending"]) == len(steps) + 2
                release()
                while runs.get("pending"):
                    assert checked.wait(HANG_SECONDS)
                    checked.clear()
                    for event in events():
                        if event.__class__.__name__ == "StudioPlanStepChecked":
                            runs = with_step_checked(runs, sent_event(event))
        whole = whole_train_runs(client, project["project_id"], revision)
    statuses = {row["key"]["step"]: row["status"] for row in whole["window_map"]["rows"]}
    assert statuses["unrunnable"] == "cannot_run" and statuses["failing"] == "failed", statuses
    del runs["step_checks"], runs["started_check"]
    merged, expected = _unordered(runs), _unordered(whole)
    for name in expected["window_map"]:
        assert merged["window_map"][name] == expected["window_map"][name], name
    assert merged == expected and runs["host_answered"] == whole["host_answered"]


def test_a_superseded_check_keeps_and_sends_the_steps_it_finished(tmp_path, monkeypatch):
    """Caught: while each check is superseded before it ends, as when Host events start them faster than one ends, no
    step's status is ever kept or sent."""
    from threading import Event

    from feedbax.contracts.jobs import StudioPlanStepChecked
    from feedbax.web.services import project_plan
    from tests.support.host import wait_until

    with studio(tmp_path, SMALL) as (client, _, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        whole_train_runs(client, project, revision)
        gates: list[Event] = []
        read = project_plan.read_settled_project_plan

        def held(*args, **kwargs):
            gate = Event()
            gates.append(gate)
            assert gate.wait(HANG_SECONDS)
            return read(*args, **kwargs)

        monkeypatch.setattr(project_plan, "read_settled_project_plan", held)
        checked = Event()
        try:
            with subscribed_steps(client.app.state.project_folders.step_events, [project], checked.set) as events:
                started = client.get(f"{URL}/train-runs", params={"revision": revision}).json()
                first = started["started_check"]
                steps = {(step["variant"], step["step_id"]) for step in started["pending"]}
                client.get(f"{URL}/train-runs", params={"revision": revision})
                wait_until(lambda: gates)
                gates[0].set()
                sent: set[tuple[str, str]] = set()
                while sent != steps:
                    assert checked.wait(HANG_SECONDS)
                    checked.clear()
                    sent |= {
                        (event.step.variant, event.step.step_id) for event in events()
                        if isinstance(event, StudioPlanStepChecked) and event.check == first
                    }
                reply = client.get(f"{URL}/train-runs", params={"revision": revision}).json()
        finally:
            for gate in gates:
                gate.set()
    assert steps
    assert {check["check"] for check in reply["step_checks"]} == {first}


class _Visits:
    """The reads of the steps, rows and elements of a plan made by one thread while it is counted."""

    def __init__(self) -> None:
        self.count = 0
        self.thread: int | None = None

    @contextmanager
    def counted(self) -> Iterator[None]:
        from threading import get_ident

        self.thread = get_ident()
        try:
            yield
        finally:
            self.thread = None


@contextmanager
def _visits(monkeypatch, *, parts: bool = True) -> Iterator[_Visits]:
    """Count, in `_Visits.counted` blocks, each attribute read of a plan's rows and elements, and of its parts unless
    not ``parts``."""
    from threading import get_ident

    from feedbax.planner.project_plan import PlannedElement, PlannedRow, PlanPart

    visits = _Visits()

    def counted(kind: type):
        read = kind.__getattribute__

        def visit(self, name):
            if visits.thread == get_ident():
                visits.count += 1
            return read(self, name)
        return visit

    with monkeypatch.context() as patch:
        for kind in (*(PlanPart,) * parts, PlannedRow, PlannedElement):
            patch.setattr(kind, "__getattribute__", counted(kind))
        yield visits


def _rechecked(
    root: Path, steps: int, step: str, monkeypatch, *, calls: tuple[bool, ...], edits: int = 0,
    visited: list[int] | None = None,
) -> tuple[set[tuple[str, str]], int, set[str], tuple[int, ...], object]:
    """What calls of `recheck` for a run of `step` do, each whether readers are checked too, after `edits` saved edits each shown: the steps they check, the Store objects they open, the
    revisions they read, the check number after each call, and the plan. ``visited`` counts the plan's parts, rows
    and elements the calls read before they hand the steps to the check."""
    from threading import Event

    from feedbax.contracts.jobs import StudioPlanStepChecked
    from feedbax.web.services import project_plan
    from tests.support.checked_runs import requested_train_runs
    from tests.support.host import wait_until

    with studio(root, steps) as (client, store, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        service = client.app.state.project_plan
        requested_train_runs(client, project, revision)
        for edit in range(edits):
            edited = client.patch(URL, json={"revision": revision, "address": {"kind": "step", "id": step},
                                              "patches": [{"op": "replace", "path": "/label", "value": f"Edit {edit}"}]})
            assert edited.status_code == 200, edited.text
            revision = edited.json()["revision"]
            requested_train_runs(client, project, revision)
        settled = client.app.state.project_folders.read_plan(project, revision=revision)
        request = next(run.request_id for run in settled.plan.runs if run.key.step == step)
        sessions = [kept for kept in service._structures.values() if kept.check is not None]
        wait_until(lambda: not any(kept.check.draining for kept in sessions))
        (kept,) = (kept for kept in sessions if kept.settled.revision == revision)
        read = project_plan.read_settled_project_plan
        revisions: set[str] = set()

        def recorded(settled, *args, **kwargs):
            revisions.add(settled.revision)
            return read(settled, *args, **kwargs)

        monkeypatch.setattr(project_plan, "read_settled_project_plan", recorded)
        arrived = Event()
        with subscribed_steps(client.app.state.project_folders.step_events, [project], arrived.set) as events:
            with _opened(store, monkeypatch) as opened:
                numbers = []
                for readers in calls:
                    if visited is None:
                        service.recheck(project, {request}, readers=readers)
                    else:
                        with _visits(monkeypatch) as visits, visits.counted():
                            service.recheck(project, {request}, readers=readers)
                        visited[0] += visits.count
                    numbers.append(kept.check.number)
                wait_until(lambda: not any(kept.check.draining for kept in sessions))
            checked = {
                (event.step.variant, event.step.step_id) for event in events()
                if isinstance(event, StudioPlanStepChecked) and event.check in numbers
            }
    return checked, sum(opened.values()), revisions, tuple(numbers), settled.plan


def test_a_runs_report_checks_again_only_the_step_that_holds_it_whatever_the_project(tmp_path, monkeypatch):
    """Caught: a running job's progress or phase checks again steps that do not hold its request, or opens results
    that grow with the project."""
    small = _rechecked(tmp_path / "small", SMALL, "train-0", monkeypatch, calls=(False,))
    large = _rechecked(tmp_path / "large", LARGE, "train-0", monkeypatch, calls=(False,))
    assert small[0] == large[0] == {("default", "train-0")}
    assert small[1] == large[1]


def test_a_runs_report_reads_only_the_shown_revision_whatever_the_edits_before_it(tmp_path, monkeypatch):
    """Caught: a running job's report checks again every revision of the project ever shown since the backend
    started, so its cost grows with each saved edit."""
    checked, _, revisions, _, _ = _rechecked(tmp_path, SMALL, "train-0", monkeypatch, calls=(False,), edits=2)
    assert checked == {("default", "train-0")} and len(revisions) == 1


def test_a_publication_checks_again_the_step_that_holds_it_and_the_steps_that_read_it(tmp_path, monkeypatch):
    """Caught: a checkpoint's publication leaves a step that reads the Train, directly or through another step, with
    the status it had before the checkpoint, or checks steps that do not read it; or finds the steps to check by
    walking every step of the plan."""
    visited = [0]
    checked, _, _, _, plan = _rechecked(tmp_path, LARGE, "evaluate-0", monkeypatch, calls=(True,), visited=visited)
    assert checked == {at for at in plan.steps if ("default", "evaluate-0") in plan.closure(at)}
    assert ("default", "report-0") in checked and len(checked) < len(plan.steps)
    assert visited[0] <= len(checked), (visited[0], len(checked))


def _host_event(client: TestClient, project: str, request: str, kind: str, *, address: str | None = None) -> None:
    """Append a Host event of ``kind`` for ``request`` to the backend's journal, as the job activity does; with
    ``address``, of a job made at that address, whose Activity row the event carries."""
    from feedbax.contracts.jobs import StudioActivityJob
    from feedbax.feeds import Cursor
    from feedbax.jobs import ActivityEntry
    from feedbax.web.services.job_activity import HostEvent

    event = {"cursor": 1, "job_id": "job", "project": project, "requests": [request], "kind": kind, "data": {}, "time": 0.0}
    row = None if address is None else StudioActivityJob(
        job_id="job", project_id=project, request_id=request, kind=request.partition(":")[0], run_key=address,
        stage_id="stage", scenario_id="scenario", label="Job", coordinates={}, status=JobStatus.FAILED,
        submitted_at_ms=0, ended_at_ms=1, allowed_actions=[],
    )
    client.app.state.journal.append(("job:job",), {"job:job": HostEvent(Cursor("host", 1), ActivityEntry(event, row))})


def _edited(client: TestClient, revision: str, step: str, edit: int) -> str:
    """Save a new label for ``step``, which changes no request id; the saved revision."""
    edited = client.patch(URL, json={"revision": revision, "address": {"kind": "step", "id": step},
                                      "patches": [{"op": "replace", "path": "/label", "value": f"Edit {edit}"}]})
    assert edited.status_code == 200, edited.text
    return edited.json()["revision"]


def _terminal_rechecked(
    root: Path, steps: int, edits: int, monkeypatch,
) -> tuple[set[tuple[str, str]], ...]:
    """What a terminal event of `evaluate-0`'s run, after `edits` saved edits each shown, checks again and admits,
    the steps that hold or read that run, and those of them with runs. Every run read is taken as quick to run again."""
    from feedbax.contracts.jobs import StudioPlanStepChecked
    from feedbax.jobs import AutomaticRuns
    from tests.support.checked_runs import requested_train_runs

    with studio(root, steps) as (client, _, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        service = client.app.state.project_plan
        requested_train_runs(client, project, revision)
        for edit in range(edits):
            revision = _edited(client, revision, "train-0", edit)
            requested_train_runs(client, project, revision)
        wait_until(lambda: _drained(client))
        plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
        request = next(run.request_id for run in plan.runs if run.key.step == "evaluate-0")
        expected = {at for at in plan.steps if ("default", "evaluate-0") in plan.closure(at)}
        runnable = {at for at in expected if plan.runs_of([at])}
        admitted: set[tuple[str, str]] = set()
        monkeypatch.setattr(service.jobs, "choose_automatic_runs", lambda settled, attempts, reads, steps=None: (
            AutomaticRuns(tuple(run.key for run in settled.plan.runs_of(steps)))
        ))
        monkeypatch.setattr(service.jobs, "admit_automatic", lambda folders, settled, runs: admitted.update(
            (key.variant, key.step) for key in runs.keys
        ))
        number = service._shown[project].check.number
        seen: set[tuple[str, str]] = set()
        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as events:

            def checked() -> set[tuple[str, str]]:
                seen.update(
                    (event.step.variant, event.step.step_id) for event in events()
                    if isinstance(event, StudioPlanStepChecked) and event.check > number
                )
                return seen

            _host_event(client, project, request, "terminal")
            wait_until(lambda: expected <= checked() and runnable <= admitted and _drained(client))
            return checked(), admitted, expected, runnable


def test_a_terminal_event_checks_again_and_admits_its_steps_and_their_readers_whatever_the_project_or_its_edits(
    tmp_path, monkeypatch,
):
    """Caught: a job's terminal event makes the whole project be checked again, or checks again steps that neither
    hold nor read its run, or admits no automatic run of those steps until a window reads its whole plan, or admits
    runs of steps it did not check. Varies the rest of the project and the saved edits before it."""
    for name, (steps, edits) in {"small": (SMALL, 0), "rest of the project": (LARGE, 0), "edits": (SMALL, 2)}.items():
        checked, admitted, expected, runnable = _terminal_rechecked(
            tmp_path / name.replace(" ", "-"), steps, edits, monkeypatch,
        )
        assert checked == expected and admitted == runnable, name
        assert ("default", "report-0") in runnable, name


def test_a_window_that_asks_for_no_automatic_run_starts_none_and_keeps_none_from_another(tmp_path, monkeypatch):
    """Caught: `scripts/window_reads.py`, which must start no run, has its check or a later event admit automatic
    runs; or its reads of a project another window shows keep that window's automatic runs from starting."""
    from feedbax.jobs import AutomaticRuns
    from tests.support.checked_runs import requested_train_runs

    admitted: list[tuple] = []
    with studio(tmp_path, SMALL) as (client, _, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        jobs = client.app.state.project_plan.jobs
        monkeypatch.setattr(jobs, "choose_automatic_runs", lambda settled, attempts, reads, steps=None: (
            AutomaticRuns(tuple(run.key for run in settled.plan.runs_of(steps)))
        ))
        monkeypatch.setattr(jobs, "admit_automatic", lambda folders, settled, runs: admitted.append(runs.keys))

        def read_only() -> None:
            reply = client.get(
                f"/api/projects/{project}/train-runs", params={"revision": revision, "automatic": False},
            )
            assert reply.status_code == 200, reply.text

        def checked() -> bool:
            kept = client.app.state.project_plan._shown[project]
            return bool(kept.order) and set(kept.order) <= kept.checked.keys() and _drained(client)

        read_only()
        wait_until(checked)
        plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
        request = next(run.request_id for run in plan.runs if run.key.step == "evaluate-0")
        _host_event(client, project, request, "terminal")
        wait_until(lambda: client.app.state.project_plan._shown[project].check.number > 1 and checked())
        assert not any(admitted)
        requested_train_runs(client, project, revision)
        read_only()
        wait_until(lambda: any(admitted))


def test_a_save_that_changes_no_request_reads_no_status_and_an_event_reads_only_those_it_names(
    tmp_path, monkeypatch, inline_host,
):
    """Caught: a status is kept by compile session or revision, so each save reads the statuses of every row again
    though no request changed; or a kept status outlives an event that changes it, or an event reads the statuses of
    rows that neither hold nor read its run. Varies the rest of the project."""
    from feedbax.jobs import PlanJobReader
    from tests.support.checked_runs import requested_train_runs

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    read: list[str] = []
    original = PlanJobReader.read_plan_attempts

    def counted(self, *, requests, **kwargs):
        read.extend(requests)
        return original(self, requests=requests, **kwargs)

    monkeypatch.setattr(PlanJobReader, "read_plan_attempts", counted)
    for steps in (SMALL, LARGE):
        with studio(tmp_path / str(steps), steps) as (client, _, revision):
            project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
            assert client.get("/api/jobs", params={"project": project}).status_code == 200
            requested_train_runs(client, project, revision)
            wait_until(lambda: _drained(client))
            assert read, steps
            read.clear()
            revision = _edited(client, revision, "train-0", 0)
            requested_train_runs(client, project, revision)
            wait_until(lambda: _drained(client))
            assert read == [], steps
            plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
            request = next(run.request_id for run in plan.runs if run.key.step == "evaluate-0")
            closure = [at for at in plan.steps if ("default", "evaluate-0") in plan.closure(at)]
            expected = {run.request_id for run in plan.runs_of(closure)} | {
                node.request_id for node in plan.light_requests_of(closure).values()
            }
            _host_event(client, project, request, "progress")
            wait_until(lambda request=request: request in read and _drained(client))
            assert set(read) == {request}, steps
            read.clear()
            _host_event(client, project, request, "terminal")
            wait_until(lambda expected=expected: expected <= set(read) and _drained(client))
            assert set(read) == expected, steps


@contextmanager
def _status_reads(monkeypatch, inline_host) -> Iterator[list[tuple[frozenset[str], frozenset[str]]]]:
    """Each read of statuses while the block runs, as its requests and addresses, with the inline Host as the Host."""
    from feedbax.jobs import PlanJobReader

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    reads: list[tuple[frozenset[str], frozenset[str]]] = []
    original = PlanJobReader.read_plan_attempts

    def counted(self, *, requests, addresses=(), **kwargs):
        reads.append((frozenset(requests), frozenset(addresses)))
        return original(self, requests=requests, addresses=addresses, **kwargs)

    monkeypatch.setattr(PlanJobReader, "read_plan_attempts", counted)
    yield reads


def test_an_earlier_revisions_job_at_a_shown_rows_address_reads_that_row_again(tmp_path, monkeypatch, inline_host):
    """Caught: the event of a job an earlier revision made at a row's address, whose request the shown revision holds
    no row of, leaves the row's kept status as it was, so the row shows that job as it was; or it reads rows at other
    addresses."""
    from feedbax.jobs import plan_attempt_key
    from tests.support.checked_runs import requested_train_runs

    with _status_reads(monkeypatch, inline_host) as reads, studio(tmp_path, SMALL) as (client, _, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        assert client.get("/api/jobs", params={"project": project}).status_code == 200
        requested_train_runs(client, project, revision)
        wait_until(lambda: _drained(client))
        plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
        (run,) = (run for run in plan.runs if run.key.step == "evaluate-0")
        address = plan_attempt_key(run.key)
        reads.clear()
        _host_event(client, project, "evaluate:" + "0" * 64, "terminal", address=address)
        wait_until(lambda: reads and _drained(client))
        assert reads == [(frozenset({run.request_id}), frozenset({address}))]


class _Machines:
    """An owner of machines whose state the test sets, sent to each follower as it moves."""

    controllers: tuple[Path, ...] = ()

    def __init__(self) -> None:
        from feedbax.contracts.execution_target import ExecutionTargets
        from feedbax.contracts.jobs import RemoteRunsState

        self.document = RemoteRunsState(
            version=0, catalog_version=0, catalog=ExecutionTargets(default="local", targets=()),
            machines=[], queued=[], openings=[], cursors=[],
        )
        self.venue_events: list = []
        self.followers: list = []

    def venue_history(self, stream, *, after: int, through: int, projects):
        from feedbax.contracts.jobs import StudioJobEventHistory

        return StudioJobEventHistory(
            cursor=through, events=[event for event in self.venue_events if event.project_id in projects],
        )

    def state(self, after: int | None = None, wait: float = 0):
        return None if after == self.document.version else self.document

    def follow(self, receive):
        from threading import Thread

        self.followers.append(receive)
        Thread(target=receive, args=(self.document,), daemon=True).start()
        return lambda: self.followers.remove(receive)

    def move(self, **changes) -> None:
        self.document = self.document.model_copy(update={"version": self.document.version + 1, **changes})
        for receive in tuple(self.followers):
            receive(self.document)


def test_a_machines_change_reads_only_the_statuses_of_the_request_it_changed_whatever_the_project_or_its_edits(
    tmp_path, monkeypatch, inline_host,
):
    """Caught: a change of the machines' state leaves the statuses of the requests it changed as they were until a
    window reads its whole plan; or it reads statuses of requests it did not change, of rows that neither hold nor read
    them, in proportion to the project or its edits, or any status when it changed no request's facts (spending, the
    catalog). An opening's progress reads only its own request."""
    from uuid import uuid4

    from feedbax.contracts.jobs import RemoteOpening, RemoteOpeningRow, StudioSavedTrainKey
    from tests.support.checked_runs import requested_train_runs

    for name, (steps, edits) in {"small": (SMALL, 0), "rest of the project": (LARGE, 0), "edits": (SMALL, 2)}.items():
        machines = _Machines()
        root = tmp_path / name.replace(" ", "-")
        with _status_reads(monkeypatch, inline_host) as reads, studio(root, steps, machines) as (
            client, _, revision,
        ), ExitStack() as stack:
            project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
            remote = client.app.state.remote_runs
            assert client.get("/api/jobs", params={"project": project}).status_code == 200
            requested_train_runs(client, project, revision)
            for edit in range(edits):
                revision = _edited(client, revision, "train-0", edit)
                requested_train_runs(client, project, revision)
            wait_until(lambda: _drained(client))
            settled = client.app.state.project_folders.read_plan(project, revision=revision)
            plan = settled.plan
            (run,) = (run for run in plan.runs if run.key.step == "evaluate-0")
            closure = [at for at in plan.steps if ("default", "evaluate-0") in plan.closure(at)]
            expected = {run.request_id for run in plan.runs_of(closure)} | {
                node.request_id for node in plan.light_requests_of(closure).values()
            }

            session = uuid4()

            def opening(step: str | None, session=session, project=project, settled=settled, run=run) -> RemoteOpening:
                return RemoteOpening(
                    session_id=session, profile="machine", project=project, store=str(settled.store_path), rows=[
                        RemoteOpeningRow(
                            key=StudioSavedTrainKey(variant="default", step="evaluate-0", row=run.key.row),
                            request_id=run.request_id, status=JobStatus.QUEUED, reason=None, opening_step=step, job_id=None,
                        ),
                    ],
                )

            stack.enter_context(remote.shown())
            wait_until(lambda remote=remote: remote.followed_version is not None and _drained(client))
            reads.clear()
            machines.move(catalog_version=1)
            machines.move(openings=[opening(None)])
            wait_until(
                lambda expected=expected: expected <= {request for requests, _ in reads for request in requests} and _drained(client),
            )
            assert {request for requests, _ in reads for request in requests} == expected, name
            reads.clear()
            machines.move(openings=[opening("connecting")])
            wait_until(lambda: reads and _drained(client))
            assert {request for requests, _ in reads for request in requests} == {run.request_id}, name


def test_a_venue_event_reads_the_statuses_of_its_requests_holders_and_readers_and_no_other_whatever_the_project(
    tmp_path, monkeypatch, inline_host,
):
    """Caught: a venue's event for a shown request leaves the statuses of the steps that hold or read it as they were
    until a window reads its whole plan; or it reads statuses of requests whose steps neither hold nor read it, in
    proportion to the rest of the project. Varies the rest of the project."""
    from uuid import uuid4

    from feedbax.contracts.jobs import StudioJobEvent, StudioVenueCursor
    from tests.support.checked_runs import requested_train_runs

    for name, steps in {"small": SMALL, "rest of the project": LARGE}.items():
        machines = _Machines()
        with _status_reads(monkeypatch, inline_host) as reads, studio(tmp_path / name.replace(" ", "-"), steps, machines) as (
            client, _, revision,
        ), ExitStack() as stack:
            project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
            assert client.get("/api/jobs", params={"project": project}).status_code == 200
            requested_train_runs(client, project, revision)
            wait_until(lambda: _drained(client))
            plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
            (run,) = (run for run in plan.runs if run.key.step == "evaluate-0")
            closure = [at for at in plan.steps if ("default", "evaluate-0") in plan.closure(at)]
            expected = {run.request_id for run in plan.runs_of(closure)} | {
                node.request_id for node in plan.light_requests_of(closure).values()
            }
            machines.venue_events = [StudioJobEvent(
                cursor=1, job_id="venue-job", project_id=project, request_id=run.request_id, kind="terminal", data={},
            )]
            remote = client.app.state.remote_runs
            stack.enter_context(remote.shown())
            wait_until(lambda remote=remote: remote.followed_version is not None and _drained(client))
            reads.clear()
            machines.move(cursors=[StudioVenueCursor(session_id=uuid4(), stream_id="stream", cursor=1)])
            wait_until(
                lambda expected=expected: expected <= {request for requests, _ in reads for request in requests} and _drained(client),
            )
            assert {request for requests, _ in reads for request in requests} == expected, name


@contextmanager
def _recorded_files(
    client: TestClient, monkeypatch, *, others: int,
) -> Iterator[tuple[str, Path, Callable[[], set[tuple[str, str]]], Any]]:
    """The populated project's saved results, as if the run of `evaluate-0` had read the data file `data/recorded.bin`
    and every other run with a result `others` other data files; with the project's id, the recorded file by the name
    its readers give it, the steps
    whose shares the event connection received since the last call, and the plan. Its runs read no data file, so
    their records are given the files as they are read."""
    from hashlib import sha256
    from threading import Event

    from feedbax.contracts.code_validity import FileSnapshot, SourcePath
    from feedbax.contracts.jobs import StudioPlanStepChecked
    from feedbax.validity import project_admission

    project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
    folder = client.app.state.project_folders.read_plan(project, revision=None)
    root = folder.project_root
    (root / "data").mkdir()

    def snapshot(name: str) -> FileSnapshot:
        path = root / "data" / name
        path.write_bytes(name.encode())
        return FileSnapshot(path=SourcePath(scope="project", path=f"data/{name}"), sha256=sha256(name.encode()).hexdigest())

    recorded = snapshot("recorded.bin")
    other = tuple(snapshot(f"other-{index}.bin") for index in range(others))
    files = {run.request_id: other for run in folder.plan.runs} | {
        run.request_id: (recorded,) for run in folder.plan.runs if run.key.step == "evaluate-0"
    }
    recorded_files = project_admission.recorded_files

    def read(view, published):
        added = files.get(published.receipt.request.id, ())
        return recorded_files(view, published) | {(file.path, file.sha256, False) for file in added}

    monkeypatch.setattr(project_admission, "recorded_files", read)
    arrived = Event()
    with subscribed_steps(client.app.state.project_folders.step_events, [project], arrived.set) as events:

        def checked() -> set[tuple[str, str]]:
            return {
                (event.step.variant, event.step.step_id) for event in events() if isinstance(event, StudioPlanStepChecked)
            }

        yield project, root / "data" / "recorded.bin", checked, folder.plan


def _evaluate_state(client: TestClient, project: str, revision: str) -> str:
    (row,) = (
        row for row in whole_train_runs(client, project, revision)["window_map"]["evaluations"]
        if row["key"]["step"] == "evaluate-0"
    )
    return row["result"]["validity"]["state"]


def _drained(client: TestClient) -> bool:
    return not any(kept.check is not None and kept.check.draining for kept in client.app.state.project_plan._structures.values())


def test_a_changed_data_file_checks_again_only_the_rows_that_read_it_and_a_warm_check_stats_no_file(
    tmp_path, monkeypatch,
):
    """Caught: a check that stats every file a kept status read, so its cost grows with the results' recorded files;
    a changed data file that leaves its row's status as it was, or that checks again rows whose results did not read
    it, or rows in proportion to the project, the other files recorded or the checks made before.

    Varies the rows with results, the other files their results recorded, and the earlier checks."""
    from tests.support.checked_runs import requested_train_runs

    variants = {
        "small": (SMALL, 0, 1), "rest of the project": (LARGE, 0, 1), "other files": (SMALL, 8, 1),
        "earlier checks": (SMALL, 0, 3),
    }
    for name, (steps, others, checks) in variants.items():
        root = tmp_path / name.replace(" ", "-")
        with silent_backend_files(monkeypatch), studio(root, steps) as (client, _, revision), _recorded_files(
            client, monkeypatch, others=others,
        ) as (project, recorded, checked, plan):
            for _ in range(checks):
                requested_train_runs(client, project, revision)
            wait_until(lambda: _drained(client))
            stats: Counter[str] = Counter()
            with monkeypatch.context() as patch:
                for call in ("stat", "lstat"):
                    def counted(path, *args, _original=getattr(os, call), _stats=stats, **kwargs):
                        # The file source's own scan of a folder it begins to watch is not the check's.
                        _stats[os.fspath(path)] += "/data/" in os.fspath(path) and threading.current_thread().name != "file-feed"
                        return _original(path, *args, **kwargs)
                    patch.setattr(os, call, counted)
                assert _evaluate_state(client, project, revision) == "current"
            assert stats.total() == 0, (name, +stats)
            wait_until(lambda: _drained(client))
            checked()
            recorded.write_bytes(b"changed")
            client.app.state.job_service.kept_validity.files.read([str(recorded)])
            rechecked: set[tuple[str, str]] = set()
            wait_until(lambda rechecked=rechecked: (
                rechecked.update(checked()), ("default", "evaluate-0") in rechecked and _drained(client),
            )[1])
            rechecked |= checked()
            assert rechecked == {at for at in plan.steps if ("default", "evaluate-0") in plan.closure(at)}, name
            assert _evaluate_state(client, project, revision) == "stale", name


def test_a_commands_status_answers_for_a_replaced_data_file_before_the_watcher_tells(tmp_path, monkeypatch):
    """Caught: a command's status that answers by a row's kept status while the file source has not told that a data
    file its result read was replaced (its event not yet delivered, or dropped by the kernel), so a script that
    replaces the file and asks is told the row is current; or a command that finds the change and leaves a window's
    status as it was. The source's watcher reports nothing here."""
    with silent_backend_files(monkeypatch), studio(tmp_path, SMALL) as (client, _, revision), _recorded_files(
        client, monkeypatch, others=0,
    ) as (project, recorded, _, _):
        assert _evaluate_state(client, project, revision) == "current"
        wait_until(lambda: _drained(client))
        recorded.write_bytes(b"replaced")
        code, out, err = command(client.app.state, "status", tmp_path / NAME, "evaluate-0", "--json")
        assert code == 0, err
        (row,) = (
            row for row in json.loads(out)["window_map"]["evaluations"] if row["key"]["step"] == "evaluate-0"
        )
        assert row["result"]["validity"]["state"] == "stale"
        assert _evaluate_state(client, project, revision) == "stale"


@pytest.mark.real_process("The operating system must really deliver the replaced file's event to the backend's watcher.")
def test_a_replaced_data_file_turns_its_row_stale_and_its_content_restored_turns_it_back(tmp_path, monkeypatch):
    """Caught: a data file replaced while nothing else happens, which leaves the status of the row whose result read
    it as it was until something else checks the row; or content restored that leaves the row out of date."""
    from feedbax.contracts.jobs import StudioPlanStepChecked
    from tests.support.checked_runs import requested_train_runs

    with studio(tmp_path, SMALL) as (client, _, revision), _recorded_files(
        client, monkeypatch, others=0,
    ) as (project, recorded, _, _):
        events = client.app.state.project_folders.step_events
        requested_train_runs(client, project, revision)
        wait_until(lambda: _drained(client))
        original = recorded.read_bytes()
        with subscribed_steps(events, [project]) as shares:

            def state() -> str | None:
                states = [
                    row.result.validity.state
                    for event in shares() if isinstance(event, StudioPlanStepChecked)
                    for row in (event.runs.window_map.evaluations if event.runs.window_map else ())
                    if row.key.step == "evaluate-0" and row.result is not None and row.result.validity is not None
                ]
                return states[-1] if states else None

            for content, expected in ((b"replaced", "stale"), (original, "current")):
                staged = recorded.with_suffix(".staged")
                staged.write_bytes(content)
                os.replace(staged, recorded)
                assert wait_until(lambda: (found := state()) is not None and found) == expected


def _retire_in_process(store: Path, requests: list[str]) -> None:
    from feedbax.persistence.retirement import apply_retirement, plan_retirement, select_attempts

    provider = ImmutableArtifactBlobProvider(store)
    held = [request for request in requests if SuccessView(provider).authored_ref(request) is not None]
    planned = plan_retirement(provider, select_attempts(provider, requests=held, selectors=("test",)))
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))


def _retire_in_another_process(store: Path, requests: list[str]) -> None:
    import subprocess

    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from tests.test_studio_costs import _retire_in_process\n"
        "_retire_in_process(Path(sys.argv[1]), sys.argv[2:])\n"
    )
    subprocess.run([sys.executable, "-c", script, str(store), *requests], check=True, cwd=Path(__file__).parents[1])


def _retired_rows(
    root: Path, steps: int, monkeypatch, retire: Callable[[Path, list[str]], None],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], bool]:
    """Retire with ``retire``, once every shown step is checked, the results of ``evaluate-0`` and of the steps that
    read it, as a retirement keeps no result that reaches one it retires: the steps checked again, the steps retired,
    and whether the share of ``evaluate-0``'s row shows no result."""
    from feedbax.contracts.jobs import StudioPlanStepChecked
    from tests.support.checked_runs import requested_train_runs

    with studio(root, steps) as (client, store, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
        readers = {at for at in plan.steps if ("default", "evaluate-0") in plan.closure(at)}
        requests = [
            *(run.request_id for run in plan.runs_of(readers)), *(element.request_id for element in plan.light_requests_of(readers).values()),
        ]
        requested_train_runs(client, project, revision)
        wait_until(lambda: _drained(client))
        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as shares:
            retire(store, requests)
            checked: list[StudioPlanStepChecked] = []
            wait_until(lambda: (
                checked.extend(event for event in shares() if isinstance(event, StudioPlanStepChecked)),
                any(event.step.step_id == "evaluate-0" for event in checked) and _drained(client),
            )[1])
            checked.extend(event for event in shares() if isinstance(event, StudioPlanStepChecked))
        (row,) = (
            row for event in checked if event.step.step_id == "evaluate-0"
            for row in event.runs.window_map.evaluations if row.key.step == "evaluate-0"
        )
        return {(event.step.variant, event.step.step_id) for event in checked}, readers, row.result is None


def test_a_result_retired_checks_again_its_row_and_its_readers_and_no_other_whatever_the_project(
    tmp_path, monkeypatch,
):
    """Caught: a result retired while no Host event happens, which leaves the statuses of its row and of the rows that
    read it as they were until something else checks them; or a Store change that checks again rows whose statuses
    did not read it, or rows in proportion to the project."""
    for steps in (SMALL, LARGE):
        with silent_backend_files(monkeypatch):
            checked, readers, retired = _retired_rows(tmp_path / str(steps), steps, monkeypatch, _retire_in_process)
        assert checked == readers and retired, (steps, checked, readers)


@pytest.mark.real_process("Another process must really write the Store, so the backend learns of it from the journal file.")
def test_a_result_retired_by_another_process_checks_again_its_row_and_its_readers(tmp_path, monkeypatch):
    """Caught: a result retired by a command or script outside the backend, which leaves the window's statuses of its
    row and of the rows that read it as they were."""
    checked, readers, retired = _retired_rows(tmp_path, SMALL, monkeypatch, _retire_in_another_process)
    assert checked == readers and retired, (checked, readers)


@pytest.mark.parametrize("reports", [1, 16])
def test_a_whole_check_sends_every_step_and_admits_while_reports_arrive_faster_than_it_reads(
    tmp_path, monkeypatch, reports,
):
    """Caught: while a running job reports faster than a whole check reads, as on a project whose whole check is
    slower than a Train's report interval, some step's status is never sent or automatic runs are never admitted,
    until the job stops reporting."""
    from feedbax.contracts.jobs import StudioPlanStepChecked
    from feedbax.web.services import project_plan
    from tests.support.host import wait_until

    limit = 64
    """The reads after which the job stops reporting if the whole check has not ended."""
    with studio(tmp_path, SMALL) as (client, _, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        service = client.app.state.project_plan
        settled = client.app.state.project_folders.read_plan(project, revision=revision)
        request = next(run.request_id for run in settled.plan.runs if run.key.step == "train-0")
        whole_train_runs(client, project, revision)
        sent: list[tuple[int, tuple[str, str]]] = []
        admitted: list[int] = []
        reads: list[bool] = []
        """For each read, whether reports arrived during it."""
        read = project_plan.read_settled_project_plan

        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as events:

            def reported(*args, **kwargs):
                sent.extend(
                    (event.check, (event.step.variant, event.step.step_id)) for event in events()
                    if isinstance(event, StudioPlanStepChecked)
                )
                ended = admitted and {at for _, at in sent} == set(settled.plan.steps)
                reads.append(not ended and len(reads) < limit)
                if reads[-1]:
                    for _ in range(reports):
                        service.recheck(project, {request}, readers=False)
                return read(*args, **kwargs)

            monkeypatch.setattr(project_plan, "read_settled_project_plan", reported)
            monkeypatch.setattr(service.jobs, "admit_automatic", lambda *args: admitted.append(len(reads)))
            reply = client.get(f"{URL}/train-runs", params={"revision": revision}).json()
            wait_until(lambda: reads and not reads[-1] and not service._shown[project].check.draining)
    assert all(reads[:-1]) and len(reads) <= limit
    assert {at for check, at in sent if check >= reply["started_check"]} == set(settled.plan.steps)
    assert len(admitted) == 1


@contextmanager
def _python_calls() -> Iterator[list[int]]:
    """Count the Python function calls every thread makes while the block runs, in the yielded list's one item."""
    monitoring = sys.monitoring
    tool = next(identifier for identifier in range(6) if monitoring.get_tool(identifier) is None)
    calls = [0]

    def started(code, offset):
        calls[0] += 1

    monitoring.use_tool_id(tool, __name__)
    try:
        monitoring.register_callback(tool, monitoring.events.PY_START, started)
        monitoring.set_events(tool, monitoring.events.PY_START)
        yield calls
    finally:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)


def _whole_check_calls(root: Path, steps: int, width: int) -> int:
    """The Python calls of one whole check of the swept project of ``steps`` steps of ``width`` runs, compiled."""
    from threading import Event

    from tests.support.populated_project import swept_project

    save_project(root / NAME, swept_project(steps, width))
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        opened = client.post(URL + "/op/readProject", json={}).json()
        project, revision = opened["project_id"], opened["revision"]
        folders = client.app.state.project_folders
        folders.read_plan(project, revision=revision)
        checked = Event()
        with subscribed_steps(folders.step_events, [project], checked.set) as events, _python_calls() as calls:
            reply = client.get(f"{URL}/train-runs", params={"revision": revision})
            assert reply.status_code == 200, reply.text
            pending = {(step["variant"], step["step_id"]) for step in reply.json()["pending"]}
            assert len(pending) == steps
            while pending:
                assert checked.wait(HANG_SECONDS)
                checked.clear()
                pending -= {
                    (event.step.variant, event.step.step_id) for event in events()
                    if event.__class__.__name__ == "StudioPlanStepChecked"
                }
    return calls[0]


def test_a_whole_checks_calls_grow_with_its_rows_whether_steps_or_runs_per_step_grow(tmp_path, monkeypatch):
    """Caught: a whole check rebuilds a plan-wide value for each row (rows squared), or walks the whole plan for each
    step (steps times rows)."""
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    steps, width = 10, 3
    base = _whole_check_calls(tmp_path / "base", steps, width)
    more_steps = _whole_check_calls(tmp_path / "steps", 2 * steps, width)
    wider = _whole_check_calls(tmp_path / "wider", steps, 2 * width)
    assert more_steps < 2 * base and wider < 2 * base, (base, more_steps, wider)


def _first_compile_calls(root: Path, steps: int, width: int, forget: Callable[[], None]) -> int:
    """The Python calls of the first compile of the swept project of ``steps`` steps of ``width`` runs, each compiled
    step told to Studio's listener."""
    from tests.support.populated_project import swept_project

    save_project(root / NAME, swept_project(steps, width))
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        opened = client.post(URL + "/op/readProject", json={}).json()
        forget()
        with _python_calls() as calls:
            client.app.state.project_folders.read_plan(opened["project_id"], revision=opened["revision"])
    return calls[0]


def test_a_first_compiles_calls_grow_with_its_rows_whether_steps_or_runs_per_step_grow(
    tmp_path, monkeypatch, first_compile,
):
    """Caught: each compiled step copies or derives again the plan of the steps before it, or the compile's work kept
    for them (steps times rows)."""
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    steps, width = 10, 3
    base = _first_compile_calls(tmp_path / "base", steps, width, first_compile)
    more_steps = _first_compile_calls(tmp_path / "steps", 2 * steps, width, first_compile)
    wider = _first_compile_calls(tmp_path / "wider", steps, 2 * width, first_compile)
    assert more_steps < 2 * base and wider < 2 * base, (base, more_steps, wider)


def test_a_plan_published_after_a_step_shares_every_part_of_the_plan_before_it(tmp_path):
    """Caught: a step's plan copies or rebuilds what earlier steps compiled, so publishing each step costs the whole
    plan so far."""
    from tests.support.populated_project import swept_project

    save_project(tmp_path / NAME, swept_project(10, 3))
    folders = ProjectFolder(tmp_path, application_registries())
    plans = []
    folders.on_steps_compiled(lambda settled, compiled: plans.append((settled.plan, compiled.steps)))
    whole = folders.read_plan(NAME, revision=folders.read(NAME).revision).plan
    folders.close()
    assert len(plans) > 1 and whole.parts.keys() == {at for _, steps in plans for at in steps}
    for (before, _), (after, steps) in zip(plans, plans[1:]):
        assert after.parts.keys() == before.parts.keys() | set(steps)
        assert all(after.parts[at] is part for at, part in before.parts.items())


def _demand_calls(root: Path, steps: int, revisions: int, step: str = "report-0", readers: int = 0) -> int:
    """The Python calls of the compile of ``step`` of the swept project of ``steps`` steps, and the steps it reads, in
    a revision that relabels its Train, after ``revisions`` earlier revisions were each compiled whole; ``readers``
    more Analyzes read the first Evaluate. The revision's files are read before."""
    from feedbax.planner.compile_session import answering
    from tests.support.populated_project import swept_project

    project = swept_project(steps, 3)
    for reader in range(readers):
        project.steps[f"reader-{reader}"] = project.steps["velocity-analysis-0"].model_copy(
            update={"label": f"Reader {reader}"},
        )
    folders = ProjectFolder(root, application_registries())
    for revision in range(revisions + 1):
        project.steps["train-0"].label = f"Train {revision}"
        save_project(root / NAME, project)
        saved = folders.read(NAME).revision
        if revision < revisions:
            folders.read_plan(NAME, revision=saved)
    location = folders.locations.named(NAME)
    text = folders._read_authored_snapshot(location, revision=saved, declaration=None)
    with answering(), _python_calls() as calls:
        folders._compile(location, text, steps={("default", step)})
    folders.close()
    return calls[0]


def test_a_one_step_read_does_not_grow_with_the_rest_of_the_project_or_its_earlier_revisions(tmp_path, first_compile):
    """Caught: a read that asks for one step and the steps it reads pays for the project's other steps, or for each
    revision compiled before it."""
    _demand_calls(tmp_path / "warm", 10, 1)
    base = _demand_calls(tmp_path / "base", 10, 1)
    larger = _demand_calls(tmp_path / "larger", 20, 1)
    older = _demand_calls(tmp_path / "older", 10, 5)
    assert larger < 1.1 * base and older < 1.1 * base, (base, larger, older)


def test_a_read_of_an_evaluate_does_not_grow_with_its_readers_the_rest_of_the_project_or_its_earlier_revisions(
    tmp_path, first_compile,
):
    """Caught: compiling an Evaluate's step compiles or derives for the readers that name its fields, or pays for the
    project's other steps or each revision compiled before it."""
    _demand_calls(tmp_path / "warm", 10, 1, "evaluate-0")
    calls = {
        (steps, revisions, readers): _demand_calls(
            tmp_path / f"{steps}-{revisions}-{readers}", steps, revisions, "evaluate-0", readers,
        )
        for steps, revisions, readers in ((10, 1, 0), (10, 1, 3), (10, 1, 10), (20, 1, 0), (10, 5, 0))
    }
    base = calls[10, 1, 0]
    assert all(count < 1.1 * base for count in calls.values()), calls


@contextmanager
def _stepwise(root: Path, steps: int, monkeypatch) -> Iterator[tuple[TestClient, str, Callable[[], ProjectPlan]]]:
    """A Studio over the swept project of ``steps`` steps whose statuses were asked for while every compile step is
    held; the function given lets one more step compile, and returns the plan once it has."""
    from threading import Semaphore

    from feedbax.planner.compile_session import CompileSession
    from tests.support.populated_project import swept_project

    save_project(root / NAME, swept_project(steps, 3))
    allowed, ended = Semaphore(0), [False]
    step = CompileSession._step

    def held(self, at):
        assert ended[0] or allowed.acquire(timeout=HANG_SECONDS)
        return step(self, at)

    monkeypatch.setattr(CompileSession, "_step", held)
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        try:
            opened = client.post(URL + "/op/readProject", json={}).json()
            project = opened["project_id"]
            asked = client.get(f"{URL}/train-runs", params={"revision": opened["revision"]})
            assert asked.status_code == 200, asked.text
            kept = client.app.state.project_plan._shown[project]

            def advance() -> ProjectPlan:
                before = len(kept.settled.plan.parts) if kept.settled is not None else 0
                allowed.release()
                wait_until(lambda: kept.settled is not None and len(kept.settled.plan.parts) > before)
                return kept.settled.plan

            yield client, project, advance
        finally:
            ended[0] = True
            allowed.release(steps)


def test_a_check_again_during_a_compile_checks_a_step_compiled_after_an_earlier_check_again(tmp_path, monkeypatch):
    """Caught: a check again during a compile finds the steps that hold its requests only among the steps compiled
    when an earlier check again looked, so a step compiled since keeps the status it had."""
    from feedbax.contracts.jobs import StudioPlanStepChecked

    with _stepwise(tmp_path, 10, monkeypatch) as (client, project, advance):
        service = client.app.state.project_plan
        kept = service._shown[project]
        first = advance()
        service.recheck(project, {first.runs[0].request_id}, readers=False)
        later = advance()
        (at, part), *_ = ((at, part) for at, part in later.parts.items() if at not in first.parts)
        wait_until(lambda: not kept.check.draining)
        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as events:
            service.recheck(project, {part.runs[0].request_id}, readers=False)
            number = kept.check.number
            wait_until(lambda: not kept.check.draining)
            checked = {
                (event.step.variant, event.step.step_id) for event in events()
                if isinstance(event, StudioPlanStepChecked) and event.check == number
            }
    assert at in checked


@pytest.mark.parametrize(("asked", "steps", "seen"), [(1, 10, 0), (4, 10, 0), (1, 40, 0), (1, 10, 100)])
def test_checks_again_after_each_compiled_step_visit_each_row_at_most_once_over_the_compile(
    asked, steps, seen, tmp_path, monkeypatch,
):
    """Caught: a check again finds the steps that hold its requests by walking every row compiled so far, so checks
    again made as a compile goes on visit steps times rows."""
    from threading import get_ident

    from feedbax.planner.project_plan import PlannedElement, PlannedRow

    visited, reader = [0], [None]

    def counted(kind: type):
        read = kind.__getattribute__

        def request_read(self, name):
            if name == "request_id" and reader[0] == get_ident():
                visited[0] += 1
            return read(self, name)
        return request_read

    with _stepwise(tmp_path, steps, monkeypatch) as (client, project, advance):
        service = client.app.state.project_plan
        before: Mapping[tuple[str, str], object] = {}
        plan = advance()
        service.recheck(project, {f"seen-{event}" for event in range(seen)}, readers=False)
        while True:
            requests = [run.request_id for at, part in plan.parts.items() if at not in before for run in part.runs]
            with monkeypatch.context() as patch:
                for kind in (PlannedRow, PlannedElement):
                    patch.setattr(kind, "__getattribute__", counted(kind))
                reader[0] = get_ident()
                service.recheck(project, requests[:asked], readers=False)
                reader[0] = None
            if len(plan.parts) == steps:
                break
            before, plan = plan.parts, advance()
    bound = len(plan.runs) + len(plan.light_requests)
    assert visited[0] <= bound, (visited[0], bound)


def _admission_visits(root: Path, steps: int, asked: int, monkeypatch) -> int:
    """The plan's rows and elements that admitting the first run of the Reports of the first ``asked`` groups of the
    swept project of ``steps`` steps reads, its whole plan compiled, up to the Host."""
    from feedbax.jobs import JobService
    from feedbax.planner.project_plan import RunKey
    from feedbax.web.services.project_plan import admit_run_selection
    from tests.support.populated_project import swept_project

    class Admitted(Exception):
        pass

    def admit(self, token, folders, decide, **_):
        decide()
        raise Admitted

    save_project(root / NAME, swept_project(steps, 3))
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        opened = client.post(URL + "/op/readProject", json={}).json()
        project, revision = opened["project_id"], opened["revision"]
        folders = client.app.state.project_folders
        plan = folders.read_plan(project, revision=revision).plan
        targets = [
            next(iter(plan.runs_of({("default", f"report-{group}")}))).key for group in range(asked)
        ]
        assert all(isinstance(key, RunKey) for key in targets)
        trains = [run.key for group in range(asked) for run in plan.runs_of({("default", f"train-{group}")})]
        read = client.app.state.project_plan.read(project, revision=revision, steps={(key.variant, key.step) for key in targets})
        with monkeypatch.context() as patch, _visits(patch, parts=False) as visited:
            patch.setattr(JobService, "_retry", lambda *_, **__: None)
            patch.setattr(JobService, "_admit_decided", admit)
            with visited.counted(), pytest.raises(Admitted):
                admit_run_selection(
                    read, targets, folders, client.app.state.job_service, token="visits", long_run=LONG_RUN_THRESHOLD, named=targets,
                    confirmed=trains,
                )
    return visited.count


def test_admitting_rows_reads_the_rows_asked_and_what_they_read_and_not_the_rest_of_the_plan(tmp_path, monkeypatch):
    """Caught: admitting some rows of a compiled project walks every row or step of its plan to find what they read,
    what reads the Trains they launch, or their Problems, so an admission costs the whole project."""
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    by_steps = [_admission_visits(tmp_path / f"steps-{steps}", steps, 1, monkeypatch) for steps in (10, 20, 40)]
    by_asked = [_admission_visits(tmp_path / f"asked-{asked}", 20, asked, monkeypatch) for asked in (1, 2, 4)]
    assert max(by_steps) <= 1.05 * min(by_steps), by_steps
    assert by_asked[1] <= 2.1 * by_asked[0] and by_asked[2] <= 4.2 * by_asked[0], by_asked


def test_checking_one_step_reads_the_receipts_of_its_own_requests_and_no_others(tmp_path, monkeypatch):
    """Caught: a step's statuses wait for, or read, the saved results of steps it does not show."""
    from feedbax.result_accounts import ResultView
    from feedbax.web.services.project_plan import read_settled_project_plan

    steps = LARGE
    with studio(tmp_path, steps) as (client, store, revision):
        jobs = client.app.state.job_service
        settled = client.app.state.project_folders.read_plan(client.post(URL + "/op/readProject", json={}).json()["project_id"], revision=revision)
        upstream = {("default", "train-1"), ("default", "evaluate-1")}
        shown = ("default", "velocity-analysis-1")
        checked = read_settled_project_plan(settled, jobs, steps=upstream)
        view = ResultView(store)
        receipts = {ref.sha256 for ref in SuccessView(ImmutableArtifactBlobProvider(store)).attempt_refs().values()}
        own = {
            ref.sha256 for node in (*settled.plan.runs, *settled.plan.light_requests.values())
            if _step_of(node.key) == shown
            and (ref := view.authored_ref(node.request_id)) is not None
        }
        assert own and own < receipts
        with _opened(store, monkeypatch) as opened:
            read = read_settled_project_plan(settled, jobs, steps={shown}, checked=checked)
    assert opened.keys() & receipts == own
    statuses = {row.key: row.status for row in read.status_rows()}
    assert {_step_of(key) for key in statuses} == {*upstream, shown}


def test_one_steps_runs_compile_and_read_that_step_and_what_it_reads_and_start_no_check(tmp_path, monkeypatch):
    """Caught: a scripted read of one step's runs compiles or reads the results of steps it does not read, starts a
    check that supersedes a window's, or answers with statuses other than the step's check gives."""
    from feedbax.contracts.jobs import StudioPlanStepCompiled
    from feedbax.planner.compile_session import CompileSession
    from feedbax.result_accounts import ResultView
    from feedbax.web.services.project_plan import ProjectPlanService

    checks = []
    check = ProjectPlanService.check
    monkeypatch.setattr(ProjectPlanService, "check", lambda *args, **kwargs: checks.append(args) or check(*args, **kwargs))
    session = CompileSession.__init__
    # A session compiles every step after the ones asked for; without that, the read's own demand is what compiles.
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    shown, read = ("default", "velocity-analysis-1"), {("default", "evaluate-1")}
    with studio(tmp_path, LARGE) as (client, store, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        view = ResultView(store)
        receipts = {ref.sha256 for ref in SuccessView(ImmutableArtifactBlobProvider(store)).attempt_refs().values()}
        composed: Counter[str] = Counter()
        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as published:
            with _compiled(composed), _opened(store, monkeypatch) as opened:
                reply = client.get(f"/api/projects/{project}/step-runs", params={
                    "revision": revision, "variant": shown[0], "step": shown[1],
                })
            events = published()
        assert reply.status_code == 200, reply.text
        settled = client.app.state.project_folders.read_plan(project, revision=revision)
        own = {
            ref.sha256 for node in (*settled.plan.runs, *settled.plan.light_requests.values())
            if _step_of(node.key) in {shown, *read} and (ref := view.authored_ref(node.request_id)) is not None
        }
        whole = whole_train_runs(client, project, revision)
    assert composed.keys() == {step for _, step in {shown, *read}}, composed
    assert own and opened.keys() & receipts == own
    assert not checks and not [event for event in events if not isinstance(event, StudioPlanStepCompiled)]
    runs = reply.json()
    assert "pending" not in runs and runs.get("started_check") is None
    shared = runs["window_map"].keys() - {"variants", "regroup_refused"}
    assert {name: [item for item in whole["window_map"][name] if _within_step(item, name, shown)] for name in shared} == {
        name: runs["window_map"][name] for name in shared
    }


def _within_step(item: dict, name: str, at: tuple[str, str]) -> bool:
    if name == "steps":
        return (item["variant"], item["step_id"]) == at
    if name == "edges":
        return (item["to_key"]["variant"], item["to_key"]["step"]) == at
    if name == "problems":
        return (placed(item, "variant"), placed(item, "step")) == at
    return (item["key"]["variant"], item["key"]["step"]) == at


def _step_of(key) -> tuple[str, str]:
    run = getattr(key, "run", key)
    return run.variant, run.step


def test_a_stopped_checkpoint_is_one_host_call_and_starts_no_check(tmp_path, monkeypatch):
    """Caught: showing a stopped Train's checkpoint checks the whole project's statuses to read one number."""
    from feedbax.web.services.project_plan import ProjectPlanService

    checks = []
    check = ProjectPlanService.check
    monkeypatch.setattr(ProjectPlanService, "check", lambda *args, **kwargs: checks.append(args) or check(*args, **kwargs))
    with studio(tmp_path, SMALL) as (client, store, revision):
        calls = []
        host = client.app.state.job_service.host
        monkeypatch.setattr(host, "stopped_checkpoint", lambda job_id, **scope: calls.append((job_id, scope)) or 3)
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        with counting(compose_step) as counts:
            reply = client.get(f"{URL}/jobs/job-1/stopped-checkpoint", params={"revision": revision})
    assert reply.status_code == 200 and reply.json() == {"at": 3}, reply.text
    assert calls == [("job-1", {"project": project, "manifest_root": str(store)})]
    assert counts["compose_step"].calls == 0 and not checks


@pytest.fixture
def kept_code(tmp_path, monkeypatch) -> Path:
    """First-party source of Feedbax and a plug-in package, and the lock of the project's environment, in ``tmp_path``.

    Returns the folder of the project ``branching``, whose environment is ``tmp_path``."""
    from feedbax import project_environment
    from feedbax.validity.source import SourceCatalog
    from tests.support.compile_projects import branching

    roots = {"feedbax": tmp_path / "feedbax", "plugin:package": tmp_path / "package"}
    for root in roots.values():
        root.mkdir()
        (root / "module.py").write_text("")
    monkeypatch.setattr(project_environment, "source_catalog", lambda _project: SourceCatalog(roots))
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "uv.lock").write_text("version = 1\n")
    projects = tmp_path / "projects"
    save_project(projects / "branching", branching())
    return projects


def _kept_contents(cache: Path) -> dict[tuple[str, object], str]:
    """The content of each entry kept in ``cache``, as a new process reads it, by its step and key. A value of the
    registries is told by its key there."""
    from ast import literal_eval

    from feedbax.kept_values import KeptValues

    (folder,) = cache.glob("*/*")
    kept = KeptValues(folder)
    return {
        (family, key): content_digest((entry.stamp, entry.documents, entry.result, entry.reads))
        for family in kept_groups(cache)
        for key, entry in kept.read(literal_eval(family), lambda key: key).items()
    }


def _kept_read(projects: Path, cache: Path) -> tuple[frozenset[str], Counter[str]]:
    """In a new folder service, as in a new process, the whole plan's request ids, and the steps composed for it."""
    folders = ProjectFolder(projects, application_registries(), compile_cache=cache)
    by_step = Derivation(compose_step, key=lambda arguments: arguments["step"])
    with counting(by_step) as counts:
        plan = folders.read_plan("branching", revision=None).plan
    folders.close()
    assert not plan.diagnostics
    return frozenset(plan.requests), Counter(counts["compose_step"].inputs)


def test_a_new_process_over_unchanged_project_and_code_misses_no_kept_entry(kept_code, tmp_path):
    """Caught: a backend restart compiles the whole project again although nothing it read changed, or some of its
    entries, because the first compile kept one whose stamp holds a composition it then composed again."""

    first, composed = _kept_read(kept_code, tmp_path / "cache")
    assert composed
    again, missed = _kept_misses(kept_code, tmp_path / "cache", application_registries(), "branching")
    assert (again, missed) == (first, Counter())


def test_a_compile_kept_before_a_reboot_is_used_after_it(kept_code, tmp_path, monkeypatch):
    """Caught: kept work keyed by a project id derived from the volume's device number, which macOS assigns at boot,
    so the first read of every project after a reboot compiled it whole."""
    booted = boot(monkeypatch, tmp_path)
    first, composed = _kept_read(kept_code, tmp_path / "cache")
    assert composed
    booted.reboot()
    again, composed = _kept_read(kept_code, tmp_path / "cache")
    assert (again, composed) == (first, Counter())


_CHANGES = {
    "feedbax source": lambda root: (root / "feedbax" / "module.py").write_text("x = 1\n"),
    "plug-in source": lambda root: (root / "package" / "added.py").write_text(""),
    "lock": lambda root: (root / "uv.lock").write_text("version = 2\n"),
}


@pytest.mark.parametrize("change", _CHANGES)
def test_kept_work_is_not_read_after_the_code_or_environment_changes(change, kept_code, tmp_path):
    """Caught: a new process uses a plan compiled by other code than its own, or by another environment."""
    _, compiled = _kept_read(kept_code, tmp_path / "cache")
    _CHANGES[change](tmp_path)
    _, composed = _kept_read(kept_code, tmp_path / "cache")
    assert composed == compiled
    (kept,) = (tmp_path / "cache").iterdir()
    assert len(list(kept.iterdir())) == 1, "the work kept for the earlier code is dropped"


def test_kept_work_is_not_used_for_a_step_whose_document_changed(kept_code, tmp_path):
    """Caught: a new process uses a step's kept work after a document the step read was edited."""
    from tests.support.compile_projects import branching

    _kept_read(kept_code, tmp_path / "cache")
    edited = branching()
    edited.documents["wide-analysis"] = edited.documents["wide-analysis"].model_copy(update={"label": "Wide, renamed"})
    save_project(kept_code / "branching", edited)
    _, composed = _kept_read(kept_code, tmp_path / "cache")
    assert composed == Counter({"wide": 1})


def test_damaged_kept_work_is_compiled_again_and_written_again(kept_code, tmp_path):
    """Caught: a damaged cache file fails the plan read, or stays damaged so that every later process pays for it."""
    first, compiled = _kept_read(kept_code, tmp_path / "cache")
    (kept,) = (tmp_path / "cache").glob("*/*")
    for damaged in kept.iterdir():
        damaged.write_bytes(b"damaged" * 1000)
    assert _kept_read(kept_code, tmp_path / "cache") == (first, compiled)
    assert _kept_read(kept_code, tmp_path / "cache")[1] == Counter()


def test_kept_work_is_that_of_the_revision_written_however_many_edits_came_before(kept_code, tmp_path):
    """Caught: the cache grows with each edit, rename or deletion, by entries no revision on disk has."""
    from tests.support.compile_projects import branching

    def edited(number: int) -> Project:
        project = branching()
        alone = project.steps.pop("alone")
        if number % 3:
            project.steps[f"alone-{number}"] = alone
        project.steps["wide"].label = f"Wide {number}"
        return project

    for edits in (4, 8):
        cache = tmp_path / f"after-{edits}"
        folders = ProjectFolder(kept_code, application_registries(), compile_cache=cache)
        for number in range(edits):
            _save_steps(kept_code / "branching", edited(number))
            folders.read_plan("branching", revision=folders.read("branching").revision)
        folders.close()
        _kept_read(kept_code, tmp_path / f"once-{edits}")
        assert kept_groups(cache) == kept_groups(tmp_path / f"once-{edits}")


def test_kept_work_after_edits_holds_what_a_compile_from_nothing_does(kept_code, tmp_path):
    """Caught: a value an edit changed in place is kept under the name of what it was, or a row is kept though
    something it reads changed, so a later process compiles from a wrong entry."""
    from tests.support.compile_projects import edited_project

    project, edits = edited_project(2, 1, 2, 2)
    folders = ProjectFolder(kept_code, application_registries(), compile_cache=tmp_path / "edited")
    save_project(kept_code / "edited", project)
    folders.read_plan("edited", revision=folders.read("edited").revision)
    for number in (1, 2):
        for name, at in edits.values():
            path = kept_code / "edited" / name
            content = json.loads(path.read_text())
            held = reduce(getitem, at[:-1], content)
            held[at[-1]] += number
            with changing(path):
                path.write_text(json.dumps(content))
            folders.read_plan("edited", revision=folders.read("edited").revision)
    folders.close()
    _kept_misses(kept_code, tmp_path / "whole", application_registries(), "edited")
    edited, whole = (_kept_contents(tmp_path / cache) for cache in ("edited", "whole"))
    assert edited == whole


def test_a_start_that_computes_nothing_writes_nothing_whatever_the_projects_size(kept_code, tmp_path, monkeypatch):
    """Caught: a new process writes again what it read, at a cost that grows with the project."""
    from feedbax import kept_values
    from tests.support.compile_projects import many_models

    written, writes = kept_values._written, []

    def noted(db, known, encoded, families):
        writes.append((sum(len(group.added) for group in encoded.groups.values()), len(encoded.shared)))
        return written(db, known, encoded, families)

    monkeypatch.setattr(kept_values, "_written", noted)
    for steps in (1, 3):
        save_project(kept_code / f"sized-{steps}", many_models(steps, 1, 2, 2))
        for start in ("first", "later"):
            writes.clear()
            _, missed = _kept_misses(kept_code, tmp_path / "cache", application_registries(), f"sized-{steps}")
            if start == "first":
                assert missed and sum(map(sum, writes))
            else:
                assert not missed and not sum(map(sum, writes)), writes


def test_kept_work_is_not_used_once_a_store_object_it_read_reads_differently(kept_code, tmp_path):
    """Caught: a new process uses an entry that relied on a Store object which has since changed."""
    from feedbax.planner.kept_compile import KeptCompiles
    from feedbax.planner.project_plan import BaseReaders, _AuthoredInputs, _PlanReads, _PlanWork, _StepWork, _work

    registries = application_registries()
    project = ProjectFolder(kept_code, registries).read("branching").project
    at = ("default", "wide")

    def no_holding(read):
        raise AssertionError(read)

    compiles = KeptCompiles(tmp_path / "cache", lambda _root: "code")
    kept = compiles.project("branching")
    kept.bind(kept_code / "branching", registries)
    work = _PlanWork()
    reads = _PlanReads(BaseReaders(terminal_train=lambda _name: "before"), no_holding)
    readers = reads.recording(BaseReaders(terminal_train=lambda _name: "before"))
    _work(
        None, work.group(at), "compositions", at, (), _AuthoredInputs(project), reads, [],
        lambda _read: readers.terminal_train("run"),
    )
    kept.keep(work, (at,), complete=True)
    compiles.writer.flush()
    for stored, reused in (("before", True), ("after", False)):
        kept = KeptCompiles(tmp_path / "cache", lambda _root: "code").project("branching")
        kept.bind(kept_code / "branching", registries)
        group = _StepWork()
        _work(
            kept.read().groups.get(at), group, "compositions", at, (), _AuthoredInputs(project),
            _PlanReads(BaseReaders(terminal_train=lambda _name, stored=stored: stored), no_holding), [],
            lambda _read, stored=stored: stored,
        )
        assert (group.computed == 0) == reused


def _figure_pins(projects: Path, steps: int, readers: int, others: int) -> Path:
    """Project ``pins`` with ``steps`` Analyze steps, the first ``readers`` of which draw a figure pinned to the file
    ``inputs/changed.json`` (the first, and the others based on it), and the rest one pinned to one of ``others`` other
    files; returns the changed file."""
    from feedbax.contracts.base import sha256_bytes
    from feedbax.contracts.project import RootDocument, Step
    from tests.support.project_analyze_plan import _project

    project = _project()
    analysis = project.documents.pop("velocity-analysis")
    figure = project.documents.pop("velocity-figure")
    del project.steps["analyze"]
    root = projects / "pins"
    pinned = json.dumps({"payload": figure.payload}).encode()
    names = ["changed", *(f"other-{number}" for number in range(others))]
    for name in names:
        project.documents[f"{name}-figure"] = figure.model_copy(update={"payload": {
            "path": f"inputs/{name}.json", "sha256": sha256_bytes(pinned), "pointer": "/payload",
        }})
        payload = deepcopy(analysis.payload)
        payload["views"]["profile"]["figure"] = {"document": f"{name}-figure"}
        project.documents[f"{name}-analysis"] = RootDocument.model_validate(
            analysis.model_dump(mode="json", by_alias=True, exclude_unset=True) | {"payload": payload},
        )
    for number in range(steps):
        name = "changed" if number < readers else names[1 + number % others]
        base = {"step": "analyze-0"} if 0 < number < readers else {"document": f"{name}-analysis"}
        project.steps[f"analyze-{number}"] = Step.model_validate({
            "label": f"Analyze {number}", "kind": "analyze", "base": base, "inputs": {"states": {"step": "baseline"}},
        })
    save_project(root, project)
    (root / "inputs").mkdir()
    for name in names:
        (root / "inputs" / f"{name}.json").write_bytes(pinned)
    return root / "inputs" / "changed.json"


@pytest.mark.parametrize(("steps", "readers", "others"), [(2, 1, 1), (4, 1, 1), (4, 2, 1), (4, 1, 3)])
def test_a_changed_external_file_compiles_only_the_steps_that_read_it_and_a_warm_read_reads_no_file(
    steps, readers, others, tmp_path, monkeypatch,
):
    """Caught: a changed external file compiles every step again, discards the kept compile, or leaves a step that
    read it unchanged; a warm plan read stats or reads an external file; a file touched without a change of content
    computes anything; the steps a file, a document or a step's file is read by are not those that read it."""
    from feedbax.contracts.code_validity import SourcePath
    from feedbax.contracts.project_io import TextProjectExternalInputs
    from feedbax.file_feed import FileHandle
    from tests.support.project_analyze_plan import _operations
    from tests.support.project_files import changing

    projects = tmp_path / "projects"
    file = _figure_pins(projects, steps, readers, others)
    cache = tmp_path / "cache"
    folders = ProjectFolder(projects, application_registries(operations=_operations()), compile_cache=cache)
    reading = {f"analyze-{number}" for number in range(readers)}

    def computed() -> set[str]:
        settled = folders.read_plan("pins", revision=None)
        return {step for (_, step), count in settled.computed.items() if count}

    assert reading < computed()
    plan = folders.read_plan("pins", revision=None).plan
    from feedbax.planner import project_plan

    file_readers = project_plan._file_readers(plan.edges, plan.parts, SourcePath(scope="project", path="inputs/changed.json"))
    assert {step for _, step in file_readers} == reading
    document_readers = project_plan._authored_readers(plan.edges, plan.parts, "default", "document", "changed-figure")
    assert {step for _, step in document_readers} == reading
    assert {step for _, step in project_plan._authored_readers(plan.edges, plan.parts, "default", "step", "analyze-0")} == reading

    reads = Counter()
    for target in (TextProjectExternalInputs, FileHandle):
        original = target.read

        def counted(*args, original=original, name=target.__name__, **kwargs):
            reads[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(target, "read", counted)
    folders.read_plan("pins", revision=None)
    assert reads == Counter()

    with changing(file):
        file.write_bytes(file.read_bytes())
    assert computed() == set()
    with changing(file):
        file.write_bytes(b"{}")
    assert computed() == reading
    folders.close()
    assert kept_groups(cache).keys() == {repr(at) for at in plan.parts}


def _recorded_project(rows: int, others: int) -> Project:
    """A Train ``recorded`` of the plug-in's method over ``rows`` seeds, its Evaluate, and ``others`` Trains of the
    built-in method."""
    raw = managed_train_project(batches=4).model_dump(mode="json", by_alias=True, exclude_unset=True)
    plain = deepcopy(raw["steps"]["train"])
    recorded = raw["steps"].pop("train")
    recorded["base"]["inline"].update(method="array_metric_probe.recorded", settings={"bands": ["low", "high"]}, seed=0)
    recorded["sweep"] = {"axes": {"seed": {"path": "seed", "values": list(range(rows))}}}
    evaluate = managed_evaluation_step("recorded") | {"sweep": {"axes": {"model": {"input": "subject"}}}}
    raw["steps"] = {"recorded": recorded, "evaluate": evaluate} | {
        f"plain-{number}": plain for number in range(others)
    }
    return Project.model_validate(raw)


def _kept_misses(projects: Path, cache: Path, registries, project: str = "recorded") -> tuple[frozenset[str], Counter[str]]:
    """In a new folder service, as in a new process, the whole plan's request ids, and its work entries computed rather
    than reused, by step."""
    folders = ProjectFolder(projects, registries, compile_cache=cache)
    settled = folders.read_plan(project, revision=None)
    plan = settled.plan
    misses = Counter({step: count for (_, step), count in settled.computed.items() if count})
    folders.close()
    assert not plan.diagnostics, plan.diagnostics
    return frozenset(plan.requests), misses


@pytest.mark.parametrize(("rows", "others"), [(1, 0), (2, 0), (1, 1)])
def test_a_new_process_misses_no_kept_entry_of_a_plugin_method_whose_metric_pickles_by_no_name(
    rows, others, kept_code, array_metric_bundle, tmp_path, caplog,
):
    """Caught: a step that reaches a plug-in method whose metric holds a local function is not kept, without a word,
    so every new backend compiles it again."""
    project = _recorded_project(rows, others)
    save_project(kept_code / "recorded", project)
    _, first = _kept_misses(kept_code, tmp_path / "cache", array_metric_bundle)
    assert first.keys() == set(project.steps)
    assert _kept_misses(kept_code, tmp_path / "cache", array_metric_bundle)[1] == Counter()
    assert kept_groups(tmp_path / "cache").keys() == {repr(("default", step)) for step in project.steps}
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_a_read_of_one_step_reports_computed_entries_of_its_closure_only(kept_code, array_metric_bundle, tmp_path):
    """Caught: a read of one step reports the entries computed for steps it did not ask for, or none for its own,
    so a count test over a step reads the rest of the project's work or nothing."""
    save_project(kept_code / "recorded", _recorded_project(1, 2))
    registries = array_metric_bundle
    folders = ProjectFolder(kept_code, registries, compile_cache=tmp_path / "cache")
    settled = folders.read_plan("recorded", revision=None, steps=[("default", "plain-0")])
    folders.close()
    assert settled.computed.keys() == {("default", "plain-0")}
    assert settled.computed[("default", "plain-0")] > 0


def test_a_step_that_cannot_be_kept_is_a_logged_error_and_loses_no_other_step(
    kept_code, array_metric_bundle, tmp_path, caplog, monkeypatch,
):
    """Caught: a step whose work cannot be written is dropped without a word, and takes with it the steps written in
    the same batch."""
    from feedbax import kept_values

    reduce = kept_values._Pickler.reducer_override

    def refused_train(self, obj):
        if (scope := getattr(obj, "guard_scope", None)) is not None and scope[0].key == "array_metric_probe.recorded":
            raise pickle.PicklingError("refused")
        return reduce(self, obj)

    project = _recorded_project(1, 1)
    save_project(kept_code / "recorded", project)
    with monkeypatch.context() as patch:
        patch.setattr(kept_values._Pickler, "reducer_override", refused_train)
        _kept_misses(kept_code, tmp_path / "cache", array_metric_bundle)
    refused = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(refused) == 1 and "'recorded'" in refused[0], refused
    assert _kept_misses(kept_code, tmp_path / "cache", array_metric_bundle)[1].keys() == {"recorded"}


def test_a_trains_progress_events_are_at_most_one_each_report_interval(tmp_path, inline_host):
    """Caught: a running job appends a progress event for each block of work, not at most one each interval, so the
    Host, the event stream and every page showing the run do work that grows with the run's blocks."""
    from feedbax.host.progress import INTERVAL
    from feedbax.jobs import JobService
    from tests.support.host import wait_until

    updates = 320
    registries = application_registries()
    folders = ProjectFolder(tmp_path / "projects", registries)
    raw = managed_train_project(batches=updates).model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["steps"]["train"]["base"]["inline"]["training_config"].update(batch_size=2)
    # A succeeded Train's progress events are deleted; a guard that fails at its last update keeps them.
    raw["steps"]["train"]["guards"] = [{"holds": "train_loss < 0", "from": updates}]
    save_project(folders.root / "paced", Project.model_validate(raw), store=str(tmp_path / "results"))
    plan = folders.read_plan("paced", revision=None)
    (run,) = plan.plan.runs
    (item,) = JobService(inline_host, registries).admit_plan(folders, plan, run_keys=(run.key,), token="paced").items
    assert item.disposition == "admitted", item.reason
    (row,) = wait_until(lambda: (rows := inline_host.jobs(job_id=item.job_id)) and rows[0]["outcome"] and rows)
    assert row["state"] == "failed" and row["outcome"]["completed_updates"] == updates, row["outcome"]

    events = [
        event for event in inline_host.events(stream_start(inline_host), projects=(plan.project_id,), limit=1000)["events"]
        if event["job_id"] == item.job_id
    ]
    phases = {event["data"]["phase"]: event["data"]["elapsed_seconds"] for event in events if event["kind"] == "phase"
              if "elapsed_seconds" in event["data"]}
    reports = [event["data"] for event in events if event["kind"] == "progress"]
    blocks = updates // 16
    assert reports[-1]["completed"] == updates and len(reports) < blocks
    assert len(reports) <= (phases["finalizing"] - phases["running"]) / INTERVAL + 2


def test_a_steps_guards_add_one_check_per_compile_and_no_document_work(first_compile):
    """Caught: guards that compile a row's documents again, or are checked again per row of the step."""
    from feedbax.training.methods import RegisteredTrainingMethod

    def guarded(rows):
        project = shared_rows(rows)
        train = project.steps["train"].model_copy(update={"guards": (Guard(holds="train_loss < 50", through=1),)})
        return project.model_copy(update={"steps": {**project.steps, "train": train}})

    checks = Derivation(RegisteredTrainingMethod.guard_problems)
    plain, few, many = (
        _compile_cold(project, first_compile, *_SHARED_DOCUMENT_WORK, checks)
        for project in (partial(shared_rows, 3), partial(guarded, 1), partial(guarded, 3))
    )
    assert {name: count.calls for name, count in plain.derivations.items() if name in _SHARED_DOCUMENT_WORK} == {
        name: count.calls for name, count in many.derivations.items() if name in _SHARED_DOCUMENT_WORK
    }
    assert few["RegisteredTrainingMethod.guard_problems"].calls == many["RegisteredTrainingMethod.guard_problems"].calls == 1


def test_a_side_run_compiles_its_step_alone_and_its_listing_and_the_plan_read_compile_nothing(tmp_path, monkeypatch):
    """Caught: a side run's launch compiles the whole edited project or grows with it, the listing compiles, or a plan
    read opens a side run's record."""
    import hashlib

    from feedbax.contracts.project_sweep import SetValue
    from feedbax.contracts.side_run import SIDE_RUN_SCHEMA, SideRunRecord, side_run_scope
    from feedbax.contracts.store_closure import StoreClosureRef
    from feedbax.jobs import JobService
    from feedbax.planner.project_plan import RunKey

    class Admitted(Exception):
        pass

    def admit(*_, **__):
        raise Admitted

    monkeypatch.setattr(JobService, "admit_plan", admit)
    step = RunKey("default", "evaluate-0", "default")
    work = []
    for size in (SMALL, LARGE):
        with studio(tmp_path / str(size), size) as (client, store, revision):
            project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
            client.app.state.project_folders.read_plan(project, revision=revision)
            composed: Counter[str] = Counter()
            # The first launch also fills caches the process keeps; the second is the one compared.
            for seed in (6, 5):
                with _compiled(composed) as compiled, pytest.raises(Admitted):
                    client.app.state.side_runs.launch(
                        project, step, {"params.seed": SetValue(value=seed)}, revision=revision, token="launch",
                    )
            work.append((dict(compiled), dict(composed)))
    assert work[0] == work[1] and work[0][1].keys() == {"evaluate-0"}, work

    with studio(tmp_path / "read", SMALL) as (client, store, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        blobs = ImmutableArtifactBlobProvider(store)
        record = SideRunRecord(
            schema_version=SIDE_RUN_SCHEMA, step="evaluate-0", row="default", patches={"params.seed": SetValue(value=5)},
            request_id="evaluate:" + "0" * 64, revision=revision,
        )
        settled = client.app.state.project_folders.read_plan(project, revision=revision)
        blobs.compare_and_swap_ref(
            f"{side_run_scope(settled.project_id)}/{record.id}", expected=None,
            replacement=StoreClosureRef(roots=(blobs.store_object(record.stored()),)).model_dump(mode="json"),
        )
        with _compiled() as compiled:
            (listed,) = client.get(f"/api/projects/{project}/side-runs", params={"step": "evaluate-0"}).json()["side_runs"]
        assert listed["id"] == record.id and listed["status"] == "not_run" and not compiled
        with _opened(store, monkeypatch) as opened:
            _plan(client, revision)
        assert opened[hashlib.sha256(record.stored()).hexdigest()] == 0


_RUNS = {
    "one step": (("velocity-analysis-0",), {"velocity-analysis-0", "evaluate-0"}),
    "a Train no step reads": (("train-0",), {"train-0"}),
    "no selector": ((), None),
}
"""Each Run's selectors and the steps it compiles, or none for every step."""


@pytest.mark.parametrize("route", ("command", "window"))
@pytest.mark.parametrize("run", _RUNS)
def test_a_run_compiles_and_checks_its_steps_and_what_they_read(run, route, tmp_path, monkeypatch):
    """Caught: a Run of one step, or of a Train no step reads, waits for every step of the project to compile, before
    or under the folder's lock, or reads the saved results of steps it does not run; or a Run with no selector does
    not wait for every step."""
    from feedbax.bin.project_commands import run_project_command
    from feedbax.jobs import JobService
    from feedbax.planner.compile_session import CompileSession
    from feedbax.result_accounts import ResultView

    selectors, closure = _RUNS[run]
    if route == "window" and not selectors:
        pytest.skip("A window's Run names its rows.")

    class Admitted(Exception):
        pass

    locked: set[str] = set()

    def admit(self, token, folders, decide, **_):
        locked.update(row.key.step for row in decide().current.plan.rows)
        raise Admitted

    monkeypatch.setattr(JobService, "_retry", lambda *_, **__: None)
    monkeypatch.setattr(JobService, "_admit_decided", admit)
    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    with studio(tmp_path, SMALL) as (client, store, revision):
        project = client.post(URL + "/op/readProject", json={}).json()["project_id"]
        view = ResultView(store)
        receipts = {ref.sha256 for ref in SuccessView(ImmutableArtifactBlobProvider(store)).attempt_refs().values()}
        composed: Counter[str] = Counter()
        with _compiled(composed), _opened(store, monkeypatch) as opened:
            if route == "command":
                with pytest.raises(Admitted):
                    run_project_command(
                        client.app.state, ["run", ".", *selectors, "--start-long"], cwd=tmp_path / NAME,
                        environment={}, stdout=io.StringIO(), stderr=io.StringIO(),
                    )
            else:
                rows = [_row(step) for step in selectors]
                # The window is answered with the defect that admission raised.
                assert set(client.post(f"/api/projects/{project}/train-runs", json={
                    "revision": revision, "run_keys": rows, "confirmed": rows, "token": "run", "target": "local",
                }).json()) == {"defect"}
        settled = client.app.state.project_folders.read_plan(project, revision=revision)
    every = {row.key.step for row in settled.plan.rows}
    assert composed.keys() == locked == (every if closure is None else closure), (composed, locked)
    if closure is not None:
        own = {
            ref.sha256 for node in (*settled.plan.runs, *settled.plan.light_requests.values())
            if _step_of(node.key)[1] in closure and (ref := view.authored_ref(node.request_id)) is not None
        }
        assert opened.keys() & receipts <= own


def test_admitting_a_train_waits_for_the_steps_that_read_it_and_a_refused_train_for_none(tmp_path, monkeypatch):
    """Caught: admitting a Train waits for every step of the project, or not for a step that reads it, so its
    launch lacks the updates a reader needs saved; or a Run refused for a Train it may not start waits for that
    Train's readers."""
    from feedbax.bin.project_commands import run_project_command
    from feedbax.jobs import JobService, _Candidate
    from feedbax.planner.compile_session import CompileSession

    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    fixed = managed_evaluation_step("train")
    fixed["inputs"]["subject"]["checkpoint"] = {"batches": [1]}
    raw["steps"] |= {"fixed": fixed, "last": managed_evaluation_step("train"), "other": deepcopy(raw["steps"]["train"])}
    root = tmp_path / "projects" / NAME
    save_project(root, Project.model_validate(raw))
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))

    class Admitted(Exception):
        pass

    locked: set[str] = set()
    catalogs: dict[str, list[int]] = {}

    def admit(self, token, folders, decide, **_):
        decision = decide()
        candidates = decision.candidates
        locked.update(row.key.step for row in decision.current.plan.rows)
        catalogs.update({
            item.run_key: item.job().launch.payload.get("demanded", [])
            for item in candidates if isinstance(item, _Candidate) and item.request.startswith("train:")
        })
        raise Admitted

    monkeypatch.setattr(JobService, "_retry", lambda *_, **__: None)
    monkeypatch.setattr(JobService, "_admit_decided", admit)
    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))

    def run(*argv: str) -> tuple[Counter[str], str]:
        stderr = io.StringIO()
        with TestClient(create_app(projects_dir=root.parent, automatic_run="off")) as client:
            composed: Counter[str] = Counter()
            with _compiled(composed), pytest.raises(Admitted) if "train" in argv else nullcontext():
                code = run_project_command(
                    client.app.state, ["run", ".", *argv], cwd=root, environment={}, stdout=io.StringIO(), stderr=stderr,
                )
                assert code == 2
        return composed, stderr.getvalue()

    composed, said = run("train")
    assert composed.keys() == locked == {"train", "fixed", "last"}, (composed, locked)
    # The waits, in order, with their counts: the asked step, its one run's check, its two readers, its admission.
    waits = [(line.split()[2], re.findall(r"\d+", line)) for line in said.splitlines()]
    assert waits == [("Compiling", []), ("Checking", ["1"]), ("Compiling", ["2"]), ("Admitting", ["1"])], said
    assert run("train", "--json")[1] == ""
    assert list(catalogs.values()) == [[1]]
    composed, refused = run("fixed")
    assert "--start-long" in refused and composed.keys() == {"fixed", "train"}, composed


def test_a_backend_starts_without_reading_its_recorded_folders_and_reads_only_the_one_asked(tmp_path, monkeypatch):
    """Caught: a backend's start reads the folders its record lists, compiles, or calls the Host before a request
    asks, or a request for one recorded project reads another."""
    from feedbax import project_folder
    from feedbax.project_folder import CompileSessions
    from feedbax.project_location import ProjectFolderLocation
    from tests.support.compile_projects import branching

    recorded = []
    for name in ("first", "second"):
        save_project(tmp_path / name, branching())
        recorded.append(ProjectFolderLocation.selected(tmp_path / name))
    locked, sessions = Counter(), Counter()
    lock = project_folder._folder_lock
    monkeypatch.setattr(
        project_folder, "_folder_lock", lambda location, **kwargs: locked.update((location.path,)) or lock(location, **kwargs),
    )
    add = CompileSessions.add
    monkeypatch.setattr(CompileSessions, "add", lambda self, session: sessions.update(("started",)) or add(self, session))
    with TestClient(create_app(
        projects_dir=tmp_path / "projects", automatic_run="off", recorded_folders=lambda: recorded,
    )) as client:
        assert not locked and not sessions and not (tmp_path / "host").exists()
        reply = client.post(f"/api/projects/{recorded[0].project_id}/op/readProject", json={})
        assert reply.status_code == 200, reply.text
    assert locked.keys() == {recorded[0].path}


def test_a_command_holds_the_background_compile_until_it_has_answered(tmp_path, monkeypatch):
    """Caught: a command answers in a response that starts streaming at once, so the project's session compiles the
    steps nothing asked for beside the command for its whole length, and takes the interpreter from it."""
    from feedbax import phases
    from feedbax.jobs import JobService
    from feedbax.planner import compile_session
    from feedbax.planner.project_plan import _Compiler
    from tests.support.commands import backend, command
    from tests.support.compile_projects import branching
    from tests.support.host import wait_until

    class Admitted(Exception):
        pass

    def admit(self, token, folders, decide, **_):
        decide()
        raise Admitted

    save_project(tmp_path / "branching", branching())
    asked = {"velocity", "evaluate", "train"}
    mark = phases.Phases.mark
    during: set[str] = set()

    with backend(tmp_path / "projects") as state, counting(
        Derivation(_Compiler.compile_step, key=lambda arguments: arguments["name"]),
    ) as counts:
        compiled = counts["_Compiler.compile_step"].inputs

        def marked(self, part, **marks):
            if part == "open":  # The session is prepared; its next background step either waits or compiles.
                wait_until(lambda: compile_session._requests.held or compiled.keys() - asked)
            if part == "answer":
                during.update(compiled)
            mark(self, part, **marks)

        monkeypatch.setattr(phases.Phases, "mark", marked)
        monkeypatch.setattr(JobService, "_retry", lambda *_, **__: None)
        monkeypatch.setattr(JobService, "_admit_decided", admit)
        with pytest.raises(Admitted):
            command(state, "run", ".", "velocity", "--start-long", cwd=tmp_path / "branching")
    assert during and during <= asked, during


def _admitted(tmp_path: Path, steps: int, monkeypatch, host, *, again: bool) -> tuple[int, Counter[str], Counter[str], int]:
    """`feedbax run` of every step but the Trains of the populated project of ``steps`` steps, or `--again` of one
    Evaluate step when ``again``: the rows admitted, the Host calls and Store writes it made, and the launches it built."""
    from feedbax.bin.project_commands import run_project_command
    from feedbax.host import HostClient
    from feedbax.jobs import _Candidate

    root = tmp_path / str(steps)
    calls: Counter[str] = Counter()
    writes: Counter[str] = Counter()
    built = Counter()
    call, job = HostClient._call, _Candidate.job

    def counted_call(self, op, **request):
        calls[op] += 1
        return call(self, op, **request)

    def counted_job(self):
        built[self.request] += 1
        return job(self)

    def writing(name, original):
        def counted(*args, **kwargs):
            writes[name] += 1
            return original(*args, **kwargs)
        return counted

    with studio(root, steps) as (client, _, _):
        selectors = sorted({
            name for name, step in client.post(URL + "/op/readProject", json={}).json()["project"]["steps"].items() if step["kind"] != "train"
        })
        with monkeypatch.context() as patch:
            patch.setattr(HostClient, "_call", counted_call)
            patch.setattr(_Candidate, "job", counted_job)
            patch.setattr(ImmutableArtifactBlobProvider, "store_object", writing(
                "object", ImmutableArtifactBlobProvider.store_object,
            ))
            out = io.StringIO()
            code = run_project_command(
                client.app.state, ["run", ".", *(("evaluate-0", "--again") if again else selectors), "--json"],
                cwd=root / NAME, environment={}, stdout=out, stderr=io.StringIO(),
            )
        assert code == 0, out.getvalue()
        items = json.loads(out.getvalue())["items"]
    return len(items), calls, writes, sum(built.values())


def test_a_repeated_admission_of_current_rows_reads_no_host_job_and_decides_no_validity(tmp_path, monkeypatch, inline_host):
    """Caught: each `feedbax run` of current rows takes the Host's evidence of every row again, or decides every
    row's validity again, though nothing happened to them since the previous one in the same backend; so a warm command
    costs time per row, at any size."""
    from feedbax.bin.project_commands import run_project_command
    from feedbax.host import HostClient
    from feedbax.validity import project_admission

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    repeated = {}
    for steps in (SMALL, LARGE):
        with studio(tmp_path / str(steps), steps) as (client, _, _):
            selectors = sorted({
                name for name, step in client.post(URL + "/op/readProject", json={}).json()["project"]["steps"].items() if step["kind"] != "train"
            })

            def run(selectors=selectors, steps=steps) -> tuple[int, Counter[str]]:
                calls: Counter[str] = Counter()
                call, decide = HostClient._call, project_admission.observe_files
                with monkeypatch.context() as patch:
                    patch.setattr(HostClient, "_call", lambda self, op, **request: calls.update((op,)) or call(self, op, **request))
                    patch.setattr(project_admission, "observe_files", lambda *a, **k: calls.update(("decided",)) or decide(*a, **k))
                    out = io.StringIO()
                    code = run_project_command(
                        client.app.state, ["run", ".", *selectors, "--json"], cwd=tmp_path / str(steps) / NAME,
                        environment={}, stdout=out, stderr=io.StringIO(),
                    )
                assert code == 0, out.getvalue()
                return len(json.loads(out.getvalue())["items"]), calls

            run()
            repeated[steps] = run()
    (small_rows, small), (large_rows, large) = repeated[SMALL], repeated[LARGE]
    assert small_rows < large_rows
    assert small == large and not {"jobs_snapshot", "decided"} & small.keys(), (small, large)


def test_admitting_current_rows_builds_writes_and_asks_the_host_nothing_per_row(tmp_path, monkeypatch, inline_host):
    """Caught: an admission builds a launch, binds a request or writes to the Store for a row it reuses, or asks
    the Host once per row; or, with a step to run again, builds more than that step's rows."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    small, large = (_admitted(tmp_path, steps, monkeypatch, inline_host, again=False) for steps in (SMALL, LARGE))
    assert small[0] < large[0]
    for rows, calls, writes, built in (small, large):
        assert (built, writes) == (0, Counter()), (rows, writes, built)
    assert small[1] == large[1]
    small_again, large_again = (_admitted(tmp_path / "again", steps, monkeypatch, inline_host, again=True) for steps in (SMALL, LARGE))
    assert small_again[3] == large_again[3] > 0


def _first_build(tmp_path: Path, host, *, arms: int, others: int, earlier: int) -> dict[str, Counter]:
    """The first `feedbax run --start-long` of a budget project's Train step of ``arms`` rows and of ``arms`` Evaluate
    steps, all sharing their documents, with ``others`` Analyze steps it does not select, on a Store that holds
    ``earlier`` imports of earlier admissions: how often building the rows that start decoded each document input
    and request and stored each Store object."""
    from hashlib import sha256

    import feedbax.jobs as jobs
    from feedbax.contracts import model_input, request_identity
    from feedbax.jobs import JobService
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.commands import command_on
    from tests.support.populated_project import evaluate_step
    from tests.support.train_dataset_inputs import budget_project

    raw = budget_project(arms={"arm": "low"})
    raw["steps"]["campaign"]["base"]["inline"]["seed"] = 0
    raw["steps"]["campaign"]["sweep"] = {"axes": {
        "calibration": {"input": "budget"}, "seed": {"path": "seed", "values": list(range(arms))},
    }}
    for index in range(arms):
        raw["steps"][f"evaluate-{index}"] = evaluate_step(
            f"Evaluate {index}", index, {"kind": "initial_model", "source": {"document": "point-mass"}}, "simple-reaches-task",
        )
    for index in range(others):
        raw["steps"][f"other-{index}"] = deepcopy(raw["steps"]["calibration-low"]) | {"label": f"Other {index}"}
        raw["steps"][f"other-{index}"]["deltas"][0]["patches"][0]["value"] = 10.0 + index
    root = tmp_path / f"{arms}-{others}-{earlier}"
    save_project(ProjectFolderService(root, application_registries()).root / "budgets", Project.model_validate(raw))
    store = ImmutableArtifactBlobProvider(root / "budgets" / "results")
    for index in range(earlier):
        store.store_object(f"earlier {index}".encode())

    counts: dict[str, Counter] = {name: Counter() for name in ("inputs", "requests", "objects")}
    building = False

    def counting(name, original, key):
        @wraps(original)
        def counted(*args, **kwargs):
            if building:
                counts[name][key(*args, **kwargs)] += 1
            return original(*args, **kwargs)
        return counted

    def built(*args):
        nonlocal building
        building = True
        try:
            return original_built(*args)
        finally:
            building = False

    class Admitted(Exception):
        pass

    def admitted(*_, **__):
        raise Admitted

    original_built = jobs._built
    restore, encode_input = request_identity._restore_request, model_input.encode_document_input
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(jobs, "_built", built)
        patch.setattr(JobService, "_admit", admitted)
        patch.setattr(model_input, "encode_document_input", counting(
            "inputs", model_input.encode_document_input, lambda value: encode_input(value)[0].sha256,
        ))
        patch.setattr(request_identity, "_restore_request", counting(
            "requests", restore, lambda payload, _: sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        ))
        patch.setattr(request_identity, "encode_request", counting(
            "requests", request_identity.encode_request, lambda *_: "encoded",
        ))
        patch.setattr(ImmutableArtifactBlobProvider, "store_object", counting(
            "objects", ImmutableArtifactBlobProvider.store_object, lambda self, data, **_: sha256(data).hexdigest(),
        ))
        with pytest.raises(Admitted):
            command_on(
                host, root, "run", root / "budgets", "campaign", *(f"evaluate-{index}" for index in range(arms)),
                "--start-long",
            )
    return counts


def test_rows_that_start_share_their_documents_and_store_each_object_once(tmp_path, monkeypatch, budget_bundle, inline_host):
    """Caught: building the rows that start decodes or validates a document, decodes a request or stores an object
    once per row that shares it, or encodes a compile's request again to check it; or one of these grows with the
    rest of the project or with earlier admissions."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    first = _first_build(tmp_path, inline_host, arms=2, others=0, earlier=0)
    for counts in (
        first,
        asked := _first_build(tmp_path, inline_host, arms=4, others=0, earlier=0),
        project := _first_build(tmp_path, inline_host, arms=2, others=4, earlier=0),
        history := _first_build(tmp_path, inline_host, arms=2, others=0, earlier=40),
    ):
        once = {name: max(counts[name].values()) for name in ("inputs", "requests", "objects")}
        assert once == {"inputs": 1, "requests": 1, "objects": 1}, counts
        assert "encoded" not in counts["requests"]
    assert len(asked["objects"]) > len(first["objects"])
    assert project == history == first


def test_a_plan_reads_walk_of_each_steps_rows_does_not_grow_with_the_rest_of_the_project(tmp_path, monkeypatch):
    """Caught: each step's share of a plan read walking the rows of every step compiled so far, such as to find which
    Train or Evaluate reads an output, so that a whole read's cost grows with the square of the project's steps. Each
    step's rows are walked as often at either size; only the number of steps walked grows, with the steps asked."""
    from feedbax.planner.project_plan import PlannedRun

    walked: Counter[tuple[str, str]] = Counter()
    groups = PlannedRun.input_groups

    def counted(self):
        walked[self.key.variant, self.key.step] += 1
        return groups.fget(self)

    monkeypatch.setattr(PlannedRun, "input_groups", property(counted))
    per_step = {}
    for steps in (SMALL, LARGE):
        walked.clear()
        with studio(tmp_path / str(steps), steps) as (client, _, revision):
            _plan(client, revision)
        assert walked
        per_step[steps] = max(walked.values())
    assert per_step[SMALL] == per_step[LARGE], per_step


def _lone_analysis(root: Path, steps: int, monkeypatch, *, keep: bool | None = None) -> ProjectFolderService:
    """A folder service of the populated project of ``steps`` steps beside an Analyze step `lone-analysis` of
    Evaluate 0, whose Analysis document no other step uses, with its keep setting ``keep``; nothing compiles in the
    background."""
    from feedbax.planner.compile_session import CompileSession
    from tests.support.populated_project import populated_project

    session = CompileSession.__init__
    # A session compiles every step after the ones asked for; without that, the request's own demand is what compiles.
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    raw = populated_project(steps).model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["lone-analysis"] = raw["documents"]["velocity-analysis"] | {"label": "Lone analysis"}
    raw["steps"]["lone-analysis"] = raw["steps"]["velocity-analysis-0"] | {
        "label": "Lone analysis", "base": {"document": "lone-analysis"}, **({} if keep is None else {"keep": keep}),
    }
    save_project(root / "edited", Project.model_validate(raw))
    return ProjectFolderService(root, application_registries())


def _kept_history(folders: ProjectFolderService, attempts: int) -> dict[str, list[str]]:
    """Give each request of `lone-analysis` ``attempts`` kept results, each superseding the one before; the receipts
    of each request, oldest first. The receipts are of a stand-in request, named by the request's run ref: what the
    edit reads of the Store is the run refs and the receipts they name."""
    from feedbax.contracts.project_sweep import DEFAULT_SWEEP_ROW
    from feedbax.contracts.request_identity import encode_request
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.effective_success import run_ref_name, store_request
    import numpy as np

    from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
    from feedbax.contracts.effective_success import Product
    from feedbax.dataset import Dataset, Variable
    from feedbax.persistence.dataset import publish_dataset
    from scripts.proofs.effective_binding_witness import report_request

    def kept(value: float) -> Product:
        ref = publish_dataset(store, Dataset.from_arrays({"value": Variable(np.full((2,), value), ("trial",))}))
        return Product(
            name="output", content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
            descriptor={"descriptor_sha256": ref.descriptor_sha256},
        )

    at = {(DEFAULT_SWEEP_ROW, "lone-analysis")}
    settled = folders.read_plan("edited", revision=None, steps=at)
    store = ImmutableArtifactBlobProvider(settled.store_path)
    receipts: dict[str, list[str]] = {}
    for node in settled.plan.elements_of(at):
        if node.kind != "analyze" or node.request_id in receipts:
            continue
        stand_in = store_request(store, encode_request(report_request(node.request_id), {}))
        receipts[node.request_id] = [
            SuccessView(store).publish(stand_in, attempt=f"{node.key.name}-{attempt}", products={
                "output": (kept(attempt + 1000.0 * len(receipts)),),
            }).ref.sha256
            for attempt in range(attempts)
        ]
        name = run_ref_name(node.request_id)
        assert store.compare_and_swap_ref(
            name, expected=store.read_ref(name), replacement=store.read_ref(run_ref_name(stand_in.id)),
        )
    return receipts


@pytest.mark.parametrize("steps", (SMALL, LARGE))
@pytest.mark.parametrize("history", (1, 3))
@pytest.mark.parametrize("element", ("summarize", None))
def test_stop_keeping_result_compiles_and_reads_only_the_steps_it_reaches(tmp_path, monkeypatch, steps, history, element):
    """Caught: an edit of whether a result is kept compiling every step of the project to learn which steps use the
    edited document, which steps read them, or which kept results the nodes it marks have; or reading the receipts
    those results superseded. Here it reaches one Analyze step that no Train or Evaluate reads; it compiles that step
    and the Evaluate it reads, and reads the current receipt of each node it marks, whatever the size of the rest of
    the project or of the results' history. A step's edit marks more nodes than one node's. The receipt summaries
    in Studio's cache are warm, as after any earlier read of these results; a cold one reads each receipt once."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.home import CACHE_VARIABLE
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.receipt_closure import ReceiptClosure
    from feedbax.persistence.receipt_summaries import ReceiptSummaries
    from feedbax.web.services.result_keeping import ResultKeeping

    receipts = _kept_history(_lone_analysis(tmp_path / "projects", steps, monkeypatch), history)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    keeping = ResultKeeping(folders, None, None, lambda: LONG_RUN_THRESHOLD)
    revision = folders.read("edited").revision
    store = tmp_path / "projects" / "edited" / "results"
    monkeypatch.setenv(CACHE_VARIABLE, str(tmp_path / "cache"))
    results = ImmutableArtifactBlobProvider(store)
    ReceiptSummaries.studio().ensure(ReceiptClosure(results), (
        ContentObjectRef((digest, results.object_path(ContentObjectRef((digest, 1))).stat().st_size))
        for digests in receipts.values() for digest in digests
    ))

    with _compiled(composed := Counter()), _opened(store, monkeypatch) as opened:
        edit = keeping.keep_edit("edited", revision, "lone-analysis", element, False)

    marked = {item.request for item in edit.kept.results}
    assert edit.files and edit.reached == {"lone-analysis"}
    assert set(composed) == {"lone-analysis", "evaluate-0"}, composed
    assert marked and (element is None or {item.key.name for item in edit.kept.results} == {element})
    assert {digest for request in marked for digest in receipts[request][:-1]}.isdisjoint(opened), opened
    assert all(opened[receipts[request][-1]] <= 1 for request in marked), opened


@pytest.mark.parametrize("steps", (SMALL, LARGE))
@pytest.mark.parametrize("keep", (None, False))
def test_the_list_of_results_marked_not_kept_compiles_no_step_a_backend_has_compiled(
    tmp_path, monkeypatch, steps, keep,
):
    """Caught: listing the results marked not kept compiling a step the backend's compile session already holds, so
    the listing costs time per Evaluate step of the project. It considers every Evaluate step, marked or not, and
    reads each from the session.

    Varies the rest of the project and whether an Analyze step marks anything. The first listing compiles every
    Evaluate step, which shows the second one has nothing left to compile."""
    from feedbax.web.services.result_keeping import ResultKeeping

    folders = _lone_analysis(tmp_path / "projects", steps, monkeypatch, keep=keep)
    keeping = ResultKeeping(folders, None, None, lambda: LONG_RUN_THRESHOLD)
    evaluates = {
        name for authored in folders.read_plan("edited", revision=None, steps=()).plan.variant_projects.values()
        for name, step in authored.steps.items() if step.kind == "evaluate"
    }

    with _compiled(cold := Counter()):
        keeping.marked_not_kept("edited")
    with _compiled(composed := Counter()) as work:
        _, found = keeping.marked_not_kept("edited")

    assert evaluates <= set(cold), (evaluates, cold)
    assert found == [] and not composed and not work, (composed, work)


def _cold_run_decodes(
    root: Path, steps: int, asked: list[str], again: int, monkeypatch, host, *, edited: bool = False,
    added: tuple[str, ...] = (),
) -> tuple[dict[str, Counter[str]], dict[str, tuple[int, int]]]:
    """What a `feedbax run` of the current rows ``asked`` decodes from the Store in a backend that has read nothing,
    by kind of object and digest, after each of ``asked`` was run ``again`` more times, when ``edited``, after its
    request was changed and run, so that its address holds a previous result of another request, and after one later
    attempt for each of the outputs ``added``, which its step then keeps, each made by an attempt that adds it to the
    result, and, for each of ``asked``, the size its row shows after that run and the sum of the kept outputs that
    `feedbax result outputs` lists, a read of the plan having decoded each receipt once. The inline Host's reads are
    its process's, not the backend's."""
    from feedbax import result_accounts
    from feedbax.contracts import effective_success
    from feedbax.bin.project_commands import run_project_command
    from feedbax.host_evidence import KeptHostEvidence
    from feedbax.persistence import canonical_evaluate, evidence
    from feedbax.validity.kept import KeptValidity
    from feedbax.validity.project_admission import ProjectValidity

    def run(*selection: str) -> None:
        out = io.StringIO()
        code = run_project_command(
            client.app.state, ["run", ".", *selection, "--json"], cwd=root / NAME, environment={}, stdout=out,
            stderr=io.StringIO(),
        )
        assert code == 0, out.getvalue()
        for item in json.loads(out.getvalue())["items"]:
            if item["disposition"] in {"admitted", "attached"}:
                wait_until(lambda job=item["job_id"]: (row := job_row(host, job)) and row["outcome"] is not None)

    decoded: dict[str, Counter[str]] = {
        name: Counter() for name in ("receipt", "request", "binding", "sources", "standing", "validity")
    }
    with studio(root, steps) as (client, _, _):
        for _ in range(again):
            run(*asked, "--again")
        if edited:
            for step in asked:
                path = root / NAME / "steps" / f"{step}.json"
                saved = json.loads(path.read_text())
                saved["base"]["inline"]["params"]["seed"] += 100
                path.write_text(json.dumps(saved))
            run(*asked)
        if added:
            for step in asked:
                path = root / NAME / "steps" / f"{step}.json"
                path.write_text(json.dumps(json.loads(path.read_text()) | {"keep": False}))
            run(*asked, "--again")
            for output in added:
                for step in asked:
                    path = root / NAME / "steps" / f"{step}.json"
                    saved = json.loads(path.read_text())
                    saved.setdefault("keep_outputs", {})[output] = True
                    path.write_text(json.dumps(saved))
                run(*asked)
        jobs = client.app.state.job_service
        jobs.kept_validity, jobs._host_evidence = KeptValidity(), KeptHostEvidence()
        result_accounts._store_accounts.cache_clear()
        canonical_evaluate.decode_rollout_request.cache_clear()
        canonical_evaluate.decode_evaluation_request.cache_clear()
        with monkeypatch.context() as patch:
            for kind, module, name, digest in (
                ("receipt", result_accounts, "read_success_object", lambda ref, *_: ref.sha256),
                ("request", effective_success, "read_success_request", lambda request, *_: request.id),
                ("request", canonical_evaluate, "decode_rollout_request", lambda request, *_: request),
                ("binding", canonical_evaluate, "read_resolved_evaluation", lambda _, manifest: manifest.id),
                ("sources", evidence, "read_sources", lambda _, roster: roster and roster.sha256),
                ("standing", result_accounts.ResultView, "_standing", lambda _, request, ref: ref.sha256),
                ("validity", ProjectValidity, "inspect", lambda _, view, published: published.ref.sha256),
            ):
                def counted(*args, _kind=kind, _digest=digest, _original=getattr(module, name), **kwargs):
                    if not in_host_process():
                        decoded[_kind][_digest(*args)] += 1
                    return _original(*args, **kwargs)
                patch.setattr(module, name, counted)
            run(*asked)
            ran = deepcopy(decoded)
            shown = whole_train_runs(client, client.post(URL + "/op/readProject", json={}).json()["project_id"], None)["window_map"]["evaluations"]
            rows = {row["key"]["step"]: row["result"]["size_bytes"] for row in shown if row["key"]["step"] in asked}
            assert set(rows) == set(asked) and all(count == 1 for count in decoded["receipt"].values()), decoded
        out = io.StringIO()
        code = run_project_command(
            client.app.state, ["result", "outputs", *asked, "--json"], cwd=root / NAME, environment={}, stdout=out,
            stderr=io.StringIO(),
        )
        assert code == 0, out.getvalue()
        listed = {
            result["address"].split("/")[-1].split("@")[0]: sum(
                item["size_bytes"] for item in result["outputs"] if item["custody"] == "kept"
            ) for result in json.loads(out.getvalue())["results"]
        }
    return ran, {step: (rows[step], listed[step]) for step in asked}


def test_a_cold_run_of_current_evaluates_reads_each_asked_receipt_once_whatever_the_rest_and_history(
    tmp_path, monkeypatch, inline_host,
):
    """Caught: the first `feedbax run` in a backend decodes an Evaluate's request or resolved binding from the Store,
    decodes a receipt or a source list twice, or reads the results of rows it did not ask for or of earlier attempts,
    so a new backend's first command costs time per row, per step of the project and per earlier run; or reads the
    result an address holds for an earlier request, whose request is not in the plan, though a status needs only that
    it exists.

    Varies the rows asked, the rest of the project, the earlier attempts of the asked rows, by Run Again and by attempts
    that add outputs to the result, and their earlier requests."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    variants = {
        "one asked": (SMALL, ["evaluate-0"], 0),
        "two asked": (LARGE, ["evaluate-0", "evaluate-1"], 0),
        "rest of the project": (LARGE, ["evaluate-0"], 0),
        "earlier attempts": (SMALL, ["evaluate-0"], 2),
        "earlier request": (SMALL, ["evaluate-0"], 1),
        "attempts that add outputs": (SMALL, ["evaluate-0"], 0),
    }
    counts = {}
    for name, (steps, asked, again) in variants.items():
        decoded, sizes = _cold_run_decodes(
            tmp_path / name.replace(" ", "-"), steps, asked, again, monkeypatch, inline_host,
            edited=name == "earlier request",
            added=("/v1/task/output/target_vel", "/v1/task/output/goal") if name == "attempts that add outputs" else (),
        )
        assert not decoded["request"] and not decoded["binding"], (name, decoded)
        assert all(
            count == 1 for kind, digests in decoded.items() if kind != "validity" for count in digests.values()
        ), (name, decoded)
        assert all(shown == listed for shown, listed in sizes.values()), (name, sizes)
        counts[name] = {kind: len(digests) for kind, digests in decoded.items()}
    one = counts["one asked"]
    assert one["receipt"] == 1, counts
    assert counts["two asked"]["receipt"] == 2, counts
    assert counts["rest of the project"] == counts["earlier attempts"] == counts["earlier request"] == one, counts
    assert counts["attempts that add outputs"] == one, counts


def _cold_train_run(root: Path, asked: list[int], monkeypatch) -> dict[str, Any]:
    """What a `feedbax run` of the trained pairs ``asked`` (`tests.support.trained_pairs`) costs in a backend that has
    read nothing: the Train receipts and Train requests it decodes, the terminal Train subjects the backend and the
    Host derive, and the bytes of each Host jobs read after the first."""
    from feedbax import result_accounts
    from feedbax.bin.project_commands import run_project_command
    from feedbax.contracts import effective_success
    from feedbax.host import HostClient
    from feedbax.persistence import evaluation_subject
    from tests.support import trained_pairs

    counts: dict[str, Any] = {"receipt": Counter(), "request": Counter(), "terminal": Counter(), "reads": []}

    def patched(patch: pytest.MonkeyPatch, name: str, count: Callable[..., None]) -> None:
        original = getattr(effective_success, name)

        @wraps(original)
        def counted(*args):
            value = original(*args)
            count(value)
            return value

        for module in list(sys.modules.values()):
            if getattr(module, name, None) is original:
                patch.setattr(module, name, counted)

    def receipt(success) -> None:
        if success.request.id.startswith("train:") and not in_host_process():
            counts["receipt"][success.attempt] += 1

    def request(decoded) -> None:
        if decoded.id.startswith("train:") and not in_host_process():
            counts["request"][decoded.id] += 1

    derive, call = evaluation_subject.terminal_train_subject_at, HostClient._call

    def terminal(store, receipt, request, **kwargs):
        counts["terminal"][receipt.sha256] += 1
        return derive(store, receipt, request, **kwargs)

    def host_call(self, op, **arguments):
        reply = call(self, op, **arguments)
        if op == "jobs_snapshot":
            counts["reads"].append(len(json.dumps(reply, default=str)))
        return reply

    with TemporaryDirectory(dir=root.parent) as home, monkeypatch.context() as patch:
        patch.setenv(WEB_DATA_VARIABLE, home)
        with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
            result_accounts._store_accounts.cache_clear()
            patched(patch, "read_success_object", receipt)
            patched(patch, "read_success_request", request)
            for module in list(sys.modules.values()):
                if getattr(module, "terminal_train_subject_at", None) is derive:
                    patch.setattr(module, "terminal_train_subject_at", terminal)
            patch.setattr(HostClient, "_call", host_call)
            out = io.StringIO()
            code = run_project_command(
                client.app.state,
                ["run", ".", *(f"{kind}-{index}" for index in asked for kind in ("train", "evaluate")), "--json"],
                cwd=root / trained_pairs.NAME, environment={}, stdout=out, stderr=io.StringIO(),
            )
            assert code == 0, out.getvalue()
            items = json.loads(out.getvalue())["items"]
    assert {item["disposition"] for item in items} == {"reused"}, items
    return counts


@pytest.mark.xdist_group(_TRAINED)
def test_a_cold_run_of_trains_and_their_evaluates_reads_and_derives_each_asked_train_once(trained, monkeypatch):
    """Caught: the first `feedbax run` in a backend decodes the receipt of a Train attempt that does not hold its
    request's result, decodes a Train's request from the Store though the plan holds it, derives a Train's terminal
    subject in both the backend and the Host, or asks the Host again for Train jobs it already read; so the command
    costs time per earlier attempt, per row it did not ask for and twice per Train.

    Varies the pairs asked, the rest of the project (pairs not asked) and history: a Train run again and resumed
    twice, with its Evaluate run again."""
    small, large = trained
    variants = {
        "one asked": (small, [0]),
        "two asked": (small, [0, 1]),
        "rest of the project": (large, [1]),
        "history": (large, [0]),
    }
    counts = {name: _cold_train_run(root, asked, monkeypatch) for name, (root, asked) in variants.items()}
    for name, (_, asked) in variants.items():
        found = counts[name]
        assert len(found["receipt"]) == len(asked) and set(found["receipt"].values()) == {1}, (name, found)
        assert not found["request"], (name, found)
        assert len(found["terminal"]) == len(asked) and set(found["terminal"].values()) == {1}, (name, found)
    later = {name: sum(found["reads"][1:]) for name, found in counts.items()}
    assert later["one asked"] == later["rest of the project"] == later["history"] <= later["two asked"], counts


def _shown_detail_decodes(
    root: Path, steps: int, shown: int, again: int, monkeypatch, host,
) -> tuple[dict[str, dict[str, Counter[str]]], Any]:
    """What a window's map read, and then its detail read of the first ``shown`` Evaluate runs, decode from the Store in
    a backend that has read nothing, after ``evaluate-0`` was run ``again`` more times: the Evaluate details, manifests,
    resolved bindings and states descriptors, by the receipt or object they were read for; and the detail read's
    reply."""
    from feedbax import result_accounts
    from feedbax.bin.project_commands import run_project_command
    from feedbax.host_evidence import KeptHostEvidence
    from feedbax.persistence import canonical_evaluate, evaluation_subject
    from feedbax.validity.kept import KeptValidity

    reads: dict[str, dict[str, Counter[str]]] = {}
    with studio(root, steps) as (client, _, revision):
        for _ in range(again):
            out = io.StringIO()
            code = run_project_command(
                client.app.state, ["run", ".", "evaluate-0", "--again", "--json"], cwd=root / NAME, environment={},
                stdout=out, stderr=io.StringIO(),
            )
            assert code == 0, out.getvalue()
            for item in json.loads(out.getvalue())["items"]:
                wait_until(lambda job=item["job_id"]: (row := job_row(host, job)) and row["outcome"] is not None)
        jobs = client.app.state.job_service
        jobs.kept_validity, jobs._host_evidence = KeptValidity(), KeptHostEvidence()
        result_accounts._store_accounts.cache_clear()
        for phase, read in (
            ("map", lambda: _plan(client, revision)),
            ("detail", lambda: client.post(f"{URL}/run-details", json={"revision": revision, "keys": [
                _row(f"evaluate-{index}") for index in range(shown)
            ]})),
        ):
            decoded = reads[phase] = {name: Counter() for name in ("detail", "manifest", "binding", "descriptor")}
            with monkeypatch.context() as patch:
                for kind, module, name, digest in (
                    ("detail", result_accounts, "read_evaluation_detail", lambda _, success: success.attempt),
                    ("manifest", evaluation_subject, "read_success_evaluation", lambda _, success: success.attempt),
                    ("binding", canonical_evaluate, "read_resolved_evaluation", lambda _, manifest: manifest.id),
                    ("descriptor", result_accounts, "_states_descriptor", lambda _, states: states.descriptor_sha256),
                ):
                    def counted(*args, _kind=kind, _digest=digest, _original=getattr(module, name), _decoded=decoded, **kwargs):
                        if not in_host_process():
                            _decoded[_kind][_digest(*args)] += 1
                        return _original(*args, **kwargs)
                    patch.setattr(module, name, counted)
                answered = read()
    return reads, answered


class _CountedId(str):
    """A trial id that counts the comparisons made with it."""

    compared = 0
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        _CountedId.compared += 1
        return str.__eq__(self, other)


def test_a_steps_trials_are_compared_and_named_once_whatever_the_runs_and_results_that_state_them():
    """Caught: a read of a step's trials that searches each run's list for each trial, or names a list once a result."""
    registries = application_registries()

    def read(trials: int, runs: int) -> tuple[int, int]:
        plan = compile_project(shared_rows(runs), registries)
        ids = [f"trial-{number}" for number in range(trials)]
        first, others = ({_CountedId(id): (id,) for id in stated} for stated in (ids, ids[:-1]))
        evaluates = [row for row in plan.rows if row.key.step == "evaluate"]
        rows = [replace(row, trial_names=others if number else first) for number, row in enumerate(evaluates)]
        assert len({row.request_id for row in rows}) == runs
        attempts = {row.request_id: (PlanJobAttempt(
            f"job-{number}", JobStatus.SUCCEEDED, None, None, None, object(), output_size_bytes=1,
            detail=SimpleNamespace(read=lambda: EvaluationDetail(None, "ordinary", trials=tuple(ids[:-1]))),
        ),) for number, row in enumerate(rows)}
        _CountedId.compared = 0
        with counting(trial_labels) as counts:
            answer = step_trials(plan, rows, registries.python_tasks, rows, PlanJobAttempts(attempts, True))
        compared = _CountedId.compared
        assert [trial.id for trial in answer.conditions] == ids[:-1]
        assert [[trial.id for trial in recorded] for recorded in answer.recorded] == [ids[:-1]]
        assert answer.results == {f"job-{number}": 0 for number in range(runs)}
        return compared, counts["trial_labels"].calls

    small, more_runs, more_trials = read(50, 3), read(50, 6), read(100, 3)
    assert small == more_runs, (small, more_runs)
    assert 0 < more_trials[0] <= 2.1 * small[0] and more_trials[1] == small[1], (small, more_trials)


def test_a_steps_trials_read_the_saved_results_of_the_runs_asked_alone(tmp_path, monkeypatch):
    """Caught: a read of a step's trials that reads the saved results of runs the window does not show."""
    root = tmp_path / "projects"
    for runs in (4, 8):
        save_project(root / f"runs-{runs}", shared_rows(runs), name=f"runs-{runs}")
    read: list[str] = []

    def attempts(*, requests, addresses, **_):
        def attempt(request):
            def detail():
                read.append(request)
                return EvaluationDetail(None, "ordinary", trials=("trial-0",))

            return PlanJobAttempt(
                f"job-{request}", JobStatus.SUCCEEDED, None, None, None, object(), output_size_bytes=1,
                detail=SimpleNamespace(read=detail),
            )

        return PlanJobAttempts({request: (attempt(request),) for request in requests}, True)

    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        monkeypatch.setattr(client.app.state.job_service, "read_plan_attempts", attempts)

        def details(runs: int, asked: int) -> int:
            project = f"runs-{runs}"
            revision = client.post(f"/api/projects/{project}/op/readProject", json={}).json()["revision"]
            plan = client.app.state.project_folders.read_plan(project, revision=revision).plan
            rows = [row for row in plan.rows if row.key.step == "conditions"]
            assert len(rows) == runs
            read.clear()
            answer = client.get(f"/api/projects/{project}/step-trials", params={
                "revision": revision, "variant": "default", "step": "conditions",
                "row": [row.key.row for row in rows[:asked]],
            })
            assert answer.status_code == 200, answer.text
            assert set(answer.json()["results"]) == {f"job-{row.request_id}" for row in rows[:asked]}
            return len(read)

        assert [details(runs, asked) for runs in (4, 8) for asked in (0, 1, 4)] == [0, 1, 4, 0, 1, 4]


def test_a_figures_listed_values_are_compared_once_whatever_their_number():
    """Caught: a port's choices that search the values already listed for each value of a coordinate, as a trial's id."""
    def compared(trials: int) -> int:
        ids = tuple(_CountedId(f"trial-{number}") for number in range(trials))
        field = FieldDescriptor(dtype="text", dims=("trial",), label="Trial").model_copy(update={"inline_values": ids * 2})
        port = DatasetPort(
            schema_ids=("feedbax.test",), coordinates={"trial": field}, value_labels={"trial": {str(id): str(id) for id in ids}},
        )
        _CountedId.compared = 0
        lists = ValueLists()
        (choice,) = figure_port(port, StepInput(input="states"), lists, {}).selection
        found = _CountedId.compared
        offered = lists.choices(port, "trial")
        assert [stated.value for stated in offered.between(0, len(offered))] == list(ids)
        assert choice.values.count == trials
        return found

    small, large = compared(50), compared(100)
    assert large <= 2.1 * small + 10, (small, large)


def test_an_analyze_reply_names_its_lists_and_a_picker_reads_the_range_it_asks_for(tmp_path, monkeypatch):
    """Caught: the reply to opening an Analyze step carries or labels a list of trials, which a picker reads when it
    opens; a port or setting that offers the trials reads them again; a picker's read labels choices it does not return.
    Varies the ports, the trials and the range asked apart."""
    from feedbax.web.services import value_lists
    from tests.support.evaluate_condition_coordinates import _project

    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    work: Counter[str] = Counter()
    for owner, name in ((value_lists, "figure_member_label"), (value_lists, "CoordinateChoices")):
        original = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *args, original=original, name=name: work.update([name]) or original(*args))

    def read(ports: int, trials: int) -> tuple[int, Counter[str], dict[int, int]]:
        raw = _project()
        analysis = raw["documents"]["speed-analysis"]["payload"]
        chosen = "reach-0-left--load=quiet"
        analysis["operations"] |= {f"speed-{port}": analysis["operations"]["speed"] for port in range(1, ports)} | {
            f"change-{port}": {
                "label": "Change", "operation": "feedbax.difference",
                "params": {"variable": "speed", "baseline": {"coordinate": "trial", "value": chosen}},
                "inputs": {"dataset": {"element": f"speed-{port}" if port else "speed", "product": "speed"}},
            } for port in range(ports)
        }
        reach = raw["documents"]["simple-reaches-task"]["payload"]["validation_trials"]["reach"]
        reach["over"]["length"] = f"linspace(0.25 m, 0.75 m, {trials // 4})"
        name = f"ports-{ports}-{trials}"
        save_project(tmp_path / name, Project.model_validate(raw), name=name)
        with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
            url = f"/api/projects/{name}"
            body = {"revision": client.post(url + "/op/readProject", json={}).json()["revision"], "key": _row("analyze")}
            work.clear()
            response = client.post(f"{url}/op/readAnalyzeAuthoring", json=body)
            assert response.status_code == 200, response.text
            opened, reply = work.copy(), response.json()
            offered = [
                next(choice for choice in choices if choice["value"] == "trial")["values"] for choices in (
                    *(reply["figure_outputs"][f"speed-{port}" if port else "speed"]["speed"]["selection"] for port in range(ports)),
                    *(reply["choices"][f"change-{port}"]["baseline"]["coordinates"] for port in range(ports)),
                )
            ]
            assert {values["count"] for values in offered} == {trials}
            (stated,) = offered[-1]["stated"]
            assert stated["value"] == chosen and stated["label"] != chosen
            labelled = {}
            for asked in (10, 80):
                work.clear()
                answer = client.post(f"{url}/op/readAnalyzeValues", json=body | {
                    "address": offered[0]["address"], "range": {"first": 0, "count": asked},
                })
                assert answer.status_code == 200, answer.text
                assert answer.json()["count"] == trials and len(answer.json()["choices"]) == asked
                labelled[asked] = work["figure_member_label"]
        return len(response.content), opened, labelled

    sizes = {(ports, trials): read(ports, trials) for ports in (1, 4) for trials in (100, 10_000)}
    for trials in (100, 10_000):
        assert sizes[1, trials][1]["CoordinateChoices"] == sizes[4, trials][1]["CoordinateChoices"], sizes
    for ports in (1, 4):
        small, large = sizes[ports, 100], sizes[ports, 10_000]
        # A count has two more digits. At 100 trials the 25 distances are few enough to be stated whole.
        assert large[0] < small[0] + 100, sizes
        assert large[1]["figure_member_label"] <= small[1]["figure_member_label"], sizes
    assert all(labelled == {10: 10, 80: 80} for _, _, labelled in sizes.values()), sizes


def test_opening_an_analyze_step_reads_the_attempts_of_the_evaluates_it_stacks_alone(tmp_path, monkeypatch):
    """Caught: opening an Analyze step reads the attempts of every step of the project. Varies the rest of the project."""
    from feedbax.jobs import PlanJobReader

    read: list[str] = []
    original = PlanJobReader.read_plan_attempts

    def counted(self, *, requests, **kwargs):
        read.extend(requests)
        return original(self, requests=requests, **kwargs)

    monkeypatch.setattr(PlanJobReader, "read_plan_attempts", counted)
    for steps in (SMALL, LARGE):
        with studio(tmp_path / str(steps), steps) as (client, _, revision):
            plan = client.app.state.project_folders.read_plan(NAME, revision=revision).plan
            (evaluate,) = (run.request_id for run in plan.runs if run.key.step == "evaluate-0")
            read.clear()
            response = client.post(f"{URL}/op/readAnalyzeAuthoring", json={"revision": revision, "key": _row("wide-analysis-0")})
            assert response.status_code == 200, response.text
            assert read == [evaluate], steps


def test_a_window_reads_the_detail_of_the_evaluate_runs_it_shows_and_no_others(tmp_path, monkeypatch, inline_host):
    """Caught: a window map that reads the detail of every Evaluate run it maps (its manifest, resolved binding and
    states descriptor), so a window showing a step of 240 runs for the first time reads 240 results; or a detail read
    whose cost grows with the runs it does not return or with their earlier attempts.

    Varies the runs shown, the rest of the project and the earlier attempts of the shown run."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    variants = {
        "one shown": (SMALL, 1, 0),
        "two shown": (LARGE, 2, 0),
        "rest of the project": (LARGE, 1, 0),
        "earlier attempts": (SMALL, 1, 2),
    }
    counts = {}
    for name, (steps, shown, again) in variants.items():
        reads, answered = _shown_detail_decodes(
            tmp_path / name.replace(" ", "-"), steps, shown, again, monkeypatch, inline_host,
        )
        assert not any(reads["map"].values()), (name, reads["map"])
        assert answered.status_code == 200, answered.text
        assert len(runs := answered.json()["runs"]) == shown and all("trials" in run["result"] for run in runs), runs
        detail = reads["detail"]
        assert len(detail["detail"]) == shown and set(detail["detail"].values()) == {1}, (name, detail)
        counts[name] = {kind: sum(digests.values()) for kind, digests in detail.items()}
    assert counts["rest of the project"] == counts["earlier attempts"] == counts["one shown"], counts
    assert all(count == 2 * counts["one shown"][kind] for kind, count in counts["two shown"].items()), counts


def _cold_status(root: Path, asked: list[int] | None, monkeypatch) -> tuple[dict[str, dict], Counter[str]]:
    """The rows of `feedbax status` for the trained pairs ``asked`` (every row when None) in a backend that has read
    nothing, by step, with what its standings read of the results' owned objects: listings of a result's objects,
    model tree documents, metric chunks and lookups of an object's damage record."""
    from feedbax import result_accounts
    from feedbax.bin.project_commands import run_project_command
    from feedbax.persistence import receipt_closure, train_metrics
    from tests.support import trained_pairs

    counts: Counter[str] = Counter()
    with TemporaryDirectory(dir=root.parent) as home, monkeypatch.context() as patch:
        patch.setenv(WEB_DATA_VARIABLE, home)
        with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
            result_accounts._store_accounts.cache_clear()
            for owner, name, kind in (
                (receipt_closure, "result_objects", "owned"),
                (ImmutableArtifactBlobProvider, "get_tree", "tree"),
                (train_metrics, "_read_node", "chunk"),
                (result_accounts._ObservedStore, "check_sound", "lookup"),
            ):
                def counted(*args, _original=getattr(owner, name), _kind=kind, **kwargs):
                    if not in_host_process():
                        counts[_kind] += 1
                    return _original(*args, **kwargs)
                patch.setattr(owner, name, counted)
            selection = [] if asked is None else [f"{kind}-{index}" for index in asked for kind in ("train", "evaluate")]
            out = io.StringIO()
            code = run_project_command(
                client.app.state, ["status", ".", *selection, "--json"], cwd=root / trained_pairs.NAME,
                environment={}, stdout=out, stderr=io.StringIO(),
            )
            reply = json.loads(out.getvalue())
            assert code == 0, reply
    return {row["key"]["step"]: row for row in reply["window_map"]["rows"]}, counts


@pytest.mark.xdist_group(_TRAINED)
def test_a_cold_check_of_trains_reads_none_of_their_objects_until_the_store_records_damage(
    trained, tmp_path, monkeypatch,
):
    """Caught: a result's standing lists and looks up every object the result owns though the Store records no
    damage, so a Train's status costs time per checkpoint; or a damage record on one checkpoint is missed, or makes
    another row corrupt.

    Varies the checkpoints per Train (3 and 12), the pairs asked, the rest of the project and history."""
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.receipt_content import success_content_objects
    from feedbax.persistence.store_damage import read_damage, record_damage
    from tests.support.trained_pairs import NAME as PAIRS

    short, long = trained
    variants = {
        "one asked": (short, [0]),
        "two asked": (short, [0, 1]),
        "rest of the project": (long, [1]),
        "history": (long, [0]),
    }
    for name, (root, asked) in variants.items():
        rows, counts = _cold_status(root, asked, monkeypatch)
        assert {row["status"] for row in rows.values()} == {"succeeded"}, (name, rows)
        assert not counts, (name, counts)

    clone(short, tmp_path / "damaged")
    short = tmp_path / "damaged"
    before, _ = _cold_status(short, None, monkeypatch)
    (train,) = (
        run.request_id
        for run in ProjectFolderService(short, application_registries()).read_plan(PAIRS, revision=None).plan.runs
        if run.key.step == "train-0"
    )
    store = ImmutableArtifactBlobProvider(short / PAIRS / "results")
    view = SuccessView(store)
    (receipt,) = (
        receipt for receipt in map(view.read_receipt, view.attempt_refs().values()) if receipt.request.id == train
    )
    (checkpoint,) = receipt.products["checkpoint"]
    damaged = success_content_objects(store, checkpoint)[-1]
    with store._exclusive_lock(create=False):
        record_damage(store, damaged, ValueError("The checkpoint's bytes differ."), verifier="object verification")
    after, counts = _cold_status(short, None, monkeypatch)
    record = read_damage(store, damaged.sha256)
    assert record is not None
    assert (after["train-0"]["status"], after["train-0"]["reason"]) == ("corrupt", record.reason), after["train-0"]
    assert {step: row["status"] for step, row in after.items() if step != "train-0"} == {
        step: row["status"] for step, row in before.items() if step != "train-0"
    }
    assert counts["owned"], counts


def _cold_validity(root: Path, command: str, asked: list[int] | None, monkeypatch) -> Counter[str]:
    """What `feedbax <command>` of the trained pairs ``asked`` (every row when None) does toward validity in a
    backend that has read nothing: the decisions it makes, by receipt, and the archived source files it reads, the
    source contents it parses and the source comparisons it makes."""
    from feedbax import result_accounts
    from feedbax.bin.project_commands import run_project_command
    from feedbax.validity import project_admission, source
    from tests.support import trained_pairs

    counts: Counter[str] = Counter()
    with TemporaryDirectory(dir=root.parent) as home, monkeypatch.context() as patch:
        patch.setenv(WEB_DATA_VARIABLE, home)
        with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
            result_accounts._store_accounts.cache_clear()
            source._parse.cache_clear()
            for owner, name, kind in (
                (project_admission, "decide_validity", "decision"),
                (result_accounts.ResultView, "read_source", "archived"),
                (source, "_parsed", "parsed"),
                (source, "_compare", "compared"),
            ):
                def counted(*args, _original=getattr(owner, name), _kind=kind, **kwargs):
                    if not in_host_process():
                        counts[_kind if _kind != "decision" else f"decision {args[0].sha256}"] += 1
                    return _original(*args, **kwargs)
                patch.setattr(owner, name, counted)
            selection = [] if asked is None else [f"{kind}-{index}" for index in asked for kind in ("train", "evaluate")]
            out = io.StringIO()
            code = run_project_command(
                client.app.state, [command, ".", *selection, "--json"], cwd=root / trained_pairs.NAME,
                environment={}, stdout=out, stderr=io.StringIO(),
            )
            assert code == 0, out.getvalue()
    return counts


@pytest.mark.xdist_group(_TRAINED)
def test_a_cold_run_or_status_decides_each_asked_row_once_and_compares_no_source_code(trained, tmp_path, monkeypatch):
    """Caught: deciding whether a result is current also builds its notice, so a new backend's first command reads
    each changed source file from the Store, parses both versions and compares them, per row and per Feedbax file
    changed since the result was made; or admission decides each row again after the results read.

    Varies the Feedbax files changed since the results were made (0, 2 and 8 of those their traces recorded), the
    pairs asked, the rest of the project (pairs not asked) and history. `feedbax status --json` answers every row, so
    its rows asked are the project's."""
    from tests.support.changed_sources import changed_feedbax, traced_feedbax_files
    from tests.support.trained_pairs import NAME as PAIRS

    small, large = trained
    traced = traced_feedbax_files(large / PAIRS / "results")
    variants = {
        ("run", "one asked"): (small, [0], 1),
        ("run", "two asked"): (small, [1, 0], 2),
        ("run", "rest of the project"): (large, [1], 1),
        ("run", "history"): (large, [0], 1),
        ("status", "two pairs"): (small, None, 2),
        ("status", "three pairs and history"): (large, None, 3),
    }
    for changed in (0, 2, 8):
        with changed_feedbax(tmp_path / f"changed-{changed}", traced[:changed]):
            for (command, name), (root, asked, pairs) in variants.items():
                counts = _cold_validity(root, command, asked, monkeypatch)
                decisions = {kind: count for kind, count in counts.items() if kind.startswith("decision")}
                work = {kind: count for kind, count in counts.items() if not kind.startswith("decision")}
                assert not work, (changed, command, name, counts)
                assert len(decisions) == 2 * pairs and set(decisions.values()) == {1}, (changed, command, name, counts)


@pytest.mark.xdist_group(_TRAINED)
def test_a_status_of_steps_compiles_and_reads_the_receipts_of_their_closure_whatever_the_rest_of_the_project(
    trained, monkeypatch,
):
    """Caught: `feedbax status <step>` compiles every step of the project and reads the receipts of every row, to
    print the rows of one step, so its cost grows with the project, or with the earlier attempts of rows it does not
    ask for.

    Varies the steps asked (one Evaluate, then two), the rest of the project (pairs not asked) and the earlier
    attempts of the asked rows. The steps compiled are the asked Evaluates and the Trains they read; the receipts
    opened are of those steps' rows, counted per row asked and not per row of the project."""
    from feedbax import result_accounts
    from feedbax.bin.project_commands import run_project_command
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.planner.compile_session import CompileSession
    from tests.support.trained_pairs import NAME as PAIRS

    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    small, large = trained
    variants = {
        "one asked": (small, [0]),
        "two asked": (small, [0, 1]),
        "rest of the project": (large, [1]),
        "earlier attempts": (large, [0]),
    }
    opened_receipts = {}
    for name, (root, asked) in variants.items():
        store = root / PAIRS / "results"
        closure = {f"{kind}-{index}" for index in asked for kind in ("train", "evaluate")}
        plan = ProjectFolderService(root, application_registries()).read_plan(PAIRS, revision=None).plan
        requests = {run.request_id for run in plan.runs if run.key.step in closure}
        view = SuccessView(ImmutableArtifactBlobProvider(store))
        attempts = view.attempt_refs().values()
        receipts = {ref.sha256 for ref in attempts if view.read_receipt(ref).request.id in requests}
        composed: Counter[str] = Counter()
        with TemporaryDirectory(dir=root.parent) as home, monkeypatch.context() as patch:
            patch.setenv(WEB_DATA_VARIABLE, home)
            with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
                out = io.StringIO()
                result_accounts._store_accounts.cache_clear()
                forget_read_objects(patch)
                with _compiled(composed), _opened(store, monkeypatch) as opened:
                    code = run_project_command(
                        client.app.state, ["status", ".", *(f"evaluate-{index}" for index in asked), "--json"],
                        cwd=root / PAIRS, environment={}, stdout=out, stderr=io.StringIO(),
                    )
        assert code == 0, out.getvalue()
        assert composed.keys() == closure, (name, composed)
        read = opened.keys() & {ref.sha256 for ref in attempts}
        assert read and read <= receipts, (name, len(read), len(receipts))
        opened_receipts[name] = len(read)
    assert opened_receipts["two asked"] == 2 * opened_receipts["one asked"], opened_receipts
    assert opened_receipts["rest of the project"] == opened_receipts["one asked"], opened_receipts


@pytest.mark.xdist_group(_TRAINED)
def test_the_notices_of_shown_runs_parse_and_compare_each_changed_source_once_whatever_the_runs(
    trained, tmp_path, monkeypatch,
):
    """Caught: a shown run's notice parses a changed source file, or compares its archived and current versions for
    the same entered functions, again for each result that recorded it; a new backend reads or parses again the files
    an earlier one compared, because the comparison was not kept or is found by something that differs between
    processes; a comparison is used after the present file has changed again; or a shown result's notice is missing
    the Feedbax files changed since it was made.

    Varies the Train runs shown (one and three), the traced Feedbax files changed (0, 2 and 8) and the earlier backends
    (none and one, on the same cache folder). Each changed file has one archived and one current content, which every
    result recorded."""
    from hashlib import sha256

    from feedbax import result_accounts
    from feedbax.home import CACHE_VARIABLE
    from feedbax.validity import source
    from tests.support.changed_sources import changed_feedbax, traced_feedbax_files
    from tests.support.trained_pairs import NAME as PAIRS

    _, projects = trained
    traced = traced_feedbax_files(projects / PAIRS / "results")
    url = f"/api/projects/{PAIRS}"

    def details(
        cache: Path, pairs: int, edited: Path | None = None,
    ) -> tuple[list[list[dict]], Counter, Counter, Counter]:
        """The notices of each run as a new backend on ``cache`` reads them, the contents it parses, the comparisons it makes
        and the archived sources it reads. What it keeps is written when this returns. The file ``edited`` gains a
        function once the backend has named the code it keeps its reads under."""
        parsed: Counter[str] = Counter()
        compared: Counter[tuple] = Counter()
        archived: Counter[str] = Counter()
        with TemporaryDirectory(dir=tmp_path) as home, monkeypatch.context() as patch:
            patch.setenv(WEB_DATA_VARIABLE, home)
            patch.setenv(CACHE_VARIABLE, str(cache))
            with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
                result_accounts._store_accounts.cache_clear()
                source._parse.cache_clear()
                parse, compare, read = source._parsed, source._compare, result_accounts.ResultView.read_source

                def parsing(data):
                    parsed[sha256(data).hexdigest()] += 1
                    return parse(data)

                def comparing(before, current, entered):
                    compared[sha256(before).hexdigest(), sha256(current).hexdigest(), entered] += 1
                    return compare(before, current, entered)

                def reading(view, ref):
                    archived[ref.sha256] += 1
                    return read(view, ref)

                patch.setattr(source, "_parsed", parsing)
                patch.setattr(source, "_compare", comparing)
                patch.setattr(result_accounts.ResultView, "read_source", reading)
                revision = client.post(url + "/op/readProject", json={}).json()["revision"]
                if edited is not None:
                    client.app.state.project_folders.compiles.code_key(projects / PAIRS)
                    with edited.open("a") as stream:
                        stream.write("\n\ndef _installed_later():\n    return None\n")
                keys = [{"variant": "default", "step": f"train-{index}", "row": "default"} for index in range(pairs)]
                response = client.post(f"{url}/run-details", json={"revision": revision, "keys": keys})
                assert response.status_code == 200, response.text
                client.app.state.project_folders.compiles.writer.flush()
        reply = response.json()
        runs = [
            [reply["notices"][item["notice"]] for item in run.get("notices", ())] for run in reply["runs"]
        ]
        return runs, parsed, compared, archived

    for count in (0, 2, 8):
        changed = traced[:count]
        with changed_feedbax(tmp_path / f"changed-{count}", changed):
            for pairs in (1, 3):
                cache = tmp_path / f"cache-{count}-{pairs}"
                runs, parsed, compared, _ = details(cache, pairs)
                for run in runs:
                    noticed = {
                        difference["path"]["path"] for notice in run
                        for difference in (*notice.get("code", ()), *notice.get("outside_computation", ()))
                        if difference["kind"] == "source"
                    }
                    assert noticed == set(changed), (count, pairs, noticed)
                assert len(parsed) == 2 * count and set(parsed.values()) <= {1}, (count, pairs, parsed)
                assert set(compared.values()) <= {1}, (count, pairs, compared)
                again, parsed, _, archived = details(cache, pairs)
                assert (again, parsed, archived) == (runs, {}, {}), (count, pairs, parsed, archived)
            if changed:
                current = tmp_path / f"changed-{count}" / "feedbax" / changed[0]
                runs, parsed, _, _ = details(cache, 3, edited=current)
                assert len(parsed) == 2 and sha256(current.read_bytes()).hexdigest() in parsed, (count, parsed)
                assert all("_installed_later" in json.dumps(run) for run in runs), runs


@pytest.mark.xdist_group(_TRAINED)
def test_run_details_state_each_distinct_notice_once_whatever_the_runs(trained, tmp_path, monkeypatch):
    """Caught: the reply repeats the changed files for each shown run with the same notice, so its size grows with the
    runs times the files; or a run made in another environment is given the notice of the others.

    Varies the Train runs shown (one and three) with 2 traced Feedbax files changed, then the states the three runs
    were made in (one and two, the second with another jax)."""
    from feedbax.validity import project_admission
    from tests.support.changed_sources import changed_feedbax, traced_feedbax_files
    from tests.support.trained_pairs import NAME as PAIRS

    _, projects = trained
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    plan = ProjectFolderService(projects, application_registries()).read_plan(PAIRS, revision=None).plan
    (other,) = (run.request_id for run in plan.runs if run.key.step == "train-2")
    url = f"/api/projects/{PAIRS}"
    traces = project_admission.receipt_traces

    def elsewhere(view, receipt):
        made = traces(view, receipt)
        return made if receipt.request.id != other else tuple(
            trace.model_copy(update={"environment": {**trace.environment, "jax": "0.0.1"}}) for trace in made
        )

    def details(pairs: int) -> tuple[dict, int]:
        with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
            revision = client.post(url + "/op/readProject", json={}).json()["revision"]
            keys = [{"variant": "default", "step": f"train-{index}", "row": "default"} for index in range(pairs)]
            response = client.post(f"{url}/run-details", json={"revision": revision, "keys": keys})
            assert response.status_code == 200, response.text
            return response.json(), len(response.content)

    with changed_feedbax(tmp_path / "changed", traced_feedbax_files(projects / PAIRS / "results")[:2]):
        one, small = details(1)
        three, large = details(3)
        monkeypatch.setattr(project_admission, "receipt_traces", elsewhere)
        mixed, _ = details(3)
    (notice,) = one["notices"]
    assert three["notices"] == [notice]
    assert large - small < len(json.dumps(notice)), (small, large)
    assert len(mixed["notices"]) == 2, mixed["notices"]
    for index, run in enumerate(mixed["runs"]):
        (item,) = run["notices"]
        environment = mixed["notices"][item["notice"]].get("environment", [])
        assert [change["before"] for change in environment] == (["0.0.1"] if index == 2 else []), run


def _edited_analyses(steps: int, edited: int, *, wide: bool = False, variants: int = 0) -> Project:
    """`swept_project(steps, 2)` with the first ``edited`` groups' velocity Analyzes reading the Analysis document
    `edited-analysis`; with ``wide``, a Report `summary` of the velocity Analyze of every group; with ``variants``, a
    project sweep whose row ``i`` patches the seed of `train-i`."""
    from tests.support.populated_project import swept_project

    raw = swept_project(steps, 2).model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["edited-analysis"] = {
        "schema": raw["documents"]["velocity-analysis"]["schema"], "label": "Edited analysis",
        "base": {"document": "velocity-analysis"},
        "differences": {"/operations/summarize/params/bounds_scale": {"value": 1.5}},
    }
    for group in range(edited):
        raw["steps"][f"velocity-analysis-{group}"]["base"] = {"document": "edited-analysis"}
    groups = steps // 5
    if wide:
        raw["documents"]["summary-report"] = {
            "schema": "feedbax.report_document.v1", "label": "Summary", "payload": {
                "schema_version": "feedbax.report_document.v1", "title": "Summary", "completeness": "complete",
                "blocks": [{"figure": f"velocity_{group}", "caption": f"Group {group}"} for group in range(groups)],
            },
        }
        raw["steps"]["summary"] = {
            "kind": "report", "label": "Summary", "base": {"document": "summary-report"},
            "inputs": {f"velocity_{group}": {
                "step": f"velocity-analysis-{group}", "element": "profile", "product": "figure",
            } for group in range(groups)},
            "sweep": {"axes": {f"shown_{group}": {"input": f"velocity_{group}"} for group in range(groups)}},
        }
    if variants:
        raw["sweep"] = {"rows": {f"r{row}": {"patches": {
            f"steps.train-{row}.base.inline.seed": {"value": 100 + row},
        }} for row in range(variants)}}
    return Project.model_validate(raw)


@contextmanager
def _compile_reads(monkeypatch) -> Iterator[dict[str, Any]]:
    """Count, on every thread, the plan parts read (by object), the steps composed, the entries read from the
    reverse edges, the variant rows applied and expanded, and the steps whose kept work is read from disk."""
    from feedbax.planner import project_plan
    from feedbax.planner.project_plan import EarlierGroups
    from feedbax.planner.project_plan import PlanPart

    counts: dict[str, Any] = {
        "parts": set(), "part_reads": 0, "edges": 0, "rows": Counter(), "expanded": 0, "kept": set(),
        "composed": Counter(),
    }
    lock = threading.Lock()
    read = PlanPart.__getattribute__

    def part_read(self, name):
        with lock:
            counts["parts"].add(id(self))
            counts["part_reads"] += 1
        return read(self, name)

    def edge(function):
        def counted(*args):
            for at in function(*args):
                counts["edges"] += 1
                yield at
            counts["edges"] += 1
        return counted

    apply_row, expand = project_plan._Compiler.apply_row, project_plan._Compiler.expand_variants
    compile_step = project_plan._Compiler.compile_step

    def compiled(self, variant, name, *args, **kwargs):
        counts["composed"][name] += 1
        return compile_step(self, variant, name, *args, **kwargs)

    def applied(self, row):
        counts["rows"][row.id] += 1
        return apply_row(self, row)

    def expanded(self, *args, **kwargs):
        counts["expanded"] += 1
        return expand(self, *args, **kwargs)

    get = EarlierGroups.get

    def kept(self, at, default=None):
        if at not in self:
            counts["kept"].add(at)
        return get(self, at, default)

    with monkeypatch.context() as patch:
        patch.setattr(PlanPart, "__getattribute__", part_read)
        for name in ("_step_readers", "_authored_readers", "_file_readers"):
            patch.setattr(project_plan, name, edge(getattr(project_plan, name)))
        patch.setattr(project_plan._Compiler, "apply_row", applied)
        patch.setattr(project_plan._Compiler, "expand_variants", expanded)
        patch.setattr(project_plan._Compiler, "compile_step", compiled)
        patch.setattr(EarlierGroups, "get", kept)
        yield counts


def _saved_change(
    root: Path, project: Project, revisions: int, change: Callable[[Project], None], asked: set[tuple[str, str]],
    monkeypatch, *, admit: bool = False,
) -> tuple[dict[str, Any], set[tuple[str, str]], dict[tuple[str, str], int]]:
    """Save ``project``, compile it whole, then save and compile whole ``revisions`` edits of the label of its last
    Report, then save ``change``: what the first compile of the changed revision asking for ``asked`` reads, with
    ``admit`` the admission of the first run of each asked step, and the background compile of the revision's other
    steps until it ends; the steps whose parts were read, and each asked step's (and each step it reads) entries
    computed."""
    from feedbax.jobs import JobService
    from feedbax.planner.compile_session import wait_for_quiet
    from feedbax.web.services.project_plan import admit_run_selection

    class Admitted(Exception):
        pass

    def admitted(self, token, folders, decide, **_):
        decide()
        raise Admitted

    monkeypatch.setenv(WEB_DATA_VARIABLE, str(root / "home"))
    save_project(root / NAME, project)
    last = max((name for name in project.steps if name.startswith("report-")), key=lambda name: int(name[7:]))
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        opened = client.post(URL + "/op/readProject", json={}).json()
        project_id = opened["project_id"]
        folders = client.app.state.project_folders
        folders.read_plan(project_id, revision=opened["revision"])
        for revision in range(revisions):
            project.steps[last].label = f"Report, edit {revision}"
            save_project(root / NAME, project)
            folders.read_plan(project_id, revision=folders.read(project_id).revision)
        before = folders.read_plan(project_id, revision=folders.read(project_id).revision).plan
        change(project)
        save_project(root / NAME, project)
        revision = folders.read(project_id).revision
        with _compile_reads(monkeypatch) as counts:
            settled = folders.read_plan(project_id, revision=revision, steps=asked)
            if admit:
                targets = [next(iter(settled.plan.runs_of({at}))).key for at in sorted(asked)]
                trains = [run.key for run in settled.plan.runs_of({
                    source for at in asked for source in settled.plan.closure(at) if source[1].startswith("train-")
                })]
                read = client.app.state.project_plan.read(project_id, revision=revision, steps=asked)
                with monkeypatch.context() as patch, pytest.raises(Admitted):
                    patch.setattr(JobService, "_retry", lambda *_, **__: None)
                    patch.setattr(JobService, "_admit_decided", admitted)
                    admit_run_selection(
                        read, targets, folders, client.app.state.job_service, token="change", long_run=LONG_RUN_THRESHOLD, named=targets,
                        confirmed=trains,
                    )
            wait_for_quiet(lambda: False)
        whole = folders.read_plan(project_id, revision=revision).plan
    parts = {id(part): at for plan in (before, whole) for at, part in plan.parts.items()}
    read_steps = {parts[part] for part in counts["parts"] if part in parts}
    return counts, read_steps, dict(settled.computed)


def _first_group(groups: int = 1) -> set[tuple[str, str]]:
    """The steps of the first ``groups`` groups that the velocity Report of each reads, and those Reports."""
    return {("default", f"{kind}-{group}") for group in range(groups)
            for kind in ("train", "evaluate", "velocity-analysis", "report")}


def _bounds(project: Project) -> None:
    document = project.documents["edited-analysis"]
    project.documents["edited-analysis"] = type(document).model_validate(
        document.model_dump(mode="json", by_alias=True, exclude_unset=True)
        | {"differences": {"/operations/summarize/params/bounds_scale": {"value": 2.5}}},
    )


@pytest.mark.parametrize(("steps", "revisions", "edited"), [(10, 0, 1), (30, 0, 1), (10, 3, 1), (10, 0, 2)])
def test_a_saved_document_compiles_and_admits_only_its_readers_and_the_rows_admitted(
    tmp_path, monkeypatch, steps, revisions, edited,
):
    """Caught: a save compiles the project again, or its first compile or admission reads, compiles or looks up the
    parts or edges of steps that neither read what changed nor are asked for, so a save costs the size of the project
    or of its history."""
    counts, read, computed = _saved_change(
        tmp_path, _edited_analyses(steps, edited), revisions, _bounds,
        {("default", f"report-{group}") for group in range(edited)}, monkeypatch, admit=True,
    )
    changed = {f"{kind}-{group}" for group in range(edited) for kind in ("velocity-analysis", "report")}
    assert set(counts["composed"]) == changed, counts["composed"]
    assert read <= _first_group(edited), read - _first_group(edited)
    assert {at for at, entries in computed.items() if entries} == {("default", step) for step in changed}, computed
    assert counts["edges"] <= 12 * edited, counts["edges"]
    assert not counts["expanded"] and not counts["kept"]


@pytest.mark.parametrize(("steps", "revisions", "edited"), [(10, 0, 1), (30, 0, 1), (10, 3, 1), (10, 0, 2)])
def test_a_saved_step_compiles_only_its_readers_though_every_report_asks_which_card_holds_its_figure(
    tmp_path, monkeypatch, steps, revisions, edited,
):
    """Caught: an edit of any step compiles again each step that selects an element of an Analyze card, because which
    card holds it was learned from every step."""
    project = _edited_analyses(steps, 1)

    def rename(project: Project) -> None:
        for group in range(edited):
            project.steps[f"wide-analysis-{group}"].label = "Renamed"
            project.steps[f"velocity-analysis-{group}"].label = "Renamed"

    counts, _, _ = _saved_change(
        tmp_path, project, revisions, rename, {("default", step) for step in project.steps}, monkeypatch,
    )
    assert set(counts["composed"]) == {
        f"{kind}-{group}" for group in range(edited) for kind in ("wide-analysis", "velocity-analysis", "report")
    }, counts["composed"]


def _save_steps(folder: Path, project: Project) -> None:
    """Save ``project`` in ``folder``, without the files of steps it does not have."""
    ended = [path for path in (folder / "steps").glob("*.json") if path.stem not in project.steps]
    with changing(*ended):
        for path in ended:
            path.unlink()
    save_project(folder, project)


@pytest.mark.parametrize(("sizes", "changed"), [
    ({}, 2), ({"seeds": 4}, 4), ({"masses": 4}, 2), ({"steps": 3}, 2), ({"revisions": 2}, 2),
], ids=["base", "asked", "rows", "project", "history"])
def test_an_edit_of_a_swept_value_lowers_only_the_rows_that_read_it(tmp_path, sizes, changed):
    """Caught: an edit of one value of a sweep lowers every row of its step, or every row of an Analyze that reads it."""
    from tests.support.compile_projects import many_models

    sizes = {"steps": 1, "seeds": 2, "masses": 2, "revisions": 0} | sizes
    save_project(tmp_path / "edited", many_models(sizes["steps"], 1, sizes["seeds"], sizes["masses"]))
    folders = ProjectFolder(tmp_path, application_registries())
    file = tmp_path / "edited" / "steps" / "evaluate-0.json"
    folders.read_plan("edited", revision=folders.read("edited").revision)
    for number in range(sizes["revisions"] + 1):
        content = json.loads(file.read_text())
        content["sweep"]["axes"]["mass"]["values"][0] += 1 / 1024
        with changing(file):
            file.write_text(json.dumps(content))
        computed = folders.read_plan("edited", revision=folders.read("edited").revision).computed
    folders.close()
    # Each step's composition and sweep, where they changed, and its rows.
    assert {step: count for (_, step), count in computed.items() if count} == {
        "evaluate-0": 2 + changed, "velocity-0": 1 + changed,
    }


_OF_A_MASS = (
    "feedbax.compiler.model_attachment:lower_evaluate_attachments",
    "feedbax.compiler.checkpoint_fit:learned_values_place",
)
_OF_NO_MASS = (
    "feedbax.contracts.rollout:authored_rollout_settings",
    "feedbax.contracts.rollout:resolve_trial_ids",
    "feedbax.planner.project_plan:_lower_evaluation_task_edits",
    "feedbax.planner.project_plan:_evaluation_field_port",
    "feedbax.planner.trial_names:trial_name_parts",
    "feedbax.compiler.graph_schema:validate_graph_connection_schema",
    "feedbax.execution.trial_resolution:_compile_paired_task",
    "feedbax.execution.evaluation_fields:FieldItems.read",
)
"""What the rows of an Evaluate, and of an Analyze of each of its runs, derive together, through `_Compiler.share` or as
their pairs' Task: from each swept mass, and from nothing that states one."""
_OF_A_RUN = {
    "feedbax.contracts.member_stack:shared_dataset_port": 2,
    "feedbax.contracts.operation:require_dataset_port": 2,
    "feedbax.planner.project_analyze:_stack_port": 3,
    "feedbax.planner.project_analyze:_fitted_outputs": 2,
    "feedbax.planner.project_analyze:_indexed_output": 2,
}
"""What an Analyze of one run derives from a port that names the run: for each of its two operations, and once more to
name it in the run's own port."""


def _swept_folder(root: Path, steps: int, seeds: int, masses: int) -> ProjectFolder:
    from tests.support.compile_projects import many_models

    save_project(root / "edited", many_models(steps, 1, seeds, masses))
    return ProjectFolder(root, application_registries())


def _edit_masses(root: Path, values: int, number: int) -> None:
    """Write ``values`` masses no revision before had in the sweep of ``evaluate-0``."""
    file = root / "edited" / "steps" / "evaluate-0.json"
    content = json.loads(file.read_text())
    for index in range(values):
        content["sweep"]["axes"]["mass"]["values"][index] = 100 + number + index / 8
    with changing(file):
        file.write_text(json.dumps(content))


def _shared_after(root: Path, *, steps=1, seeds=2, masses=3, values=1, revisions=0) -> dict[str, Counter]:
    """The calls of each shared derivation, by input, that an edit of ``values`` masses makes after ``revisions``
    others."""
    folders = _swept_folder(root, steps, seeds, masses)
    folders.read_plan("edited", revision=folders.read("edited").revision)
    for number in range(revisions + 1):
        with counting(*(Derivation(target, key=distinct_arguments) for target in (*_OF_A_MASS, *_OF_NO_MASS, *_OF_A_RUN))) as counts:
            _edit_masses(root, values, number)
            folders.read_plan("edited", revision=folders.read("edited").revision)
    folders.close()
    return {name: count.inputs for name, count in counts.derivations.items()}


def test_an_edit_of_a_swept_number_derives_again_only_what_its_number_is_in(tmp_path):
    """Caught: rows that share work derive it again after an edit that left what it reads as it was, so that an edit
    costs what the rows, the rest of the project or the edits before it cost."""
    counts = {}
    for name, sizes in {
        "one": {}, "rows": {"seeds": 4}, "masses": {"masses": 5}, "project": {"steps": 3}, "history": {"revisions": 3},
        "two": {"values": 2},
    }.items():
        derived = _shared_after(tmp_path / name, **sizes)
        assert all(calls == 1 for inputs in derived.values() for calls in inputs.values()), (name, derived)
        counts[name] = {name: len(inputs) for name, inputs in derived.items()}

    def expected(values: int, seeds: int) -> dict[str, int]:
        derivations = dict.fromkeys(_OF_NO_MASS, 0) | dict.fromkeys(_OF_A_MASS, values) | {
            target: count * values * seeds for target, count in _OF_A_RUN.items()
        }
        return {target.rsplit(":")[-1]: count for target, count in derivations.items()}

    assert counts.pop("two") == expected(2, 2)
    assert counts.pop("rows") == expected(1, 4)
    assert counts == dict.fromkeys(counts, expected(1, 2))


def test_an_edit_of_one_run_does_not_join_again_the_ports_of_the_runs_it_is_stacked_with(tmp_path):
    """Caught: an Analyze of every run derives its ports again from each run's, though the number edited changes only
    the coordinate that the stack adds."""
    from tests.support.compile_projects import swept_evaluate

    made = {}
    for name, sizes, revisions in (("one", (1, 2, 2), 0), ("runs", (2, 3, 4), 0), ("history", (1, 2, 2), 3)):
        project = swept_evaluate(*sizes).model_dump(mode="json", by_alias=True, exclude_unset=True)
        project["steps"]["evaluate-0"] = project["steps"].pop("evaluate")
        project["steps"]["velocity"]["inputs"]["states"]["step"] = "evaluate-0"
        root = tmp_path / name
        save_project(root / "edited", Project.model_validate(project))
        folders = ProjectFolder(root, application_registries())
        folders.read_plan("edited", revision=folders.read("edited").revision)
        for number in range(revisions + 1):
            with counting(
                Derivation("feedbax.contracts.member_stack:shared_dataset_port", key=lambda given: len(given["ports"])),
                *(Derivation(target) for target in _OF_A_RUN if "project_analyze" in target),
            ) as counts:
                _edit_masses(root, 1, number)
                plan = folders.read_plan("edited", revision=folders.read("edited").revision).plan
            assert not plan.diagnostics
        folders.close()
        made[name] = {target: count.calls for target, count in counts.derivations.items()}
        assert set(counts["shared_dataset_port"].inputs) == {1}, name
    assert made["runs"] == made["history"] == made["one"]


def _last_compiler(folders: ProjectFolder, project_id: str):
    (*_, state) = folders.plan_memo(project_id).states.values()
    return state.state.compiler


def _shared_held(memo: SavedPlanMemo) -> int:
    """How many shared entries the session holds, each of which the work of a held revision used, directly or through
    another."""
    compilers = [state.state.compiler for state in memo.states.values()]
    pending = [entry for compiler in compilers for entry in compiler.using[0].values()]
    for compiler in compilers:
        for work in (compiler.work, compiler.previous):
            for group in work.groups.values():
                pending.extend(group.uses.values())
                pending.extend(entry for entries in group.entry_uses.values() for entry in entries)
    used = set()
    while pending:
        if (entry := pending.pop()) not in used:
            used.add(entry)
            pending.extend(entry.uses)
    held = set(compilers[-1].work.shared.values())
    assert held <= used
    return len(held)


def test_a_session_holds_the_shared_work_its_held_revisions_used_however_many_edits_come_before(tmp_path, first_compile):
    """Caught: a result rows share outlives the revisions that used it, so that a backend's memory grows with each
    number edited and each step renamed or deleted.

    The compiled Tasks are counted by the keys this test added, once earlier tests' compiles have ended and what they
    kept is forgotten, since earlier tests in the process can leave Tasks that are released while it runs."""
    def compiled() -> bool:
        return not any(thread.name == "compile-session" for thread in threading.enumerate())

    wait_until(compiled)
    first_compile()
    earlier = set(PAIRED_TASKS)
    folders = _swept_folder(tmp_path, 2, 2, 2)
    project_id = folders.read("edited").project_id
    held = []
    for number in range(4 * _SAVED_PLAN_CACHE_SIZE):
        edited = folders.read("edited").project.model_copy(deep=True)
        (spare,) = (name for name in edited.steps if name.startswith(("evaluate-1", "spare")))
        step = edited.steps.pop(spare)
        edited.steps.pop("velocity-1", None)
        step.sweep.axes["mass"].values[0] = 50 + number
        edited.steps[f"spare-{number}"] = step
        _save_steps(tmp_path / "edited", edited)
        _edit_masses(tmp_path, 1, number)
        folders.read_plan("edited", revision=folders.read("edited").revision)
        if number in (2 * _SAVED_PLAN_CACHE_SIZE, 4 * _SAVED_PLAN_CACHE_SIZE - 1):
            wait_until(compiled)
            gc.collect()
            held.append((_shared_held(folders.plan_memo(project_id)), len(set(PAIRED_TASKS) - earlier)))
    folders.close()
    assert held[0] == held[1]
    assert min(held[0]) > 0


def _authored_rows(rows: dict) -> dict:
    return {"sweep": {"rows": rows}}


def _task_sweep(*values: float) -> dict:
    """A sweep of a member that the Task document does not have, whose every value is refused at its place."""
    return {"sweep": {"axes": {"missing": {"path": "trial_documents.task.missing.member", "values": list(values)}}}}


@pytest.mark.parametrize(("step", "before", "after"), [
    pytest.param("train", _task_sweep(1.5, 2.5), _task_sweep(3.5, 1.5, 2.5), id="a refused value moves"),
    pytest.param(
        "evaluate", {"inputs": {"subject": {"step": "train", "checkpoint": "last"}}},
        {"inputs": {"subject": {"step": "train-b", "checkpoint": "last"}}}, id="the input changes",
    ),
    pytest.param(
        "evaluate", _authored_rows({"one": {"patches": {"params.seed": {"value": 1}}}, "two": {"patches": {"params.seed": {"value": 2}}}}),
        _authored_rows({"one": {"patches": {"params.seed": {"value": 2}}}, "two": {"patches": {"params.seed": {"value": 1}}}}),
        id="authored rows swap values",
    ),
    pytest.param("evaluate", {"label": "Evaluate"}, {"label": "Evaluate again", "group": ["Moved"]}, id="the step is renamed"),
    pytest.param("train", {"label": "Train"}, {"label": "Train again"}, id="the Train is renamed"),
])
def test_a_plan_after_an_edit_of_a_step_is_that_of_a_compile_from_nothing(tmp_path, step, before, after):
    """Caught: a row is used again though something it reads of its step, or of the step it reads, changed."""
    from tests.support.compile_projects import branching

    folders, project = _branching_folder(tmp_path)
    for change in (before, after):
        raw = branching().model_dump(mode="json", by_alias=True, exclude_unset=True)
        raw["steps"][step] |= deepcopy(change)
        _save_steps(tmp_path / project, Project.model_validate(raw))
        plan = folders.read_plan(project, revision=folders.read(project).revision).plan
        whole = ProjectFolder(tmp_path, application_registries())
        fresh = whole.read_plan(project, revision=None).plan
        whole.close()
        assert Counter(plan.diagnostics) == Counter(fresh.diagnostics)
        assert {row.key: content_digest(row) for row in plan.rows} == {row.key: content_digest(row) for row in fresh.rows}
    folders.close()
    if step == "train" and "sweep" in after:
        places = {problem.authored_path for problem in plan.diagnostics if problem.authored_path is not None}
        assert places == {f"/sweep/axes/missing/values/{index}" for index in range(3)}


@pytest.mark.parametrize(("fixture", "sizes", "kinds"), [
    ("many_models", (1, 1, 1, 2), {"attachments", "task edits", "trial names", "trial value labels", "values place"}),
    ("analyzed_model", (1,), {"trial", "address", "analysis"}),
    ("swept_evaluate", (2, 1, 2), {
        "stacked ports", "stack port", "required port", "operation ports", "indexed output",
    }),
])
def test_rows_and_what_they_share_after_edits_of_documents_are_those_of_a_compile_from_nothing(
    tmp_path, fixture, sizes, kinds,
):
    """Caught: the key of a shared result leaves out something it was made from, such as a name, so that a row shows
    the result of an earlier revision."""
    from feedbax._recent import forget_every_recent
    from tests.support import compile_projects

    save_project(tmp_path / "edited", getattr(compile_projects, fixture)(*sizes))
    folders = ProjectFolder(tmp_path, application_registries())
    shown = set()

    def saved(reader: ProjectFolder) -> tuple[ProjectPlan, dict]:
        read = reader.read_plan("edited", revision=reader.read("edited").revision)
        return read.plan, dict(_last_compiler(reader, read.project_id).work.shared)

    saved(folders)
    plant = ("interior", "components", "plant")
    for document, path, value in (
        ("documents/point-mass", (*plant, "label"), "Hand"),
        ("documents/point-mass", ("ports", "outputs", "effector", "label"), "Hand state"),
        ("documents/point-mass", ("step_seconds",), "0.02 s"),
        ("documents/simple-reaches-task", ("variables", "start", "label"), "from"),
        ("documents/simple-reaches-task", ("signals", "goal", "label"), "aim"),
        ("documents/simple-reaches-task", ("epochs", "move", "label"), "reach"),
        ("documents/simple-reaches-task", ("validation_trials", "trial-1", "label"), "Near"),
        ("documents/simple-reaches-task", ("variables", "start", "value"), "[U(-0.4, 0.6), U(-0.3, 0.45)]"),
        ("documents/simple-reaches-objective", ("terms", "nn_output", "weight"), 2e-05),
        ("documents/shots", ("entries", "shot-1", "label"), "Second"),
        ("documents/shots", ("entries", "shot-1", "differences", "/interior/wires/target/attachments", "value", "shot",
                   "operands", "factor", "value"), 30),
        ("documents/velocity-analysis", ("operations", "align", "label"), "Align reaches"),
        ("documents/bank", ("entries", "pulse-0", "label"), "Second pulse"),
        ("steps/evaluate", ("label",), "Evaluate again"),
        ("steps/evaluate", ("sweep", "axes", "mass", "label"), "Hand mass"),
        ("steps/evaluate", ("sweep", "axes", "mass", "values"), [1.75, 1.25]),
    ):
        file = tmp_path / "edited" / f"{document}.json"
        if not file.exists():
            continue
        content = json.loads(file.read_text())
        holder = content.get("payload", content)
        for part in path[:-1]:
            holder = holder[part]
        assert holder.get(path[-1]) != value
        holder[path[-1]] = value
        with changing(file):
            file.write_text(json.dumps(content))
        plan, shared = saved(folders)
        forget_every_recent()
        whole = ProjectFolder(tmp_path, application_registries())
        fresh, made = saved(whole)
        whole.close()
        edit = document, path
        assert Counter(plan.diagnostics) == Counter(fresh.diagnostics), edit
        assert {row.key: content_digest(row) for row in plan.rows} == {
            row.key: content_digest(row) for row in fresh.rows
        }, edit
        # A key that names a value by its identity is in one of the two only. A pair holds arrays, which have no digest.
        both = {key for key in shared.keys() & made.keys() if key[0] != "pair"}
        shown.update(key[0] for key in both)
        assert {key: content_digest(shared[key].result) for key in both} == {
            key: content_digest(made[key].result) for key in both
        }, edit
    folders.close()
    assert shown >= kinds, shown


def test_a_step_compiles_again_when_the_card_that_holds_its_element_changes(tmp_path):
    """Caught: a Report keeps a figure of a card that no longer holds it, or a Problem about a card that now does,
    after an edit of a card its file does not name."""
    from tests.support.compile_projects import branching

    def saved(**cards: str) -> Project:
        """`branching()`, whose Report names `wide` for the element `profile`, with ``cards``' Analysis documents."""
        raw = branching().model_dump(mode="json", by_alias=True, exclude_unset=True)
        raw["documents"]["empty-analysis"] = {
            "label": "Empty", "schema": raw["documents"]["velocity-analysis"]["schema"],
            "payload": {"inputs": raw["documents"]["velocity-analysis"]["payload"]["inputs"]},
        }
        raw["steps"]["report"]["inputs"]["velocity_summary"]["step"] = "wide"
        for card, document in cards.items():
            raw["steps"][card] = raw["steps"]["wide"] | {"label": card, "base": {"document": document}}
        return Project.model_validate(raw)

    folders, project = ProjectFolder(tmp_path, application_registries()), "branching"
    figures = {}
    for name, cards in {
        "elsewhere": {"wide": "empty-analysis"}, "unrelated": {"wide": "empty-analysis", "more": "empty-analysis"},
        "ambiguous": {"wide": "empty-analysis", "more": "velocity-analysis"}, "here": {"more": "velocity-analysis"},
        "nowhere": {"wide": "empty-analysis", "velocity": "empty-analysis"}, "again": {"wide": "empty-analysis"},
    }.items():
        _save_steps(tmp_path / project, saved(**cards))
        with counting(Derivation(compose_step, key=lambda arguments: arguments["step"])) as counts:
            plan = folders.read_plan(project, revision=folders.read(project).revision).plan
        fresh = compile_project(saved(**cards), application_registries())
        assert {row.key for row in plan.rows} == {row.key for row in fresh.rows}
        assert set(plan.requests) == set(fresh.requests), name
        assert Counter(plan.diagnostics) == Counter(fresh.diagnostics), name
        figures[name] = {
            item.producer.step for run in plan.parts["default", "report"].runs for item in row_inputs(run) if item.producer
        }
        if name == "unrelated":
            assert dict(counts["compose_step"].inputs) == {"more": 1}
    assert figures == {
        "elsewhere": {"velocity"}, "unrelated": {"velocity"}, "ambiguous": set(), "here": {"wide"}, "nowhere": set(),
        "again": {"velocity"},
    }
    folders.close()


def test_a_session_keeps_the_work_of_the_steps_its_held_revisions_have_and_a_restored_step_reuses_it(tmp_path):
    """Caught: a backend's memory grows with each step renamed or deleted, or a step restored an edit later compiles
    from nothing."""
    from tests.support.compile_projects import branching

    folders, project = _branching_folder(tmp_path)

    def read(edited: Project):
        _save_steps(tmp_path / project, edited)
        read = folders.read(project)
        return read.project_id, folders.read_plan(project, revision=read.revision).computed

    for number in range(16):
        renamed = branching()
        renamed.steps[f"alone-{number}"] = renamed.steps.pop("alone")
        project_id, _ = read(renamed)
    held = [state.state.compiler for state in folders.plan_memo(project_id).states.values()]
    named = [
        {step for work in (compiler.work, compiler.previous) if work is not None for _, step in work.groups}
        for compiler in held
    ]
    assert len(held) == _SAVED_PLAN_CACHE_SIZE
    assert named == [branching().steps.keys() - {"alone"} | {f"alone-{number}"} for number in range(16 - len(held), 16)]

    without = branching()
    del without.steps["alone"]
    read(without)
    restored = branching()
    restored.steps["alone-15"] = restored.steps.pop("alone")
    restored.steps["wide"].label = "Wide, renamed"
    assert not read(restored)[1]["default", "alone-15"]
    folders.close()


def test_a_saved_documents_reads_do_not_grow_with_the_project_or_its_history(tmp_path, monkeypatch):
    """Caught: the parts read or edges looked up by a save's first compile and admission grow with the steps the save
    did not change, or with the revisions before it."""
    measured = {
        (steps, revisions): _saved_change(
            tmp_path / f"{steps}-{revisions}", _edited_analyses(steps, 1), revisions, _bounds,
            {("default", "report-0")}, monkeypatch, admit=True,
        )[0]
        for steps, revisions in ((10, 0), (30, 0), (10, 3))
    }
    reads = {key: counts["part_reads"] for key, counts in measured.items()}
    edges = {key: counts["edges"] for key, counts in measured.items()}
    assert max(reads.values()) <= 1.05 * min(reads.values()), reads
    assert len(set(edges.values())) == 1, edges


@pytest.mark.parametrize("steps", [10, 30])
def test_a_save_read_by_one_analyze_of_a_wide_report_compiles_that_analyze_its_reader_and_the_report(
    tmp_path, monkeypatch, steps,
):
    """Caught: a Report that reads every Analyze makes a save of one Analyze's document compile, visit or read from
    kept work the other Analyzes."""
    counts, read, _ = _saved_change(
        tmp_path, _edited_analyses(steps, 1, wide=True), 0, _bounds, {("default", "summary")}, monkeypatch,
    )
    assert set(counts["composed"]) == {"velocity-analysis-0", "report-0", "summary"}, counts["composed"]
    groups = steps // 5
    closure = {("default", "summary")} | {
        ("default", f"{kind}-{group}") for group in range(groups) for kind in ("train", "evaluate", "velocity-analysis")
    }
    # The Report's compile reads the part of each Analyze it reads; it reads no other step's.
    assert read <= closure | {("default", "report-0")}, read - closure
    assert not counts["kept"], counts["kept"]


@pytest.mark.parametrize(("steps", "rows"), [(10, 1), (10, 2), (20, 4)])
def test_a_save_applies_again_only_the_variant_rows_that_read_what_it_changed(tmp_path, monkeypatch, steps, rows):
    """Caught: a save of a document or step expands the project's variants again, or applies the patches of a row
    that read nothing the save changed."""
    project = _edited_analyses(steps, 1, variants=rows)
    unread, _, _ = _saved_change(tmp_path / "document", project.model_copy(deep=True), 0, _bounds,
                                 {("r0", "report-0")}, monkeypatch)
    assert not unread["expanded"] and not unread["rows"], (unread["expanded"], unread["rows"])

    def seed(project: Project) -> None:
        project.steps["train-0"].label = "Train 0, renamed"

    named, _, _ = _saved_change(tmp_path / "step", project, 0, seed, {("r0", "report-0")}, monkeypatch)
    assert not named["expanded"] and dict(named["rows"]) == {"r0": 1}, (named["expanded"], named["rows"])


def test_a_reader_opens_only_the_outputs_of_the_fields_it_names(inline_host, tmp_path, monkeypatch):
    """Caught: a reader of one field of an Evaluate opening the outputs of fields it does not name, so that its reads
    grow with what the Evaluate keeps."""
    from feedbax.jobs import JobService
    from feedbax.planner.project_plan import RunKey
    from tests.support.application_registry import new_application_registry_bundle
    from tests.support.host import run_rows
    from tests.support.evaluate_observations import _STATE, _output, evaluate_reader

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    registry = new_application_registry_bundle()
    jobs = JobService(inline_host, registry)
    field = "/v1/task/variable/speed-target"
    read = {}
    others = [_output("state"), _output("velocity"), _STATE]
    for name, kept in (("few", [field]), ("many", [field, *others])):
        folders = ProjectFolderService(tmp_path / name, registry)
        try:
            save_project(folders.root / name, evaluate_reader(field, kept))
            plan = folders.read_plan(name, revision=None)
            (rollout,) = run_rows(jobs, folders, plan, [RunKey("default", "rollout", "default")], name=name)
            receipt = SuccessView(ImmutableArtifactBlobProvider(plan.store_path)).read_attempt(rollout["id"]).receipt
            outputs = {item.content.sha256: item.name for item in receipt.products["states"]}
            assert set(kept) <= set(outputs.values())
            with _opened(plan.store_path, monkeypatch) as opened:
                run_rows(jobs, folders, plan, [RunKey("default", "read", "default")], name=f"{name}-read")
            read[name] = {outputs[digest] for digest in opened if digest in outputs}
        finally:
            folders.close()
    assert field in read["few"] and read["few"] == read["many"] and not read["many"] & {*others}, read


def test_a_step_with_parts_is_sent_its_new_status_when_its_last_parts_job_ends(tmp_path, monkeypatch, inline_host):
    """Caught: the window is never sent an Analyze's status after the jobs of its operations end, because a check of
    the step alone takes its operations' statuses from an earlier check; or a job's end sends a change of a step that
    neither holds nor reads its request, or more than one change of its own."""
    from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked
    from tests.support.checked_runs import requested_train_runs
    from tests.support.held_outputs import _session

    with _session(tmp_path, inline_host, monkeypatch, producer_kept=True) as session:
        client = session.client
        opened = client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()
        project, revision = opened["project_id"], opened["revision"]
        assert client.get("/api/jobs", params={"project": project}).status_code == 200
        requested_train_runs(client, project, revision)
        wait_until(lambda: _drained(client))
        sent: list[tuple[str, str | None]] = []
        held: dict[str, str] = {}
        """Each step's status of its own run, which an event leaves out when it has not changed."""
        with subscribed_steps(client.app.state.project_folders.step_events, [project]) as events:

            def received() -> list[tuple[str, str | None]]:
                """Each step's status of its own run in the checks sent since the last clear, in order."""
                for event in events():
                    assert not isinstance(event, StudioPlanCheckFailed), event
                    if isinstance(event, StudioPlanStepChecked):
                        step = event.step.step_id
                        held.update((step, row.status) for row in event.runs.window_map.rows if row.key.step == step)
                        sent.append((step, held.get(step)))
                return sent

            def analyze() -> str | None:
                return next((status for step, status in reversed(received()) if step == "analyze"), None)

            jobs = session.submit("first")
            parts = [request for request in jobs if request.startswith("analyze:")]
            assert len(parts) == 2 and {job["state"] for job in jobs.values()} == {"succeeded"}
            wait_until(lambda: analyze() == "succeeded" and _drained(client))
            sent.clear()
            _host_event(client, project, parts[-1], "terminal")
            wait_until(lambda: received() and _drained(client))
            assert received() == [("analyze", "succeeded")], sent


def test_asking_whether_runs_are_long_reads_each_other_run_of_their_step_once(tmp_path, monkeypatch, budget_bundle, inline_host):
    """Caught: deciding whether the runs about to start are long reads what a step's runs took once for each of them, or
    reads other steps' results or earlier attempts; or reads any for rows that do not start; or a submission reads the
    home's settings more than once, or not at all."""
    from feedbax.desktop import preferences
    from feedbax.host import HostClient
    from feedbax.jobs import JobService
    from feedbax.validity import project_admission
    from tests.support.commands import backend, command
    from tests.support.asking_makes_current import saved_calibrations
    from tests.support.train_dataset_inputs import run_budgets

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    elapsed = project_admission.elapsed
    read: Counter[str] = Counter()
    settings = preferences.read_private_json
    settings_read: list[Path] = []

    def counted_settings(path, **kwargs):
        settings_read.append(path)
        return settings(path, **kwargs)

    def counted(receipt, view, **kwargs):
        if not kwargs:
            read[receipt.request.id] += 1
        return elapsed(receipt, view, **kwargs)

    class Admitted(Exception):
        pass

    def admitted(*_, **__):
        raise Admitted

    def reads(name: str, *, classes: int, others: int = 0, earlier: int = 0) -> tuple[Counter[str], set[str]]:
        folders, review = saved_calibrations(budget_bundle, tmp_path / name, classes=classes, others=others)
        rows = [row.key for row in review.plan.rows if row.key.step == "calibration"]
        made = [f"calibration:{key.row}" for key in rows[2:]] + [f"other-{index}" for index in range(others)]
        for again in (False, *[True] * earlier):
            run_budgets(inline_host, folders, review, *made, again=again)
        home = tmp_path / name / "studio.json"

        def ask(*runs: str) -> Counter[str]:
            read.clear()
            settings_read.clear()
            with backend(folders.root, host=HostClient(inline_host.root, interpreter=None), settings=home) as state:
                with monkeypatch.context() as patch, pytest.raises(Admitted):
                    patch.setattr(project_admission, "elapsed", counted)
                    patch.setattr(preferences, "read_private_json", counted_settings)
                    patch.setattr(JobService, "_admit", admitted)
                    command(state, "run", folders.root / "budgets", *runs)
            assert settings_read == [home], name
            return Counter(read)

        assert not ask(*[f"calibration:{key.row}" for key in rows[2:]]), "current rows"
        return ask("campaign"), {
            node.request_id for key, node in review.plan.elements.items() if key.run in rows[2:]
        }

    for name, sizes in {
        "first": {"classes": 4}, "asked": {"classes": 6}, "project": {"classes": 4, "others": 3},
        "history": {"classes": 4, "earlier": 2},
    }.items():
        counts, made = reads(name, **sizes)
        assert counts == Counter(made) and len(made) == sizes["classes"] - 2, (name, counts)


def test_printing_a_refusal_names_its_runs_from_the_plan_and_compiles_nothing(first_compile):
    """Caught: naming the runs a refusal names lowers or compiles a step again, or names a run the plan no longer has by
    its request digest."""
    from feedbax.bin.project_plan import run_namer
    from feedbax.contracts.model_origin import ModelProductKey
    from feedbax.contracts.refusal import LongReason, Place, RunsUnconfirmed
    from feedbax.planner.project_plan import compile_project
    from tests.support.compile_projects import listed_subjects

    for rows in (1, 4):
        first_compile()
        plan = compile_project(listed_subjects(rows), application_registries())
        gone = ModelProductKey(variant="default", step="ensemble", row="seed==" + "0" * 64)
        runs = (*(ModelProductKey(variant=run.key.variant, step=run.key.step, row=run.key.row) for run in plan.runs), gone)
        refusal = RunsUnconfirmed(runs=runs, reasons=(LongReason(cause="train"),) * len(runs), at=Place(path="/runs"))
        with _compiled() as work, counting(*_MODEL_WORK, _STEP_COMPILES) as counts:
            line = refusal.line(run_namer(plan))
        assert dict(work) == {} and not any(count.calls for count in counts.derivations.values()), (work, counts)
        assert line.splitlines()[-1] == "  ensemble: a Train", line



_MODEL_SERVICE_READS = {
    "model-fields": ("op/readModelFields", "train-1", lambda run: {
        "run": run, "document": "point-mass", "owner": {"composites": [], "element": {"kind": "graph"}},
    }),
    "evaluated-model-fields": ("op/readModelFields", "evaluate-1", lambda run: {
        "run": run, "document": "point-mass", "owner": {"composites": [], "element": {"kind": "graph"}},
        "evaluate_scope": {"kind": "step"},
    }),
    "model-projection": ("op/readModelProjection", "train-1", lambda run: {
        "run": run, "document": "point-mass", "rows": [run["row"]],
    }),
    "analyze": ("op/readAnalyzeAuthoring", "velocity-analysis-1", lambda run: {"key": run}),
    "model-export": ("loaded-models/export", "train-1", lambda run: {"key": run, "job_id": "absent", "completed_updates": 1}),
}
"""Each read of the Model and Analyze services: its route, the step it shows, and its body for a run of that step."""

_SHOWN_CLOSURE = {
    "train-1": {"train-1"},
    "evaluate-1": {"train-1", "evaluate-1"},
    "velocity-analysis-1": {"train-1", "evaluate-1", "velocity-analysis-1"},
}
"""The steps each shown step reads, in the swept project, and itself."""

_WARM_MODEL_BUILDS = {"evaluated-model-fields": 4, "model-projection": 2}
"""Stored Models a repeated read still builds: the projection's reply states its Model in stored form, once made and
once checked as the reply; an Evaluate's Model is read again by `evaluate_sources`, which design C's C2a holds."""


def _model_service_work(root: Path, steps: int, read: str, monkeypatch) -> tuple[Counter[str], Counter[str]]:
    """The steps composed by the first ``read`` in a new backend over the swept project of ``steps`` steps, with nothing
    compiled in the background, and the steps composed and the stored Models built and lowered by a repeat."""
    from feedbax.planner.compile_session import CompileSession
    from tests.support.populated_project import swept_project

    path, step, body = _MODEL_SERVICE_READS[read]
    project = swept_project(steps, 3)
    # The row's key, from a copy of the project whose compile shares nothing with the backend's.
    save_project(root / "keys" / NAME, project)
    keys = ProjectFolder(root / "keys", application_registries())
    row = next(iter(keys.read_plan(NAME, revision=None, steps={("default", step)}).plan.parts["default", step].rows))
    keys.close()
    save_project(root / "shown" / NAME, project)
    session = CompileSession.__init__
    monkeypatch.setattr(
        CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}),
    )
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(root / "home"))
    built = "feedbax.contracts.stored_model:StoredModelDocument._physical_interface"
    lowered = "feedbax.contracts.stored_model:StoredModelDocument.lower"
    work = []
    with TestClient(create_app(projects_dir=root / "shown", automatic_run="off")) as client:
        revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
        asked = {"revision": revision} | body({"variant": "default", "step": step, "row": row.key.row})
        for _ in range(2):
            composed: Counter[str] = Counter()
            with _compiled(composed), counting(built, lowered) as models:
                response = client.post(f"{URL}/{path}", json=asked)
            assert response.status_code == (422 if read == "model-export" else 200), response.text
            work.append(composed + Counter({
                "built": models["StoredModelDocument._physical_interface"].calls,
                "lowered": models["StoredModelDocument.lower"].calls,
            }))
    cold, warm = work
    return Counter({name: count for name, count in cold.items() if name not in {"built", "lowered"}}), warm


@pytest.mark.parametrize("read", _MODEL_SERVICE_READS)
def test_a_model_or_analyze_read_compiles_only_the_steps_it_shows_and_a_repeat_compiles_and_lowers_nothing(
    read, tmp_path, monkeypatch,
):
    """Caught: a read of a run's Model fields, Model projection, Analyze authoring or Model export waits for the
    project's other steps to compile, or a repeat composes a step, validates a stored Model again or lowers one. Varies
    the rest of the project (110 and 330 steps)."""
    shown = _SHOWN_CLOSURE[_MODEL_SERVICE_READS[read][1]]
    for steps in (110, 330):
        cold, warm = _model_service_work(tmp_path / str(steps), steps, read, monkeypatch)
        assert cold.keys() <= shown, (steps, cold)
        assert warm == Counter({"built": _WARM_MODEL_BUILDS.get(read, 0)}) - Counter(), (steps, warm)



def _trial_service_reads(root: Path, steps: int, monkeypatch) -> list[tuple[str, Counter, Counter]]:
    """Each read of the trial services on the swept project of ``steps`` steps, with the steps the revision's compile
    session compiled for it on its first call and on a second: a Train's and an Evaluate's trial authoring, a document
    choice, an Evaluate's Model and the Model a selection of Train runs edits. Each reads its own group's steps."""
    from feedbax.planner.compile_session import CompileSession
    from feedbax.web.services.trial_scope import row_model
    from tests.support.populated_project import swept_project

    save_project(root / NAME, swept_project(steps, 3))
    probe = ProjectFolder(root, application_registries())
    evaluates = {
        group: probe.read_plan(NAME, revision=probe.read(NAME).revision, steps={("default", f"evaluate-{group}")})
        .plan.parts["default", f"evaluate-{group}"].rows[0].key.row
        for group in (1, 2)
    }
    probe.close()
    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    by_step = Derivation("feedbax.planner.compile_session:CompileSession._step", key=lambda arguments: arguments["at"][1])

    def run(step: str, row: str) -> dict:
        return {"variant": "default", "step": step, "row": row}

    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
        folders = client.app.state.project_folders

        def post(path: str, body: dict) -> Callable[[], object]:
            def call() -> object:
                reply = client.post(f"{URL}/{path}", json={"revision": revision} | body)
                assert reply.status_code == 200, reply.text
                return reply.json()
            return call

        reads = {
            "train trials": post("op/readTrialAuthoring", {"run": run("train-0", "rate=r1")}),
            "evaluate trials": post("op/readTrialAuthoring", {"run": run("evaluate-1", evaluates[1])}),
            "evaluate model": post("op/readEvaluateModel", {
                "run": run("evaluate-2", evaluates[2]), "scope": {"kind": "rows", "rows": [evaluates[2]]},
            }),
            "document choice": post("op/chooseDocument", {
                "run": run("train-3", "rate=v1"), "role": "task", "document": "simple-reaches-task",
            }),
            "row model": lambda: row_model(folders, NAME, folders.read(NAME, revision=revision).project, SimpleNamespace(
                revision=revision, step="train-4", rows=["rate=r1"], axes=None, document="point-mass",
            )),
        }
        counted = []
        for name, read in reads.items():
            with counting(by_step) as cold:
                read()
            with counting(by_step) as warm:
                read()
            counted.append((name, cold["CompileSession._step"].inputs, warm["CompileSession._step"].inputs))
    return counted


@pytest.mark.parametrize("steps", (110, 330))
def test_a_trial_service_read_compiles_the_steps_it_returns_once_and_nothing_when_warm(steps, tmp_path, monkeypatch):
    """Caught: a trial authoring read, a document choice, an Evaluate's Model or a selection's Model waits for the
    project's other steps, or compiles again a step it already read."""
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    returned = {
        "train trials": {"train-0"}, "evaluate trials": {"train-1", "evaluate-1"},
        "evaluate model": {"train-2", "evaluate-2"}, "document choice": {"train-3"}, "row model": {"train-4"},
    }
    for name, cold, warm in _trial_service_reads(tmp_path, steps, monkeypatch):
        assert cold.keys() <= returned[name] and set(cold.values()) <= {1}, (name, cold)
        assert not warm, (name, warm)


_SERVICE_SIZES = (110, 330)
"""The project sizes, in steps, at which an authoring read is counted: a read that waits for the rest of the project
compiles three times as many steps at the larger."""


@pytest.fixture(scope="module")
def _swept_folders(tmp_path_factory) -> dict[int, Path]:
    """The swept project at each of `_SERVICE_SIZES`, saved once; every read is answered from a new home."""
    from tests.support.populated_project import swept_project

    folders = {}
    for steps in _SERVICE_SIZES:
        root = tmp_path_factory.mktemp(f"swept-{steps}")
        save_project(root / NAME, swept_project(steps, 3))
        folders[steps] = root
    return folders


def _first_row(root: Path, step: str) -> dict:
    """A run of ``step``, read by a folder of its own, which shares no compile with the Studio counted."""
    folders = ProjectFolder(root, application_registries())
    plan = folders.read_plan(NAME, revision=folders.read(NAME).revision, steps={("default", step)}).plan
    folders.close()
    return {"variant": "default", "step": step, "row": plan.parts[("default", step)].rows[0].key.row}


def _service_reads(root: Path) -> dict[str, tuple[str, dict, int, frozenset[str]]]:
    """Each authoring read of the services that name their steps: its route, its body, the status it answers and the
    steps it returns and reads. A saved result's read reads its run's plan before it asks the Host, which is absent."""
    train, evaluate = _first_row(root, "train-0"), _first_row(root, "evaluate-0")
    job = "0" * 32
    return {
        "run-rule": ("op/checkRunRule", {"variant": "default", "step": "train-0", "rule": "first 1"}, 200,
                     frozenset({"train-0"})),
        "duplicate-run": ("op/prepareSetEdit", {"command": {"kind": "duplicate_run", "run": train, "rows": []}}, 200,
                          frozenset({"train-0"})),
        "evaluate-replay": ("evaluate-replay", {"key": evaluate, "job_id": job, "show": {"kind": "trials"}}, 503,
                            frozenset({"train-0", "evaluate-0"})),
        "evaluate-objective": ("evaluate-objective", {"key": evaluate, "job_id": job}, 503,
                               frozenset({"train-0", "evaluate-0"})),
    }


@pytest.mark.parametrize("read", ("run-rule", "duplicate-run", "evaluate-replay", "evaluate-objective"))
def test_an_authoring_read_compiles_the_steps_it_returns_cold_and_none_warm_at_either_size(
    read, _swept_folders, tmp_path, monkeypatch,
):
    """Caught: an authoring service reads the plan with no steps, so a cold read waits for every step of the project
    and its count grows with the rest of the project."""
    from feedbax.planner.compile_session import CompileSession

    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    by_step = Derivation("feedbax.planner.compile_session:CompileSession._step", key=lambda arguments: arguments["at"])
    compiled = {}
    for steps, root in _swept_folders.items():
        route, body, status, returned = _service_reads(root)[read]
        monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / f"home-{steps}"))
        with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
            revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
            counts = []
            for _ in ("cold", "warm"):
                with counting(by_step) as work:
                    answer = client.post(f"{URL}/{route}", json=body | {"revision": revision})
                assert answer.status_code == status, answer.text
                counts.append(dict(work["CompileSession._step"].inputs))
        cold, warm = counts
        assert {step for _, step in cold} <= returned and set(cold.values()) <= {1}, (steps, cold)
        assert not warm, (steps, warm)
        compiled[steps] = cold
    assert len(set(map(len, compiled.values()))) == 1, compiled


_MASS = "/interior/components/plant/fields/mass"
_SET_WORK = (
    "feedbax.web.services.set_view:_entry", "feedbax.contracts.member_family:_expand_selection",
    "feedbax.contracts.stored_model:StoredModelDocument.lower", "feedbax.web.services.set_view:_changes",
    "feedbax.web.services.set_view:entries_between_runs",
)


def _set_folder(root: Path, steps: int, entries: int, members: int = 0) -> Path:
    """The swept project of ``steps`` steps with the Set `many`, which no step reads: ``entries`` entries that each
    change the Model the Train steps read, and a family of ``members`` members when it is given."""
    from tests.support.populated_project import swept_project

    raw = swept_project(steps, 3).model_dump(mode="json", by_alias=True, exclude_unset=True)
    listed = {f"e{index}": {
        "label": f"Entry {index}", "differences": {_MASS: {"value": 1 + index / 1000}},
        "task_variables": {"gain": {"label": "Gain", "type": {"base": "real"}, "value": str(index)}},
    } for index in range(entries)}
    if members:
        listed["family"] = {
            "label": "Family", "over": {"k": f"0..{members - 1}"}, "differences": {_MASS: {"value": 2.0}},
            "task_variables": {"gain": {"label": "Gain", "type": {"base": "real"}, "value": "k"}},
        }
    raw["documents"]["many"] = {"schema": "feedbax.set_document.v2", "label": "Many", "payload": {"entries": listed}}
    save_project(root / NAME, Project.model_validate(raw))
    return root


@contextmanager
def _set_studio(root: Path, monkeypatch) -> Iterator[TestClient]:
    """A new backend over ``root``, with nothing kept from an earlier one and nothing compiled in the background."""
    from feedbax._recent import forget_every_recent
    from feedbax.planner.compile_session import CompileSession

    forget_every_recent()
    session = CompileSession.__init__
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(root / "home"))
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        yield client


def _set_post(client: TestClient, operation: str, body: dict) -> tuple[dict, dict[str, int]]:
    """``operation``'s answer for the current revision, and the Set work it did."""
    revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
    with counting(*_SET_WORK) as counts:
        reply = client.post(f"{URL}/op/{operation}", json={"revision": revision} | body)
    assert reply.status_code == 200, reply.text
    named = (name.split(":")[1] for name in _SET_WORK)
    return reply.json(), {name.rsplit(".", 1)[-1]: counts[name].calls for name in named}


def _set_edit(client: TestClient, command: dict) -> tuple[list[dict], dict[str, int]]:
    """Prepare ``command`` on the Set `many` and save it as Studio does; its files and the Set work it did."""
    edit, work = _set_post(client, "prepareSetEdit", {"command": {"step": "train-0", "set": "many"} | command})
    assert not edit.get("store_choices"), edit
    revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
    written = client.patch(URL, json={"revision": revision, "created": edit.get("created", []), "files": edit["files"]})
    assert written.status_code == 200, written.text
    return edit["files"], work


@pytest.mark.parametrize(("shown", "entries", "steps", "saves"), [
    (8, 100, 10, 1), (32, 100, 10, 1), (8, 1000, 10, 1), (8, 100, 40, 1), (8, 100, 10, 20),
])
def test_a_set_view_builds_the_entries_it_shows_and_a_repeat_lowers_nothing(shown, entries, steps, saves, tmp_path, monkeypatch):
    """Caught: opening a Set builds, or lowers a Model for, every entry, binds a family's members, or works out which
    entries fit in trials; or a second view of the same entries lowers again. Varies the entries shown, the Set's size,
    the rest of the project and the Set's history separately: the work follows the entries shown alone."""
    with _set_studio(_set_folder(tmp_path, steps, entries), monkeypatch) as client:
        for number in range(saves):
            _set_edit(client, {"kind": "rename_set_entry", "entry": "e1", "label": f"Earlier {number}"})
        asked = {"step": "train-0", "set": "many", "entries": {"first": 40, "count": shown}}
        view, cold = _set_post(client, "readSetView", asked)
        again, warm = _set_post(client, "readSetView", asked)
    assert view == again and view["count"] == entries
    assert [entry["ordinal"] for entry in view["models"][0]["entries"]] == list(range(40, 40 + shown))
    assert cold["_entry"] == warm["_entry"] == shown, cold
    assert cold["_expand_selection"] == cold["entries_between_runs"] == 0, cold
    assert cold["lower"] <= 1 + shown and cold["_changes"] <= shown, cold
    assert warm["lower"] == warm["_changes"] == 0, warm


def test_an_entry_edit_writes_a_patch_of_that_entry_whatever_the_sets_size(tmp_path, monkeypatch):
    """Caught: an edit of one entry rewrites the whole Set, so its patch grows with the entries it does not touch, or
    builds the view of entries."""
    written = {}
    for entries in (100, 400):
        with _set_studio(_set_folder(tmp_path / str(entries), 10, entries), monkeypatch) as client:
            files, work = _set_edit(client, {"kind": "rename_set_entry", "entry": "e7", "label": "Renamed"})
            assert work["_entry"] == 0, work
            assert client.post(URL + "/op/readProject", json={}).json()["project"]["documents"]["many"]["payload"]["entries"]["e7"]["label"] == "Renamed"
        written[entries] = len(json.dumps(files))
    assert written[100] == written[400], written


def test_the_count_of_entries_that_fit_in_trials_follows_the_entries_and_is_kept(tmp_path, monkeypatch):
    """Caught: the count of entries a step's trials can use grows with the rest of the project or with a family's
    members, is worked out again for a second read or after a save that leaves the Set and the Models as they were."""
    asked = {"step": "train-0", "set": "many"}
    work = {}
    for steps, entries, members in ((110, 16, 64), (330, 16, 64), (110, 16, 640), (110, 48, 64)):
        root = _set_folder(tmp_path / f"{steps}-{entries}-{members}", steps, entries, members)
        with _set_studio(root, monkeypatch) as client:
            fit, cold = _set_post(client, "readSetTrialFit", asked)
            assert fit == {"entries": entries + 1, "fitting": 0}, fit
            _, warm = _set_post(client, "readSetTrialFit", asked)
            saved = client.patch(URL, json=_relabelled(client.post(URL + "/op/readProject", json={}).json()["revision"], ["rates"], "Saved")
                                 .model_dump(mode="json", exclude_unset=True))
            assert saved.status_code == 200, saved.text
            _, after = _set_post(client, "readSetTrialFit", asked)
        assert cold["_expand_selection"] == 0 and cold["_entry"] == 0, cold
        assert warm["_changes"] == warm["lower"] == after["_changes"] == after["lower"] == 0, (warm, after)
        work[steps, entries, members] = cold["_changes"]
    assert work[110, 16, 64] == work[330, 16, 64] == work[110, 16, 640] == 17, work
    assert work[110, 48, 64] == 49, work



def _solo_set_project(steps: int) -> Project:
    """`swept_project(steps, 3)` with `train-0` swept by a Set of its own, `rates-solo`, which no other step reads."""
    from tests.support.populated_project import swept_project

    raw = swept_project(steps, 3).model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["rates-solo"] = deepcopy(raw["documents"]["rates"]) | {"label": "Rates solo"}
    raw["steps"]["train-0"]["sweep"] = {"axes": {"rate": {"set": "rates-solo"}}}
    return Project.model_validate(raw)


_EDITS = ("train field", "set entry rename", "checkpoint rule")
"""The edits whose preparation is counted: each asks which runs each place it could be stored reaches."""


def _edit_preparation(root: Path, steps: int, saves: int, monkeypatch) -> dict[str, dict[str, object]]:
    """What preparing each of `_EDITS` costs on the project of ``steps`` steps after ``saves`` saved edits of a step
    it does not read, once the window has read every step: the steps compiled, the rows compared, the document
    lookups and the whole-project validations."""
    from feedbax.planner.compile_session import CompileSession

    session = CompileSession.__init__
    monkeypatch.setattr(
        CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}),
    )
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(root / "home"))
    save_project(root / "projects" / NAME, _solo_set_project(steps))
    compiled = Derivation(
        "feedbax.planner.project_plan:_Compiler.compile_step", key=lambda arguments: arguments["name"],
    )
    validated = Derivation(BaseModel.model_validate, key=lambda arguments: arguments["cls"].__name__)
    compared = "feedbax.planner.reach:row_signature"
    looked_up = "feedbax.contracts.project_resolution:_Documents.payload"
    counts = {}
    with TestClient(create_app(projects_dir=root / "projects", automatic_run="off")) as client:
        revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
        for edit in range(saves):
            revision = _edited(client, revision, "report-1", edit)
        whole_train_runs(client, NAME, revision)
        plan = client.app.state.project_folders.read_plan(NAME, revision=revision).plan
        train, evaluate = (
            {"variant": "default", "step": step, "row": plan.parts["default", step].rows[0].key.row}
            for step in ("train-0", "evaluate-0")
        )
        bodies = {
            "train field": ("op/readTrainFields", {
                "step": "train-0", "run": train, "field": "/seed", "edit": {"kind": "text", "text": "7"},
            }),
            "set entry rename": ("op/prepareSetEdit", {"command": {
                "kind": "rename_set_entry", "step": "train-0", "set": "rates-solo", "entry": "r1", "label": "Renamed",
            }}),
            "checkpoint rule": ("op/prepareCheckpointRuleEdit", {"run": evaluate, "edit": {
                "kind": "set", "scope": {"kind": "rows", "rows": [evaluate["row"]]}, "rule": "last",
            }}),
        }
        for name in _EDITS:
            route, body = bodies[name]
            with counting(compiled, validated, compared, looked_up) as work:
                reply = client.post(f"{URL}/{route}", json=body | {"revision": revision})
            assert reply.status_code == 200, reply.text
            counts[name] = {
                "compiled": dict(work["_Compiler.compile_step"].inputs),
                "compared": work["row_signature"].calls,
                "looked up": work["_Documents.payload"].calls,
                "projects validated": work["BaseModel.model_validate"].inputs["Project"],
            }
    return counts


def test_preparing_an_edit_compiles_and_compares_only_the_steps_that_read_it_whatever_the_rest_and_history(
    tmp_path, monkeypatch,
):
    """Caught: preparing a Train field edit, a Set entry rename or a checkpoint rule compiles, compares or looks up
    more as the project grows (110 and 330 steps) or as earlier saves accumulate (none and three), or validates the
    whole project: the edit's reach is read from every step's plan, or the edited project is validated whole."""
    small = _edit_preparation(tmp_path / "small", 110, 0, monkeypatch)
    assert _edit_preparation(tmp_path / "large", 330, 0, monkeypatch) == small
    assert _edit_preparation(tmp_path / "saved", 110, 3, monkeypatch) == small
    for name, work in small.items():
        assert not work["projects validated"], (name, work)
        assert set(work["compiled"]) <= {"train-0", "evaluate-0", "velocity-analysis-0", "wide-analysis-0"}, (
            name, work,
        )
