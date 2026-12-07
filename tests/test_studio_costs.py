"""What Studio's requests cost, counted on one project at two sizes, so a cost that grows with the project fails.

A count does not depend on the machine's load. Wall time is checked in `tests/test_studio_budgets.py`.
"""

import builtins
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
import pytest

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.effective_success import INDEX_REF, decode_success_index
from feedbax.contracts.expression_check import CHECKED
from feedbax.contracts.expression_text import _parsed_stored_text, parse_stored_expression
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.contracts.project_resolution import StepTemplate, compose_step
from feedbax.contracts.request_identity import encode_request
from feedbax.execution.trial_resolution import PAIRS
from feedbax.expression_compile import COMPILED
from feedbax.home import WEB_DATA_VARIABLE
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.planner.compile_counts import Derivation, counting
from feedbax.planner.project_analyze import lower_analyze
from feedbax.planner.project_plan import compile_project
from feedbax.project_folder import ProjectFolder
from feedbax.web.app import create_app
from tests.support.compile_projects import shared_rows
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project
from tests.support.populated_project import NAME, SMALL, saved_project

_URL = f"/api/projects/{NAME}"
LARGE = 2 * SMALL
"""The larger size compared: a cost that grows with the project doubles between the two."""


@contextmanager
def _studio(root: Path, steps: int) -> Iterator[tuple[TestClient, Path, str]]:
    """A Studio with a new home, and a new copy of the project, with the copy's Store and revision."""
    saved_project(steps, root / NAME)
    with pytest.MonkeyPatch.context() as patch, TemporaryDirectory(dir=root.parent) as home:
        patch.setenv(WEB_DATA_VARIABLE, str(Path(home)))
        with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
            opened = client.get(_URL)
            assert opened.status_code == 200, opened.text
            yield client, root / NAME / "results", opened.json()["revision"]


@pytest.fixture(autouse=True)
def _absent_host(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))


def _plan(client: TestClient, revision: str) -> dict:
    response = client.get(f"{_URL}/train-runs", params={"revision": revision, "window_map": True})
    assert response.status_code == 200, response.text
    return response.json()["window_map"]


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


@contextmanager
def _opened(store: Path, monkeypatch) -> Iterator[Counter[str]]:
    """Count the opens of each of the Store's objects while the block runs, by the object's digest.

    An open counts by the file it opened, whatever name or reader it was opened through.
    """
    objects = {}
    for path in (store / "artifacts" / "sha256").glob("*/*"):
        state = path.stat()
        objects[state.st_dev, state.st_ino] = path.name
    assert objects
    opened: Counter[str] = Counter()

    def record(descriptor: int) -> None:
        state = os.fstat(descriptor)
        if (digest := objects.get((state.st_dev, state.st_ino))) is not None:
            opened[digest] += 1

    def counting(original: Callable, descriptor: Callable[..., int]):
        @wraps(original)
        def counted(*args, **kwargs):
            result = original(*args, **kwargs)
            record(descriptor(result))
            return result
        return counted

    with monkeypatch.context() as patch:
        stream = counting(io.open, lambda file: file.fileno())
        patch.setattr(os, "open", counting(os.open, lambda file: file))
        patch.setattr(io, "open", stream)
        patch.setattr(builtins, "open", stream)
        yield opened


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
    with _studio(tmp_path, steps) as (client, store, revision):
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
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project=NAME, store="results"),
    ).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    with TestClient(create_app(projects_dir=root.parent, automatic_run="off")) as client:
        revision = client.get(_URL).json()["revision"]
        first = _plan(client, revision)
        assert len(first["evaluations"]) == 4
        assert ("refused", "/evaluation_type") in {(problem["step"], problem["path"]) for problem in first["problems"]}
        with _compiled() as work:
            assert _plan(client, revision) == first
    assert dict(work) == {}


_STEP_READS = {
    "train-form": ("authoring/train/train-0", "train-0", 1),
    "task": ("authoring/trials", "train-0", 1),
    "conditions": ("authoring/trials", "evaluate-0", 1),
    "analysis": ("authoring/analyze", "wide-analysis-0", 3),
}
"""Each read's route, its step, and the number of requests that step makes."""


@pytest.mark.parametrize("read", _STEP_READS)
def test_the_first_read_of_a_step_compiles_at_most_that_step_at_either_size(read, tmp_path, monkeypatch):
    """Caught: selecting a step waits for the project's other steps to be compiled again."""
    path, step, requests = _STEP_READS[read]
    resolves = 2 if read == "train-form" else 1  # The form resolves its own step besides its run.
    composed, calls = {SMALL: Counter(), LARGE: Counter()}, {}
    for steps in (SMALL, LARGE):
        with _studio(tmp_path / str(steps), steps) as (client, _, revision):
            _plan(client, revision)
            with _compiled(composed[steps]) as work:
                response = client.post(f"{_URL}/{path}", json={
                    "revision": revision, ("key" if path.endswith("analyze") else "run"): _row(step),
                })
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
    with _studio(tmp_path, SMALL) as (client, _, revision):
        _plan(client, revision)
        reads.clear()
        response = client.post(f"{_URL}/authoring/train/train-0/fields", json={
            "revision": revision, "run": _row("train-0"), "field": "/seed", "edit": {"kind": "text", "text": "7"},
        })
    assert response.status_code == 200 and response.json()["files"], response.text
    assert len(reads) == 1


def test_the_first_figure_read_opens_only_that_figures_result_at_either_size(tmp_path, monkeypatch):
    """Caught: a figure waits for every saved result of the project to be read."""
    others, opens = {}, {}
    for steps in (SMALL, LARGE):
        with _studio(tmp_path / f"shown-{steps}", steps) as (client, _, revision):
            window = _plan(client, revision)
            _saved_results(window, steps)
            (url,) = {
                request["result"]["products"]["figure"]
                for element in window["analysis_elements"]
                if element["kind"] == "render" and element["key"]["step"] == "velocity-analysis-0"
                for request in element["requests"]
            }
        job = url.split("/")[-3]

        with _studio(tmp_path / f"read-{steps}", steps) as (client, store, _):
            attempts = decode_success_index(ImmutableArtifactBlobProvider(store).read_ref(INDEX_REF)).attempts
            receipts = {ref.sha256 for ref in attempts.values()}
            assert len(receipts) == 7 * (steps // 5)
            with _opened(store, monkeypatch) as opened:
                # A copy has an id of its own, and the name that both copies have also selects it.
                response = client.get(f"{_URL}/light-results/{url.split('/light-results/')[1]}")
            assert response.status_code == 200 and response.json()["data"], response.text
        own = attempts[job].sha256
        assert own in opened
        others[steps], opens[steps] = len(opened.keys() & receipts - {own}), opened.total()
    assert others == {SMALL: 0, LARGE: 0} and opens[SMALL] == opens[LARGE], (others, opens)


_MODEL_WORK = (
    "feedbax.component_registry.registry:ComponentRegistry.resolve_component_spec",
    "feedbax.compiler.model_document:_lower_model_document",
    "feedbax.compiler.resolution:_Completion.__init__",
    "feedbax.contracts.stored_model:StoredModelDocument.lower",
)


def _model_work(first_compile, entries: int, rows: int) -> dict[str, int]:
    from feedbax.planner.project_plan import compile_project
    from tests.support.compile_projects import set_entries

    project = set_entries(entries, rows)
    first_compile()
    with counting(*_MODEL_WORK) as counts:
        plan = compile_project(project)
    assert not plan.diagnostics, plan.diagnostics
    return {name.rsplit(".", 1)[-1]: count.calls for name, count in counts.derivations.items()}


def test_an_evaluates_set_entries_and_rows_share_the_model_they_change(first_compile):
    """Rows resolve their shared Model once; an entry adds the resolution of its own components, and no row or entry
    resolves the whole Model again."""
    _model_work(first_compile, 1, 1)
    two, four, eight = (_model_work(first_compile, entries, 1) for entries in (2, 4, 8))
    assert _model_work(first_compile, 2, 4) == two
    assert four["_lower_model_document"] == eight["_lower_model_document"] == two["_lower_model_document"]
    assert four["__init__"] == eight["__init__"] == two["__init__"]
    each = (four["resolve_component_spec"] - two["resolve_component_spec"]) / 2
    assert eight["resolve_component_spec"] - four["resolve_component_spec"] == 4 * each, (two, four, eight)


_EXPRESSION_WORK = (
    "feedbax.contracts.expression_text:_parsed_stored_text",
    "feedbax.contracts.expression_check:_check",
    "feedbax.expression_compile:_compile_expression",
)


def test_a_compile_parses_checks_and_compiles_each_expression_once_whatever_its_rows():
    """Caught: rows that share a Task and Objective parse, check or compile the same expression again, or a parse is
    copied for each use."""
    compile_project(shared_rows(1))
    work = {}
    for rows in (2, 5):
        _parsed_stored_text.cache_clear()
        CHECKED.clear()
        COMPILED.clear()
        PAIRS.clear()
        with counting(*_EXPRESSION_WORK) as counts:
            compile_project(shared_rows(rows))
        work[rows] = {name: count.calls for name, count in counts.derivations.items()}
    assert work[2] == work[5] and all(work[2].values()), work
    assert parse_stored_expression("a + 1").value is parse_stored_expression("a + 1").value
