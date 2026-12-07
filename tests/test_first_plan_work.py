"""The work of compiling a project for the first time, and what its parts can share without changing a value."""

from collections import Counter
from importlib import metadata
from pathlib import Path

import jax
import numpy as np
import pytest
from jax._src import core

from feedbax.application.composition import load_application
from feedbax.compiler.model_document import ResolvedModelInterface
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts import _request_codec, request_identity
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.project import Project
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.execution import trial_resolution
from feedbax.execution.trial_resolution import TrialPair, TrialPairs
from feedbax.expression_builtins import register_builtins
from feedbax.planner import project_plan
from feedbax.planner.project_plan import PlannedRun, compile_project
from feedbax.tasks import document
from feedbax.tasks.document import DocumentTask, compile_task
from feedbax.tasks.registry import PythonTaskRegistry
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project
from tests.support.populated_project import SMALL, populated_project


pytestmark = pytest.mark.usefixtures("first_compile")
"""Each check here is of a first compile, so none starts with what an earlier test in its process paired."""


@pytest.fixture
def functions():
    registry = FunctionRegistry()
    register_builtins(registry)
    registry.seal()
    return registry


def test_a_first_compile_uses_jax_only_to_evaluate_each_distinct_constant_once(monkeypatch):
    """A compile that dispatches for shapes or repeats a constant makes the first plan of a new process slow."""
    dispatched, evaluated = Counter(), Counter()
    evaluating = False
    process, evaluate = core.EvalTrace.process_primitive, document._evaluate_constant

    def observed(self, primitive, args, params, /):
        if not evaluating:
            dispatched[primitive.name] += 1
        return process(self, primitive, args, params)

    def evaluate_once(code):
        nonlocal evaluating
        evaluated[code.checked.tree.model_dump_json(), code.checked.root.type.model_dump_json()] += 1
        evaluating = True
        try:
            return evaluate(code)
        finally:
            evaluating = False

    project = populated_project(SMALL)
    # Studio loads the registries, whose templates JAX computes, before it plans.
    components = load_application().bundle.components
    monkeypatch.setattr(core.EvalTrace, "process_primitive", observed)
    monkeypatch.setattr(document, "_evaluate_constant", evaluate_once)
    # A jitted operation that has already run does not reach the trace, so each runs as its primitives.
    with jax.disable_jit():
        plan = compile_project(project, components=components)
    assert not plan.diagnostics
    assert not dispatched
    assert evaluated and set(evaluated.values()) == {1}


def test_a_compile_pairs_each_model_and_task_once(monkeypatch, first_compile):
    """Evaluates that share a Model and a Task should not each pay to pair them."""
    paired = Counter()
    pair = trial_resolution.pair_trial_source

    def counted(model, task, *args, **kwargs):
        paired["pairs"] += 1
        return pair(model, task, *args, **kwargs)

    monkeypatch.setattr(trial_resolution, "pair_trial_source", counted)
    counts = []
    for steps in (SMALL, 2 * SMALL):
        paired.clear()
        first_compile()
        assert not compile_project(populated_project(steps)).diagnostics
        counts.append(paired["pairs"])
    assert counts[0] == counts[1] > 0


def test_a_later_compile_repeats_no_pairing_preparation_or_absent_projection_of_an_earlier_one(monkeypatch):
    """Studio replans after every edit and each job compiles its project; pairing again is most of a compile's cost,
    and projecting the request codec's absent values again builds a Pydantic validator for each."""
    counts = Counter()
    pair, prepare = trial_resolution.pair_trial_source, project_plan._Compiler._prepare_train_trial
    project_absent = _request_codec._project_absent

    def projected(*args, **kwargs):
        counts["projected"] += 1
        return project_absent(*args, **kwargs)

    def paired(*args, **kwargs):
        counts["paired"] += 1
        return pair(*args, **kwargs)

    def prepared(*args, **kwargs):
        counts["prepared"] += 1
        return prepare(*args, **kwargs)

    monkeypatch.setattr(trial_resolution, "pair_trial_source", paired)
    monkeypatch.setattr(project_plan._Compiler, "_prepare_train_trial", prepared)
    monkeypatch.setattr(_request_codec, "_project_absent", projected)
    project = populated_project(SMALL)
    first = compile_project(project)
    assert counts["paired"] and counts["prepared"]
    counts.clear()
    again = compile_project(project)
    assert not counts
    assert again.requests == first.requests
    with jax.enable_x64(True):
        compile_project(project)
    assert counts["paired"] and counts["prepared"]


def test_a_compile_decodes_no_request(monkeypatch):
    """Reading a Train or an Evaluate that the compile just encoded should not verify it as a stored request."""
    trained = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    trained["steps"]["evaluate"] = managed_evaluation_step("train")
    monkeypatch.setattr(
        request_identity, "decode_request", lambda *args: pytest.fail("The compile decoded a request."),
    )
    for project in (Project.model_validate(trained), populated_project(SMALL)):
        plan = compile_project(project)
        assert not plan.diagnostics
        assert any(isinstance(run, PlannedRun) and run.kind == "evaluate" for run in plan.runs)


def test_compiling_an_unchanged_project_again_resolves_no_path_and_scans_no_distribution(monkeypatch):
    """Every Studio replan and every job compiles; each repeat of these reads the disk for nothing."""
    project = populated_project(SMALL)
    assert not compile_project(project).diagnostics
    counts = Counter()
    resolve, entry_points = Path.resolve, metadata.entry_points

    def resolving(self, *args, **kwargs):
        counts["resolved"] += 1
        return resolve(self, *args, **kwargs)

    def scanning(*args, **kwargs):
        counts["scanned"] += 1
        return entry_points(*args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolving)
    monkeypatch.setattr(metadata, "entry_points", scanning)
    assert not compile_project(project).diagnostics
    assert not counts


def _task(variable_type, value):
    return StoredTaskDocument.model_validate({
        "id": "constants", "fixed_steps": 2, "signals": {},
        "variables": {"x": {"label": "X", "type": variable_type, "value": value}},
        "epochs": {"move": {"label": "Move", "end": {"kind": "rest"}}},
        "validation_trials": {"only": {"label": "Only", "variables": {"x": value}}},
    }).lower()


def test_a_shared_constant_keeps_the_type_and_period_it_is_written_for(functions):
    """The same text means another value for another type or Model period, so it must not take the first one's."""
    constants = {}

    def column(variable_type, value, period):
        task = compile_task(
            _task(variable_type, value), functions, model=ResolvedModelInterface(period, (), (), (), ()),
            constants=constants,
        )
        assert isinstance(task, DocumentTask), task
        return task.validation_rows.variables["x"]

    assert column({"base": "integer"}, "1", 0.01).dtype == np.int32
    assert column({"base": "real"}, "1", 0.01).dtype == np.float32
    time = {"base": "real", "dimensions": {"time": 1}}
    np.testing.assert_allclose(column(time, "2 st", 0.01), [0.02])
    np.testing.assert_allclose(column(time, "2 st", 0.02), [0.04])


def test_a_caller_cannot_change_what_the_next_caller_of_a_pair_receives(functions):
    """One Evaluate that edits its graph or its validation values must not edit another's."""
    source = managed_train_project()
    documents = source.steps["train"].base.inline["trial_documents"]
    components = ComponentRegistry()
    model = StoredModelDocument.model_validate(source.documents[documents["model"]["document"]].payload).lower(components)
    task = StoredTaskDocument.model_validate(source.documents[documents["task"]["document"]].payload).lower()
    pairs = TrialPairs()

    def pair():
        paired = pairs.pair(model, task, components, functions, python_tasks=PythonTaskRegistry())
        assert isinstance(paired, TrialPair), paired
        return paired

    nodes = set(pair().lowered.graph.nodes)
    for _ in range(2):
        paired = pair()
        assert set(paired.lowered.graph.nodes) == nodes
        assert paired.prototypes and paired.lowered.origins and paired.task.validation_rows.variables
        for column in paired.task.validation_rows.variables.values():
            with pytest.raises(ValueError, match="read-only"):
                column[...] = 0
        paired.lowered.graph.nodes.clear()
        paired.prototypes.clear()
        paired.lowered.origins.clear()
        paired.task.validation_rows.variables.clear()
