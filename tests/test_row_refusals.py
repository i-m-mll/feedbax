"""A Problem that keeps a row from running arrives under its own code, from the Plan and from `feedbax plan --json`."""

import json
from copy import deepcopy

from feedbax.contracts.project import Project
from feedbax.contracts.refusal import Refusal, declared_refusals
from feedbax.planner.project_plan import compile_project
from feedbax.web.services.project_plan import row_problems
from tests.support.application_registry import application_registries
from tests.support.commands import command
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.saved_project import save_project


def _project() -> dict:
    """A Train whose Objective reads a signal its Model does not make, and an Evaluate whose Objective names a
    document the project does not hold."""
    raw = document_project(authored_documents(), evaluation=True)
    unread = deepcopy(raw["documents"]["objective"])
    unread["payload"]["terms"]["effort"]["measure"] = "sqnorm(outputs.missing_signal)"
    raw["documents"]["unread"] = unread
    raw["steps"]["unread"] = deepcopy(raw["steps"]["train"])
    raw["steps"]["unread"]["base"]["inline"]["trial_documents"]["objective"] = {"document": "unread"}
    raw["steps"]["baseline"]["base"]["inline"]["trial_documents"] = {"objective": {"document": "absent"}}
    return raw


def test_a_rows_problem_keeps_its_own_code_and_place_in_the_plan_and_on_the_command_line(tmp_path, backend_at):
    """Caught: every Problem of a row arrived as `cannot_run` with its sentence in `detail`, so a reader could not
    tell an expression that names nothing in scope from a document that is missing."""
    plan = compile_project(Project.model_validate(_project()), application_registries())
    (expression,) = [problem for problem in row_problems(plan) if problem.at.step == "unread"]
    assert expression.code == "expression_unknown_name"
    assert (expression.at.path, expression.at.part.document) == (
        "/trial_documents/objective/terms/effort/measure/args/0", "unread",
    )

    save_project(tmp_path / "broken", Project.model_validate(_project()))
    code, _, err = command(backend_at(tmp_path), "plan", tmp_path / "broken", "--json")
    assert code == 2, err
    lines = [json.loads(line) for line in err.splitlines()]
    printed = [declared_refusals()[line["code"]].model_validate(line) for line in lines]
    assert all(isinstance(problem, Refusal) for problem in printed)
    codes = {(problem.at.step, problem.code) for problem in printed}
    assert ("unread", "expression_unknown_name") in codes
    assert ("baseline", "missing_document") in codes
    assert not any(problem.code == "cannot_run" for problem in printed), lines


def test_feedbax_run_prints_the_refusal_of_a_rejected_row_at_an_analyze_place() -> None:
    """Caught: `feedbax run` raising `TypeError` instead of printing why a row was rejected, because the refusal held
    an Analyze place and could not be a dict key."""
    from io import StringIO

    from feedbax.bin.project_commands import CommandOutput
    from feedbax.bin.run import _rejections
    from feedbax.contracts.jobs import StudioJobSubmission, StudioSubmissionItem
    from feedbax.contracts.refusal import NoSpace, Place
    from feedbax.contracts.studio_place import StudioAnalysisPlace

    refusal = NoSpace(
        kept=1, store=0, held=0, host=0, failed=0,
        at=Place(step="analyze", part=StudioAnalysisPlace(part="analysis", element="align", name="Align")),
    )
    items = [StudioSubmissionItem(run_key=key, disposition="rejected", reason=refusal) for key in ("a", "b")]
    stderr = StringIO()
    _rejections(
        StudioJobSubmission(id="s", token="t", project_id="p", items=items),
        CommandOutput("run", json=False, stdout=StringIO(), stderr=stderr),
    )
    assert stderr.getvalue().count(refusal.line()) == 1, stderr.getvalue()
