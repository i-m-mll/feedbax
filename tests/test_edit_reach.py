"""The steps an edit compiles, read from the documents, cover every step whose compile reads what it changes."""

import pytest

from feedbax.contracts.project import Project, RootDocument, Step
from feedbax.planner.project_plan import EVERY, compile_project
from feedbax.planner.reach import naming_steps
from tests.support.application_registry import application_registries
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.harness_fixtures import DOCUMENT_FIXTURES, STEP_FIXTURES
from tests.support.populated_project import SMALL, populated_project, swept_project
from tests.support.python_task import reaching_python_task  # noqa: F401


def _harness() -> Project:
    """Every harness fixture in one project: each document kind, and an inline step of each kind."""
    return Project(
        documents={
            f"fixture-{index}": RootDocument(schema=schema, label=f"Fixture {index}", payload=payload)
            for index, (schema, payload) in enumerate(DOCUMENT_FIXTURES.items())
        },
        steps={
            kind: Step.model_validate({"kind": kind, "label": kind.title(), "base": {"inline": payload}})
            for kind, payload in STEP_FIXTURES.items()
        },
    )


@pytest.mark.usefixtures("reaching_python_task")
@pytest.mark.parametrize("project", [
    pytest.param(_harness, id="harness"),
    pytest.param(lambda: populated_project(SMALL), id="populated"),
    pytest.param(lambda: swept_project(10, 3), id="swept"),
    pytest.param(lambda: Project.model_validate(document_project(authored_documents(), evaluation=True)), id="pair"),
])
def test_every_document_a_step_s_compile_reads_names_that_step(project):
    """Caught: an edit of a document compiles only the steps that name it, and misses a step whose compile reads it
    without naming it, so the store choice and the reach of the edit leave that step's runs out."""
    plan = compile_project(project(), application_registries())
    unnamed = [
        (variant, step, document)
        for (variant, step), part in plan.parts.items() for kind, document in part.reads.authored if kind == "document"
        if document == EVERY or step not in naming_steps(plan.variant_projects[variant], {("document", document)})
    ]
    assert plan.parts and not unnamed, unnamed
