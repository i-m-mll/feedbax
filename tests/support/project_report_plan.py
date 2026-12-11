"""Builders shared by the tests of project report plan."""

import json
from pathlib import Path

from feedbax.contracts.project import Project, RootDocument, Step
from feedbax.planner.project_plan import RunKey, compile_project
from tests.support.project_analyze_plan import _project
from tests.support.application_registry import application_registries

FIXTURES = Path(__file__).resolve().parents[2] / "web/e2e/studio/fixtures"


_REPORT = RunKey("default", "report", "default")


def report_project() -> Project:
    project = _project()
    project.documents["velocity-report"] = RootDocument.model_validate(
        {
            "label": "Velocity report",
            "schema": "feedbax.report_document.v1",
            "payload": json.loads((FIXTURES / "velocity-summary.report.json").read_bytes()),
        }
    )
    project.steps["report"] = Step.model_validate_json(
        (FIXTURES / "velocity-report-step.json").read_bytes()
    )
    return project


def _compile(project, operations, memo=None):
    return compile_project(project, application_registries(operations=operations), source_runs=(_REPORT,), memo=memo)
