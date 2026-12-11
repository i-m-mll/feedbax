"""Builders shared by the tests of project analyze plan."""

import json
from pathlib import Path

from tests.support.application_registry import new_application_registry_bundle
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.figure_document import STORED_FIGURE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project import Project, RootDocument, Step
from feedbax.contracts.project_sweep import model_field_path
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project

FIXTURES = Path(__file__).resolve().parents[2] / "web/e2e/studio/fixtures"


def _project() -> Project:
    project = managed_train_project()
    project.steps["baseline"] = Step.model_validate(managed_evaluation_step("train") | {"label": "Baseline"})
    project.documents["velocity-analysis"] = RootDocument.model_validate(
        {
            "label": "Velocity analysis",
            "schema": ANALYSIS_SCHEMA,
            "payload": json.loads((FIXTURES / "velocity-analysis.json").read_bytes()) | {
                "inputs": {"states": {"kind": "dataset"}},
            },
        }
    )
    project.documents["velocity-figure"] = RootDocument.model_validate(
        {
            "label": "Velocity figure",
            "schema": STORED_FIGURE_DOCUMENT_SCHEMA_ID,
            "payload": {
                "data": ["summary"],
                "theme": "plotly_white",
                "layout": {"velocity": {"row": 1, "col": 1}},
                "layers": {"bounds": {
                    "mark": "band",
                    "role": "summary",
                    "panel": "velocity",
                    "select": {"checkpoint": {"index": 0}},
                    "group": ["condition"],
                    "encode": {"x": "state_time", "y": "mean", "lower": "lower", "upper": "upper"},
                }},
            },
        }
    )
    project.steps["analyze"] = Step.model_validate(
        {
            "label": "Analyze",
            "kind": "analyze",
            "base": {"document": "velocity-analysis"},
            "inputs": {"states": {"step": "baseline"}},
        }
    )
    return project


def _conditions() -> Step:
    mass = model_field_path(ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
    }))
    return Step.model_validate(managed_evaluation_step("train") | {"sweep": {"axes": {"mass": {"values": {
        name: {"value": value, "patches": {mass: {"value": value}}}
        for name, value in (("nominal", 1), ("heavy", 2))
    }}}}})


def _operations():
    bundle = new_application_registry_bundle()
    bundle.seal()
    return bundle.operations
