"""An Evaluate of a synthesized controller that names a Model rolls out in that Model."""

from copy import deepcopy

import numpy as np
import pytest

from feedbax.contracts.project import Project
from feedbax.examples import load_shipped_projects
from feedbax.jobs import JobService
from feedbax.planner.project_plan import RunKey
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.host import ended, token
from tests.support.saved_project import save_project


def _port(component, port):
    return {"owner": "component", "component": component, "port": port}


def _leaf(type_, fields=None):
    return {"kind": "leaf", "label": type_, "type": type_} | ({"fields": fields} if fields else {})


_MASK = {
    "/interior/components/channels": {"value": _leaf("feedbax.Constant", {"value": [0.0, 0.0]})},
    "/interior/components/mask": {"value": _leaf("feedbax.Multiply")},
    "/interior/wires/push/target": {"value": _port("mask", "in_0")},
    "/interior/wires/unpushed": {"value": {"source": _port("channels", "output"), "target": _port("mask", "in_1")}},
    "/interior/wires/masked-push": {"value": {"source": _port("mask", "output"), "target": _port("force", "in_1")}},
}


def _project() -> Project:
    """One controller, with every gain zero, made in a Model whose force reaches the plant and in one, based on it,
    that multiplies the force by zero; each is evaluated in the first Model on a Task that pushes."""
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    documents = raw["documents"]
    model = documents["point-mass-controller"]["payload"]
    model["ports"]["inputs"]["push"] = {"label": "Push", "type": {"shape": [2]}}
    interior = model["interior"]
    interior["components"]["force"] = _leaf("feedbax.Sum")
    drive = next(wire for wire in interior["wires"].values() if wire["target"] == _port("plant", "force"))
    drive["target"] = _port("force", "in_0")
    interior["wires"]["push"] = {"source": {"owner": "inputs", "port": "push"}, "target": _port("force", "in_1")}
    interior["wires"]["apply-force"] = {"source": _port("force", "output"), "target": _port("plant", "force")}
    documents["masked"] = {
        "schema": documents["point-mass-controller"]["schema"], "label": "Masked",
        "base": {"document": "point-mass-controller"}, "differences": _MASK,
    }
    documents["controller-reaches-task"]["payload"]["signals"]["push"] = {
        "label": "Push", "type": {"base": "real", "shape": [2]},
        "cells": {"reach": {"first_epoch": "reach", "last_epoch": "reach", "value": "[1, 0]"}},
    }
    synthesize = raw["steps"]["synthesize-controller"]
    synthesize["base"]["inline"]["method"] = "feedbax.constant_parameters"
    synthesize["base"]["inline"]["input_bindings"] = {"push": "push"}
    evaluate = raw["steps"]["controller-reaches"]
    steps = {}
    for name, document in (("open", "point-mass-controller"), ("masked", "masked")):
        steps[f"synthesize-{name}"] = producer = deepcopy(synthesize)
        producer["base"]["inline"]["model"] = {"document": document}
        steps[f"evaluate-{name}"] = reader = deepcopy(evaluate)
        reader["inputs"] = {"subject": {"step": f"synthesize-{name}"}}
        reader["base"]["inline"]["trial_documents"] = {"model": {"document": "point-mass-controller"}}
    raw["steps"] = steps
    return Project.model_validate(raw)


def test_an_evaluate_in_an_unmasked_model_feels_the_push_its_controllers_producer_masked(inline_host, tmp_path):
    """Caught: an Evaluate that names a Model which passes a disturbance is rolled out with its producer's mask still
    in place, and succeeds with a controller that never moved.
    The controller's command is zero, so the last of 60 samples, after 59 steps of 1 N on 1 kg for 0.01 s, is 0.59 m/s."""
    registry = application_registries()
    folders = ProjectFolderService(tmp_path / "projects", registry)
    save_project(folders.root / "masked-producer", _project())
    plan = folders.read_plan("masked-producer", revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    jobs = JobService(inline_host, registry)
    speeds = {}
    for name in ("open", "masked"):
        for kind in ("synthesize", "evaluate"):
            key = RunKey("default", f"{kind}-{name}", "default")
            (admitted,) = jobs.admit_plan(folders, plan, run_keys=(key,), token=token(key.step)).items
            assert admitted.disposition == "admitted", admitted
            job = ended(inline_host, admitted.job_id)
            assert job["state"] == "succeeded", job["outcome"]
        with jobs.read_evaluation_result(store=plan.store_path, job_id=admitted.job_id).open() as dataset:
            speeds[name] = float(np.sqrt(dataset.data("objective/terms/terminal_velocity").item()))
    assert speeds == pytest.approx({"open": 0.59, "masked": 0.59}, rel=1e-3)


def test_an_evaluate_rolls_out_the_plant_of_the_model_it_names(inline_host, tmp_path):
    """Caught: a component that holds no learned value restored with its producer's configuration.
    The producer's plant is twice as heavy as the named Model's, which is the 0.59 m/s case above."""
    registry = application_registries()
    folders = ProjectFolderService(tmp_path / "projects", registry)
    raw = _project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["masked"]["differences"] = {
        "/interior/components/plant/fields": {"value": {"B": [[0.0, 0.0], [0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]}},
    }
    raw["steps"] = {name: raw["steps"][name] for name in ("synthesize-masked", "evaluate-masked")}
    save_project(folders.root / "heavy-producer", Project.model_validate(raw))
    plan = folders.read_plan("heavy-producer", revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    jobs = JobService(inline_host, registry)
    for step in raw["steps"]:
        (admitted,) = jobs.admit_plan(
            folders, plan, run_keys=(RunKey("default", step, "default"),), token=token(step),
        ).items
        assert admitted.disposition == "admitted", admitted
        job = ended(inline_host, admitted.job_id)
        assert job["state"] == "succeeded", job["outcome"]
    with jobs.read_evaluation_result(store=plan.store_path, job_id=admitted.job_id).open() as dataset:
        speed = float(np.sqrt(dataset.data("objective/terms/terminal_velocity").item()))
    assert speed == pytest.approx(0.59, rel=1e-3)
