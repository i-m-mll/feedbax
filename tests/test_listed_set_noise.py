"""Listed Set outcomes compare interventions applied to the same random trial."""

import numpy as np

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.contracts.project import Project
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.contracts.stored_members import scoped_set_member_id
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
from feedbax.jobs import JobService
from feedbax.planner.project_plan import RunKey
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project


def _project(*, sampling="listed", random=True):
    real = {"base": "real"}
    drive = {"owner": "inputs", "port": "drive"}
    result = {"owner": "outputs", "port": "result"}

    def port(component, name):
        return {"owner": "component", "component": component, "port": name}

    def channel(label, **fields):
        return {"kind": "leaf", "label": label, "type": "feedbax.Channel", "fields": {"delay": 0, **fields}}

    model = {
        "step_seconds": "0.01 s",
        "ports": {
            "inputs": {"drive": {"label": "Drive", "type": real}},
            "outputs": {"result": {"label": "Result", "type": real}},
        },
        "interior": {
            "components": {
                "noise": channel("Actuator noise", noise_std=0.25, add_noise=random),
                "result": channel("Applied output", noise_model="none"),
            },
            "wires": {
                "drive": {"source": drive, "target": port("noise", "input")},
                "effect": {"source": port("noise", "output"), "target": port("result", "input")},
                "readout": {"source": port("result", "output"), "target": result},
            },
        },
    }
    task = {
        "id": "task",
        "fixed_steps": 3,
        "variables": {
            "draw": {"label": "Draw", "type": {"base": "integer"}, "value": 0},
            "jitter": {"label": "Jitter", "type": real, "value": "N(0, 1)" if random else 0},
        },
        "epochs": {"move": {"label": "Move", "end": {"kind": "length", "length": "3 st"}}},
        "signals": {"drive": {"label": "Drive", "type": real, "cells": {
            "move": {"first_epoch": "move", "last_epoch": "move", "value": "jitter"},
        }}},
        "validation_trials": {"rep": {"label": "Replicate", "over": {"sample": "0..2"}, "variables": {"draw": "sample"}}},
    }
    entries = {
        "nominal": {"label": "Nominal"},
        "plus": {"label": "Plus", "differences": {
            "/interior/wires/effect/attachments": {"value": {
                "pulse": {"kind": "intervention", "operation": "add", "operands": {
                    "value": {"kind": "value", "value": 2.0},
                }},
            }},
        }},
    }
    if random:
        entries["plus"]["task_variables"] = {"amp": {"label": "Amplitude", "type": real, "value": "N(0, 1)"}}
    evaluate = {
        "kind": "evaluate", "label": "Pulse",
        "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
            "seed": 17, "trial_set": {"kind": "every_condition"},
        }}},
        "inputs": {
            "subject": {"kind": "initial_model", "source": {"document": "model"}},
            "task": {"kind": "task", "source": {"document": "task"}},
        },
    }
    if sampling is not None:
        evaluate["set_fields"] = {"pulse": {"axis": {"set": "bank"}, "sampling": {"kind": sampling}}}
    return Project.model_validate({
        "documents": {
            "model": {"schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "label": "Model", "payload": model},
            "task": {"schema": STORED_TASK_DOCUMENT_SCHEMA_ID, "label": "Task", "payload": task},
            "bank": {"schema": SET_DOCUMENT_SCHEMA_ID, "label": "Pulse bank", "payload": {"entries": entries}},
        },
        "steps": {"rollout": evaluate},
    })


def _run(jobs, host, folders, project_id, authored):
    _save_project(folders, project_id, authored)
    plan = folders.read_plan(project_id, revision=None)
    key = RunKey("default", "rollout", "default")
    row = plan.plan.row(key)
    assert row.admission_problem is None, row.problems
    (admitted,) = jobs.admit_plan(folders, plan, run_keys=(key,), token=token(project_id)).items
    assert admitted.disposition == "admitted", admitted
    job = wait_until(lambda: job_row(host, admitted.job_id, "succeeded") or job_row(host, admitted.job_id, "failed"))
    assert job["state"] == "succeeded", job["outcome"]
    with jobs.read_evaluation_result(store=plan.store_path, job_id=admitted.job_id).open_states() as states:
        arrays = {name: np.asarray(states.data(name)).copy()
                  for name in states.descriptor.coords.keys() | states.descriptor.variables.keys()}
    return plan.plan.requests[row.request_id], arrays


def test_listed_evaluate_reuses_member_noise_but_not_entry_draws(host, tmp_path):
    """Unpaired noise would contaminate the observed effect of a constant intervention."""
    registry = new_application_registry_bundle()
    folders = ProjectFolderService(
        tmp_path, components=registry.components, functions=registry.expression_functions,
    )
    jobs = JobService(host, registry)
    project = _project()
    _, data = _run(jobs, host, folders, "first", project)
    _, repeated = _run(jobs, host, folders, "second", project)
    assert data.keys() == repeated.keys()
    for name in data:
        np.testing.assert_array_equal(data[name], repeated[name], err_msg=name)

    trials = data["trial"].tolist()
    pairs = [(trials.index(id), trials.index(id.removesuffix("nominal") + "plus"))
             for id in trials if id.endswith("--pulse=nominal")]
    assert len(pairs) == 3
    nominal, plus = zip(*pairs, strict=True)
    noise = data["/v1/model/state/noise/noise"][0]
    output = data["/v1/model/state/result/output"][0]
    jitter = data["/v1/task/variable/jitter"][0]
    amplitude = data["/v1/task/variable/" + scoped_set_member_id("pulse", "plus", "amp")][0]
    np.testing.assert_array_equal(noise[list(nominal)], noise[list(plus)])
    assert not np.array_equal(noise[nominal[0]], noise[nominal[1]])
    np.testing.assert_array_equal(jitter[list(nominal)], jitter[list(plus)])
    assert np.all(amplitude[list(nominal)] != amplitude[list(plus)])
    np.testing.assert_array_equal(output[list(plus), 1:], output[list(nominal), 1:] + 2)
