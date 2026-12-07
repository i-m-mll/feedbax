"""Listed Set outcomes compare interventions applied to the same random trial."""

import numpy as np
import pytest

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.compiler.model_signals import boundary_signal_port
from feedbax.contracts.jobs import ReplayTrial
from feedbax.contracts.rollout import CannotRun
from feedbax.contracts.semantic_values import semantic_key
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


@pytest.fixture
def host(inline_host):
    return inline_host


_RESULT = semantic_key("model", "output", (), boundary_signal_port((), "outputs", "result").to_text())


def _project(*, sampling="listed", random=True, retention=None):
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
        } | ({} if retention is None else {"retention": retention})}},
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
    result = jobs.read_evaluation_result(store=plan.store_path, job_id=admitted.job_id)
    with result.open_states() as states:
        fields = states.descriptor.coords | states.descriptor.variables
        arrays = {name: np.asarray(states.data(name)).copy() for name in fields}
        per_step = {name for name, field in states.descriptor.variables.items() if {"transition", "state_time"} & set(field.dims)}
    return result, arrays, per_step


def test_listed_evaluate_reuses_member_noise_but_not_entry_draws(host, tmp_path):
    """Unpaired noise would contaminate the observed effect of a constant intervention."""
    registry = new_application_registry_bundle()
    folders = ProjectFolderService(
        tmp_path, components=registry.components, functions=registry.expression_functions,
    )
    jobs = JobService(host, registry)
    project = _project()
    full, data, per_step = _run(jobs, host, folders, "first", project)
    kept = ["/v1/model/state/noise/noise", _RESULT]
    result, narrowed, _ = _run(jobs, host, folders, "second", _project(retention=kept))
    assert narrowed.keys() == (data.keys() - per_step) | set(kept)
    for name in narrowed.keys() - {_RESULT}:
        np.testing.assert_array_equal(narrowed[name], data[name], err_msg=name)
    np.testing.assert_allclose(narrowed[_RESULT], data["/v1/model/state/result/output"][..., 1:])
    trial = ReplayTrial(kind="trial", id=data["trial"][0])
    assert full.replay(trial).position is None
    with pytest.raises(CannotRun) as refused:
        result.replay(trial)
    assert refused.value.path == "/params/retention"

    trials = data["trial"].tolist()
    pairs = [(trials.index(id), trials.index(id.removesuffix("nominal") + "plus"))
             for id in trials if id.endswith("--pulse=nominal")]
    assert len(pairs) == 3
    nominal, plus = zip(*pairs, strict=True)
    noise = narrowed["/v1/model/state/noise/noise"][0]
    output = data["/v1/model/state/result/output"][0]
    jitter = data["/v1/task/variable/jitter"][0]
    amplitude = data["/v1/task/variable/" + scoped_set_member_id("pulse", "plus", "amp")][0]
    np.testing.assert_array_equal(noise[list(nominal)], noise[list(plus)])
    assert not np.array_equal(noise[nominal[0]], noise[nominal[1]])
    np.testing.assert_array_equal(jitter[list(nominal)], jitter[list(plus)])
    assert np.all(amplitude[list(nominal)] != amplitude[list(plus)])
    np.testing.assert_array_equal(output[list(plus), 1:], output[list(nominal), 1:] + 2)
