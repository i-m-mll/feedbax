"""Builders shared by the tests of train dataset inputs."""

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import compile_project
from tests.support.commands import command_on
from tests.support.host import wait_until

CALIBRATIONS = {"low": 0.5, "high": 2.0, "side": 3.0}


ARMS = {"a-low": "low", "b-low": "low", "a-high": "high", "b-side": "side"}


def budget_project(*, bound: bool = True, arms: dict[str, str] = ARMS) -> dict:
    """Three calibrations of one budget operation, and a Train whose arms each read one of them."""
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    train = raw["steps"]["simple-reaches"]
    raw["documents"]["budget-analysis"] = {"label": "Budget", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": {"source": {"kind": "dataset"}},
        "operations": {"crossing": {
            "label": "Crossing", "operation": "budget_input.budget", "params": {"scale": 1.0},
            "inputs": {"source": {"input": "source"}},
        }},
    }}
    raw["steps"] = {"source": {"label": "Source", "kind": "synthesize", "base": {"inline": {
        "model": {"document": "point-mass"}, "task": {"document": "simple-reaches-task"},
        "objective": {"document": "simple-reaches-objective"}, "method": "budget_input.with_diagnostic",
    }}}}
    calibrations = {name: CALIBRATIONS[name] for name in dict.fromkeys(arms.values())}
    for name, scale in calibrations.items():
        raw["steps"][f"calibration-{name}"] = {
            "label": f"Calibration {name}", "kind": "analyze", "base": {"document": "budget-analysis"},
            "inputs": {"source": {"step": "source", "product": "diagnostic"}},
            "deltas": [{"layer_id": "scale", "patches": [
                {"path": "operations.crossing.params.scale", "value": scale},
            ]}],
        }
    train["base"]["inline"]["method"] = "budget_input.budgeted"
    if bound:
        train["inputs"] = {"budget": [
            {"step": f"calibration-{name}", "element": "crossing", "product": "budget"} for name in calibrations
        ]}
    train["sweep"] = {
        "axes": {"calibration": {"input": "budget"}, "arm": {"values": {arm: {"label": arm} for arm in arms}}},
        "combination": {"manual": [
            {"calibration": f"calibration-{calibration}/default", "arm": arm} for arm, calibration in arms.items()
        ]},
    }
    raw["steps"]["campaign"] = train
    return raw


def swept_budget_project(arms: dict[str, str]) -> dict:
    """``budget_project`` with its calibrations written as one step with a ``class`` axis, one value for each
    calibration ``arms`` reads."""
    raw = budget_project(arms=arms)
    calibrations = dict.fromkeys(arms.values())
    for name in calibrations:
        del raw["steps"][f"calibration-{name}"]
    raw["steps"]["calibration"] = {
        "label": "Calibration", "kind": "analyze", "base": {"document": "budget-analysis"},
        "inputs": {"source": {"step": "source", "product": "diagnostic"}},
        "sweep": {"axes": {"class": {"label": "Class", "values": {
            name: {"patches": {"operations.crossing.params.scale": {"value": CALIBRATIONS[name]}}}
            for name in calibrations
        }}}},
    }
    campaign = raw["steps"]["campaign"]
    campaign["inputs"] = {"budget": {"step": "calibration", "element": "crossing", "product": "budget"}}
    campaign["sweep"]["combination"] = {"manual": [
        {"calibration": f"class={calibration}", "arm": arm} for arm, calibration in arms.items()
    ]}
    return raw


def compile_budget(bundle, raw):
    return compile_project(Project.model_validate(raw), bundle)


def run_budgets(host, folders, review, *steps: str, again: bool = False) -> list[dict]:
    """`feedbax run` of the saved project's `steps`, `--again` when ``again``, and the jobs it started once all have
    ended."""
    before = {job["id"] for job in host.jobs(project=review.project_id)}
    flags = ("--start-long", *(("--again",) if again else ()))
    assert command_on(host, folders.root, "run", folders.root / "budgets", *steps, *flags)[0] == 0
    return wait_until(lambda: (
        jobs if (jobs := [job for job in host.jobs(project=review.project_id) if job["id"] not in before])
        and all(job["outcome"] for job in jobs) else None
    ))


_ARMS = {"a-low": "low", "a-high": "high"}
