"""A Train step binds an upstream Analyze product its training method declares, as a Synthesize step does."""

from pathlib import Path
import sys

from feedbax.cli import main
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_metrics import read_final_train_metrics
from feedbax.host.client import HostClient
from feedbax.jobs import JobService
from feedbax.validity.project_admission import current_input_differences
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import PlannedRun, RunKey, compile_project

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


def compile_budget(bundle, raw):
    return compile_project(
        Project.model_validate(raw), components=bundle.components, functions=bundle.expression_functions,
        python_tasks=bundle.python_tasks, operations=bundle.operations, synthesis_methods=bundle.synthesis_methods,
        training_methods=bundle.training_methods,
    )


def _calibration_of(plan, run):
    """The calibration step whose product a planned Train run's request reads as its budget."""
    decoded = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
    (member,) = decoded.inputs["budget"]
    return next(
        element.key.run.step for element in plan.elements.values()
        if element.request_id == member.reference.request_id
    )


def test_each_arm_reads_the_calibration_its_pair_names_whatever_the_list_order(budget_bundle):
    raw = budget_project()
    plan = compile_budget(budget_bundle, raw)
    assert not [problem for problem in plan.diagnostics if problem.step == "campaign"], plan.diagnostics
    runs = {run.key.row: run for run in plan.runs if run.key.step == "campaign"}
    read = {run.coordinates["arm"].value_id: _calibration_of(plan, run) for run in runs.values()}
    assert read == {arm: f"calibration-{calibration}" for arm, calibration in ARMS.items()}

    raw["steps"]["campaign"]["inputs"]["budget"].reverse()
    reordered = compile_budget(budget_bundle, raw)
    assert {
        run.coordinates["arm"].value_id: _calibration_of(reordered, run)
        for run in reordered.runs if run.key.step == "campaign"
    } == read


def test_an_unbound_declared_input_is_one_problem_on_the_step(budget_bundle):
    plan = compile_budget(budget_bundle, budget_project(bound=False))
    problems = [problem for problem in plan.diagnostics if problem.step == "campaign"]
    assert [problem.path for problem in problems] == ["inputs.budget"], problems
    assert not [run for run in plan.runs if run.key.step == "campaign"]


def test_each_train_run_waits_for_and_trains_with_its_own_calibration(
    request, budget_bundle, tmp_path, monkeypatch,
):
    host = request.getfixturevalue("private_host")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    folders = ProjectFolderService(
        projects, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods,
    )
    arms = {"a-low": "low", "a-high": "high"}
    _save_project(folders, "budgets", Project.model_validate(budget_project(arms=arms)))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics

    assert main(["run", str(projects / "budgets")]) == 0
    jobs = wait_until(lambda: (
        jobs if (jobs := host.jobs(project=review.project_id)) and all(job["outcome"] for job in jobs) else None
    ))
    assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
    store = ImmutableArtifactBlobProvider(projects / "budgets" / "results")
    view = SuccessView(store)
    read = {}
    for job in jobs:
        if not job["request"].startswith("train:"):
            continue
        receipt = view.read_success(ContentObjectRef.model_validate(job["outcome"]["store_success"])).receipt
        (bound,) = receipt.inputs["budget"]
        producer = view.read_receipt(bound.selection.receipt)
        assert producer.attempt in {edge["job_id"] for edge in job["edges"]}
        (run,) = [run for run in review.plan.runs if run.request_id == job["request"]]
        read[run.coordinates["arm"].value_id] = (
            read_final_train_metrics(store, receipt, job["request"])("budget"),
            next(element.key.run.step for element in review.plan.elements.values()
                 if element.request_id == producer.request.id),
        )
    assert {arm: step for arm, (_, step) in read.items()} == {arm: f"calibration-{name}" for arm, name in arms.items()}
    for arm, (budget, _) in read.items():
        assert abs(budget - CALIBRATIONS[arms[arm]]) < 1e-6 * CALIBRATIONS[arms[arm]], (arm, budget)

    plugin = tmp_path / "plugins" / "budget_input" / "__init__.py"
    plugin.write_text(plugin.read_text().replace(
        'value = params.scale * np.asarray(source.data("level"))',
        'value = params.scale * np.asarray(source.data("level")) * (1.5 if params.scale > 1 else 1.0)',
    ))
    service = JobService(host, budget_bundle)
    for name in arms.values():
        key = RunKey("default", f"calibration-{name}", "default")
        items = service.admit_plan(folders, review, run_keys=(key,), token=token(f"again-{name}")).items
        (item,) = [item for item in items if "/elements/" in item.run_key]
        assert item.disposition == "admitted", item
        wait_until(lambda: (job := job_row(host, item.job_id)) and job["outcome"] is not None)
        assert job_row(host, item.job_id)["state"] == "succeeded"
    stale = {}
    for job in jobs:
        if job["request"].startswith("train:"):
            published = view.read_success(ContentObjectRef.model_validate(job["outcome"]["store_success"]))
            (run,) = [run for run in review.plan.runs if run.request_id == job["request"]]
            stale[run.coordinates["arm"].value_id] = [
                difference.role for difference in current_input_differences(SuccessView(store), published.receipt)
            ]
    assert stale == {"a-high": ["budget"], "a-low": []}


def test_a_new_host_trains_with_a_calibration_an_earlier_host_made(budget_bundle, private_hosts, tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    folders = ProjectFolderService(
        projects, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods,
    )
    _save_project(folders, "budgets", Project.model_validate(budget_project(arms={"a-low": "low", "a-high": "high"})))
    for name, steps in (("earlier", ["calibration-low", "calibration-high"]), ("later", ["campaign"])):
        host = HostClient(private_hosts / name, interpreter=Path(sys.executable))
        monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
        assert main(["run", str(projects / "budgets"), *steps, "--start-trains"]) == 0
        jobs = wait_until(lambda: (jobs if (jobs := host.jobs()) and all(job["outcome"] for job in jobs) else None))
        assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]



def test_a_whole_project_run_trains_after_the_calibrations_it_reruns(budget_bundle, private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    projects = tmp_path / "projects"
    folders = ProjectFolderService(
        projects, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods,
    )
    _save_project(folders, "budgets", Project.model_validate(budget_project(arms={"a-low": "low", "a-high": "high"})))

    def submit() -> dict[str, str]:
        before = {job["id"] for job in private_host.jobs()}
        assert main(["run", str(projects / "budgets"), "--start-trains"]) == 0
        jobs = wait_until(lambda: (
            jobs if (jobs := [job for job in private_host.jobs() if job["id"] not in before])
            and all(job["outcome"] for job in jobs) else None
        ))
        return {job["request"]: job["state"] if job["state"] != "blocked" else job["outcome"] for job in jobs}

    submit()
    plugin = tmp_path / "plugins" / "budget_input" / "__init__.py"
    plugin.write_text(plugin.read_text().replace(
        'value = params.scale * np.asarray(source.data("level"))',
        'value = params.scale * np.asarray(source.data("level")) * 1.5',
    ))
    rerun = submit()
    assert {request.partition(":")[0]: state for request, state in rerun.items() if not request.startswith("synthesize:")} == {
        "analyze": "succeeded", "train": "succeeded",
    }, rerun
