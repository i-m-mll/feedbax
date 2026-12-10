"""A Train step binds an upstream Analyze product its training method declares, as a Synthesize step does."""

from copy import deepcopy
import pytest

from feedbax.contracts.code_validity import SourcePath
from feedbax.contracts.receipt_validity import FileDifference, ReceiptValidity
from feedbax.desktop.release import AppPaths
from feedbax.host.deferred_reuse import DeferredAdmissions
from feedbax.jobs import JobService
from feedbax.validity.project_admission import ProjectValidity
from feedbax.web.services.project_plan import admit_run_selection, read_settled_project_plan
from tests.support.commands import command_on
from tests.support.host import token
from tests.support.managed_train_fixture import managed_evaluation_step
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_metrics import read_final_train_metrics
from feedbax.validity.project_admission import current_input_differences
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import wait_until
from tests.support.inline_host import inline_host_at
from tests.test_canonical_evaluate_admission import _save_project
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import compile_project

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


def _saved_budgets(bundle, tmp_path):
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects, operations=bundle.operations, training_methods=bundle.training_methods)
    _save_project(folders, "budgets", Project.model_validate(budget_project(arms=_ARMS)))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics
    return folders, review


def _run_budgets(host, folders, review, *steps: str, again: bool = False) -> list[dict]:
    """`feedbax run` of the saved project's `steps`, `--again` when ``again``, and the jobs it started once all have
    ended."""
    before = {job["id"] for job in host.jobs(project=review.project_id)}
    flags = ("--start-long", *(("--again",) if again else ()))
    assert command_on(host, folders.root, "run", folders.root / "budgets", *steps, *flags)[0] == 0
    return wait_until(lambda: (
        jobs if (jobs := [job for job in host.jobs(project=review.project_id) if job["id"] not in before])
        and all(job["outcome"] for job in jobs) else None
    ))


def _trained_arm(review, job) -> str:
    (run,) = [run for run in review.plan.runs if run.request_id == job["request"]]
    return run.coordinates["arm"].value_id


_ARMS = {"a-low": "low", "a-high": "high"}


def test_each_train_run_trains_with_its_own_calibration_made_by_this_or_an_earlier_host(
    budget_bundle, tmp_path, monkeypatch,
):
    """An earlier Host makes the low calibration; a new Host trains both arms, making the high calibration first."""
    folders, review = _saved_budgets(budget_bundle, tmp_path)
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "earlier").host) as earlier:
        made = _run_budgets(earlier, folders, review, "calibration-low")
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "later").host) as host:
        host.policy(compute=1, light=1)
        jobs = _run_budgets(host, folders, review, "campaign")
    assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
    store = ImmutableArtifactBlobProvider(review.store_path)
    view = SuccessView(store)
    read = {}
    for job in jobs:
        if not job["request"].startswith("train:"):
            continue
        receipt = view.read_success(ContentObjectRef.model_validate(job["outcome"]["store_success"])).receipt
        (bound,) = receipt.inputs["budget"]
        producer = view.read_receipt(bound.selection.receipt)
        arm = _trained_arm(review, job)
        if arm == "a-high":
            assert producer.attempt in {edge["job_id"] for edge in job["edges"]}
        read[arm] = (
            read_final_train_metrics(store, receipt, job["request"])("budget"),
            next(element.key.run.step for element in review.plan.elements.values()
                 if element.request_id == producer.request.id),
        )
    assert {arm: step for arm, (_, step) in read.items()} == {arm: f"calibration-{name}" for arm, name in _ARMS.items()}
    for arm, (budget, _) in read.items():
        assert abs(budget - CALIBRATIONS[_ARMS[arm]]) < 1e-6 * CALIBRATIONS[_ARMS[arm]], (arm, budget)


@pytest.mark.real_process("A Host must start a new worker process that loads the edited plugin source of a calibration.")
def test_an_edited_calibration_makes_only_the_train_that_reads_its_changed_product_stale(
    budget_bundle, private_host, tmp_path, monkeypatch,
):
    private_host.policy(compute=1, light=1)
    folders, review = _saved_budgets(budget_bundle, tmp_path)
    trained = {_trained_arm(review, job): job for job in _run_budgets(private_host, folders, review) if job["request"].startswith("train:")}
    plugin = tmp_path / "plugins" / "budget_input" / "__init__.py"
    plugin.write_text(plugin.read_text().replace(
        'value = params.scale * np.asarray(source.data("level"))',
        'value = params.scale * np.asarray(source.data("level")) * (1.5 if params.scale > 1 else 1.0)',
    ))

    recalibrated = _run_budgets(
        private_host, folders, review, *(f"calibration-{name}" for name in _ARMS.values()), again=True,
    )
    assert all(job["state"] == "succeeded" for job in recalibrated), [job["outcome"] for job in recalibrated]
    view = SuccessView(ImmutableArtifactBlobProvider(review.store_path))
    stale = {
        arm: [
            difference.role for difference in current_input_differences(
                view, view.read_success(ContentObjectRef.model_validate(job["outcome"]["store_success"])).receipt,
            )
        ]
        for arm, job in trained.items()
    }
    assert stale == {"a-high": ["budget"], "a-low": []}

    rerun = _run_budgets(private_host, folders, review)
    assert {_trained_arm(review, job): job["state"] for job in rerun if job["request"].startswith("train:")} == {
        "a-high": "succeeded",
    }, [job["outcome"] for job in rerun]


def test_a_run_behind_current_trains_whose_calibration_reruns_starts_no_train(budget_bundle, tmp_path, monkeypatch):
    """Caught: a Train whose reuse waits on a re-running calibration is asked about as one to start (d4b46be)."""
    raw = budget_project(arms=_ARMS)
    raw["steps"]["responses"] = managed_evaluation_step("campaign") | {"sweep": {"axes": {"trained": {"input": "subject"}}}}
    projects = tmp_path / "projects"
    folders = ProjectFolderService(
        projects, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods,
    )
    _save_project(folders, "budgets", Project.model_validate(raw))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = _run_budgets(host, folders, review)
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
        trains = {run.request_id for run in review.plan.runs if run.kind == "train"}
        calibration = next(
            job["id"] for job in made
            if any(element.request_id == job["request"] and element.key.run.step == "calibration-high"
                   for element in review.plan.elements.values())
        )
        inspect = ProjectValidity.inspect

        def changed_calibration_data(observer, view, published, **kwargs):
            if published.receipt.attempt != calibration:
                return inspect(observer, view, published, **kwargs)
            return ReceiptValidity(receipt=published.ref, state="stale", reasons=(FileDifference(
                path=SourcePath(scope="project", path="calibration.csv"), before="a" * 64, after="b" * 64,
            ),))

        monkeypatch.setattr(ProjectValidity, "inspect", changed_calibration_data)
        jobs = JobService(host, budget_bundle)
        read = read_settled_project_plan(review, jobs)
        targets = tuple(run.key for run in review.plan.runs if run.key.step == "responses")
        before = {job["id"] for job in host.jobs(project=review.project_id)}
        submission = admit_run_selection(
            read, targets, folders, jobs, token=token("responses-behind-calibration"), named=targets,
        )
        assert {item.disposition for item in submission.items} <= {"admitted", "reused", "attached"}
        started = wait_until(lambda: (
            rows if (rows := [job for job in host.jobs(project=review.project_id) if job["id"] not in before])
            and all(job["outcome"] for job in rows) else None
        ))
    assert any(job["request"] != calibration and job["state"] == "succeeded" for job in started)
    assert not [job for job in started if job["request"] in trains and job["state"] == "succeeded"], started


def test_a_run_without_start_long_starts_no_train_whose_result_is_not_current(budget_bundle, tmp_path, monkeypatch):
    """Caught: `feedbax run` started a Train it named whose reuse waited on a re-running calibration (0cb2929)."""
    folders, review = _saved_budgets(budget_bundle, tmp_path)
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        made = _run_budgets(host, folders, review)
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
        trains = {run.request_id for run in review.plan.runs if run.kind == "train"}
        calibration = next(
            job["id"] for job in made
            if any(element.request_id == job["request"] and element.key.run.step == "calibration-high"
                   for element in review.plan.elements.values())
        )
        inspect = ProjectValidity.inspect

        def changed_calibration_data(observer, view, published, **kwargs):
            if published.receipt.attempt != calibration:
                return inspect(observer, view, published, **kwargs)
            return ReceiptValidity(receipt=published.ref, state="stale", reasons=(FileDifference(
                path=SourcePath(scope="project", path="calibration.csv"), before="a" * 64, after="b" * 64,
            ),))

        monkeypatch.setattr(ProjectValidity, "inspect", changed_calibration_data)
        monkeypatch.setattr(DeferredAdmissions, "_equal_inputs", staticmethod(lambda *_: False))
        before = {job["id"] for job in host.jobs(project=review.project_id)}
        assert command_on(host, folders.root, "run", folders.root / "budgets")[0] == 0
        started = wait_until(lambda: (
            rows if (rows := [job for job in host.jobs(project=review.project_id) if job["id"] not in before])
            and all(job["outcome"] for job in rows) else None
        ))
    (train,) = [job for job in started if job["request"] in trains]
    assert train["state"] == "blocked", train["outcome"]
    assert train["outcome"]["error"]["code"] == "runs_unconfirmed"
    assert "an input it reads changed" in train["outcome"]["error"]["message"]


def test_a_bare_run_without_start_long_names_no_train_and_starts_nothing(budget_bundle, tmp_path):
    """Caught: `feedbax run` with no selector counted every Train as named and started those with no result (0cb2929)."""
    folders, review = _saved_budgets(budget_bundle, tmp_path)
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        code, _, err = command_on(host, folders.root, "run", folders.root / "budgets", "--json")
        assert code == 2, err
        assert "runs_unconfirmed" in err and "campaign" in err
        assert not host.jobs(project=review.project_id)


@pytest.mark.parametrize("where", ["step", "operation"])
def test_a_train_reading_an_output_not_kept_cannot_run_at_that_input(budget_bundle, where):
    """A Train's worker reads its inputs from the Store, so an input the Store does not keep is a Problem on it; a
    kept one is not."""
    raw = budget_project(arms={"a-low": "low", "a-high": "high"})
    if where == "step":
        raw["steps"]["calibration-low"]["keep"] = False
    else:
        unkept = deepcopy(raw["documents"]["budget-analysis"])
        unkept["payload"]["operations"]["crossing"]["keep"] = False
        raw["documents"]["unkept-analysis"] = unkept
        raw["steps"]["calibration-low"]["base"] = {"document": "unkept-analysis"}
    plan = compile_budget(budget_bundle, raw)
    problems = {
        run.coordinates["arm"].value_id: [problem.path for problem in run.problems]
        for run in plan.rows if run.key.step == "campaign"
    }
    assert problems == {"a-low": ["/inputs/budget"], "a-high": []}
