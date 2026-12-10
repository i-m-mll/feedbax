"""A project of Train and Evaluate pairs with real results, for checks of what reading Train results costs.

Each Evaluate reads the last checkpoint of its own Train. With ``history``, the first pair was run once and its Train
then run again, stopped at update 2, resumed to update 3 and resumed to its end, so that request has two succeeded
attempts and a twice-resumed chain, and its Evaluate was run again on the chain's result.
"""

from copy import deepcopy
from pathlib import Path

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.host import HostClient
from feedbax.jobs import JobService
from feedbax.planner.project_plan import RunKey
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, no_guards, token, wait_until
from tests.support.managed_train_fixture import managed_evaluation_step

NAME = "pairs"
UPDATES = 4


def write_pairs(folder: Path, pairs: int, *, updates: int = UPDATES, every: int | None = None) -> None:
    from tests.test_document_train_pair import authored_documents, document_project

    raw = document_project(authored_documents())
    train = raw["steps"].pop("train")
    config = train["base"]["inline"]["training_config"]
    config.update(n_batches=updates)
    if every is not None:
        config["checkpoints"] = [{"every": every}]
    for index in range(pairs):
        step = deepcopy(train) | {"label": f"Train {index}"}
        step["base"]["inline"]["seed"] = index
        raw["steps"][f"train-{index}"] = step
        raw["steps"][f"evaluate-{index}"] = managed_evaluation_step(f"train-{index}") | {"label": f"Evaluate {index}"}
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project=folder.name, store="results"),
    ).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)


def _settled(host: HostClient, job: str, state: str = "succeeded") -> None:
    row = wait_until(lambda: (found := job_row(host, job)) is not None and found["outcome"] is not None and found)
    assert row["state"] == state, row["outcome"]


def trained_pairs(
    root: Path, host: HostClient, *, pairs: int, history: bool, updates: int = UPDATES, every: int | None = None,
    project: str = NAME,
) -> None:
    """Write the project of ``pairs`` pairs, each Train of ``updates`` updates with a checkpoint each ``every``, in
    ``root / project`` and run every row on ``host``."""
    write_pairs(root / project, pairs, updates=updates, every=every)
    folders = ProjectFolderService(root)
    plan = folders.read_plan(project, revision=None)
    assert not plan.plan.diagnostics, [(problem.path, problem.detail) for problem in plan.plan.diagnostics]
    keys: dict[str, RunKey] = {run.key.step: run.key for run in plan.plan.runs}
    jobs = JobService(host, new_application_registry_bundle())
    name = root.name

    def run(selected, label, *, again=(), until=None, state="succeeded"):
        items = jobs.admit_plan(
            folders, plan, run_keys=selected, token=token(f"{name}-{label}"), again=again, until=until,
        ).items
        for item in items:
            assert item.disposition in {"admitted", "reused"}, item
            if item.disposition == "admitted":
                _settled(host, item.job_id, state)
        return items

    if history:
        run((keys["train-0"], keys["evaluate-0"]), "first")
        (stopped,) = run((keys["train-0"],), "until", again=(keys["train-0"],), until=2, state="stopped")
        resumed = jobs.resume(stopped.job_id, token(f"{name}-resume"), guards=no_guards, until=3).job_id
        _settled(host, resumed, "stopped")
        _settled(host, jobs.resume(resumed, token(f"{name}-end"), guards=no_guards).job_id)
    run(tuple(keys.values()), "all", again=(keys["evaluate-0"],) if history else ())
