"""A generated project with saved results, for checks of what a request costs as a project grows.

`populated_project` has the five kinds of step a project grows by, repeated. Its Evaluates run a Model that
no Train makes, so every Evaluate, analysis, figure and Report has a real saved result and nothing trains;
its Trains are never run. `saved_project` runs it in a process of its own, on an inline Host whose jobs run in
that process, and keeps the folder, by what it was built from, for every later test run and for the browser tests.
"""

from copy import deepcopy
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from feedbax.contracts.project import Project
from feedbax.examples import load_shipped_projects
from feedbax.host.source import host_source
from tests.support.saved_project import save_project

SMALL, LARGE = 5, 40
"""The two sizes, in steps, between which a cost that should not grow is compared."""

NAME = "populated"
_REPOSITORY = Path(__file__).resolve().parents[2]
_BUILD_SECONDS = 600
_FAST_SIZES = (SMALL, 2 * SMALL)
_UNUSED_SECONDS = 24 * 3600
"""A kept project unused this long is removed by the next build. Every worktree shares the kept projects, and those
of other code stay while a worktree of that code uses them."""


def parts() -> tuple[dict, dict, dict]:
    """The documents of a short point-mass Train, its Evaluate's two Analyses and a Report, with the Train step and
    the Report step that reads the Analysis `velocity-analysis`."""
    from tests.support.project_report_plan import report_project

    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    source = report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    train = shipped["steps"]["simple-reaches"]
    trial = train["base"]["inline"]["trial_documents"]
    documents = {trial[part]["document"]: shipped["documents"][trial[part]["document"]] for part in ("model", "task", "objective")}
    task = documents[trial["task"]["document"]]["payload"]
    task["fixed_steps"] = 8
    task["epochs"]["move"]["end"]["length"] = "8 st"
    for name in ("velocity-analysis", "velocity-figure", "velocity-report"):
        documents[name] = source["documents"][name]
    # A Model that no Train makes has no checkpoints for the figure to choose among.
    del documents["velocity-figure"]["payload"]["layers"]["bounds"]["select"]
    documents["wide-analysis"] = {
        "schema": documents["velocity-analysis"]["schema"], "label": "Wide velocity analysis",
        "base": {"document": "velocity-analysis"},
        "differences": {"/operations/summarize/params/bounds_scale": {"value": 2.0}},
    }
    return documents, train, source["steps"]["report"]


def evaluate_step(label: str, seed: int, subject: dict, task: str | None = None) -> dict:
    """An Evaluate of `subject` on every condition of the Task document `task`, or else of the Task its Train used."""
    inputs = {"subject": subject}
    if task is not None:
        inputs["task"] = {"kind": "task", "source": {"document": task}}
    return {
        "label": label,
        "kind": "evaluate",
        "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
            "seed": seed, "trial_policy": "paired", "variation": [],
            "trial_set": {"kind": "every_condition"}, "input_bindings": {"target_pos": "target_pos"},
        }}},
        "inputs": inputs,
    }


def populated_project(steps: int) -> Project:
    """A project of `steps` steps: for every five, a Train, an Evaluate, two Analyzes and a Report."""
    groups, rest = divmod(steps, 5)
    if rest or not groups:
        raise ValueError(f"The project grows by five steps at a time, not to {steps}.")
    documents, train, report = parts()
    trial = train["base"]["inline"]["trial_documents"]

    authored = {}
    for group in range(groups):
        fit = deepcopy(train) | {"label": f"Train {group}"}
        fit["base"]["inline"]["seed"] = group
        evaluate = f"evaluate-{group}"
        authored |= {
            f"train-{group}": fit,
            evaluate: evaluate_step(
                f"Evaluate {group}", group,
                {"kind": "initial_model", "source": {"document": trial["model"]["document"]}}, trial["task"]["document"],
            ),
            **{f"{document}-{group}": {
                "label": f"{document} {group}", "kind": "analyze", "base": {"document": document},
                "inputs": {"states": {"step": evaluate}},
            } for document in ("velocity-analysis", "wide-analysis")},
            f"report-{group}": report | {
                "label": f"Report {group}",
                "inputs": {"velocity_summary": {
                    "step": f"velocity-analysis-{group}", "element": "profile", "product": "figure",
                }},
            },
        }
    return Project.model_validate({"documents": documents, "steps": authored})


def swept_project(steps: int, width: int) -> Project:
    """A project of `steps` steps with `width` runs each, unrun: for every five, a Train swept by a Set or by values,
    an Evaluate of each of its Models, two Analyzes of each Evaluate run and a Report of each Analyze run."""
    groups, rest = divmod(steps, 5)
    if rest or not groups:
        raise ValueError(f"The project grows by five steps at a time, not to {steps}.")
    documents, train, report = parts()
    documents["rates"] = {"schema": "feedbax.set_document.v2", "label": "Rates", "payload": {"entries": {
        f"r{index}": {"label": f"Rate {index}", "training": {
            "/settings/optimizer/learning_rate/value": {"value": index / 1000},
        }} for index in range(1, width + 1)
    }}}
    authored = {}
    for group in range(groups):
        fit = deepcopy(train) | {"label": f"Train {group}"}
        fit["base"]["inline"]["seed"] = group
        fit["sweep"] = {"axes": {"rate": {"values": {
            f"v{index}": {"patches": {"settings.optimizer.learning_rate.value": {"value": index / 997}}}
            for index in range(1, width + 1)
        }}}} if group % 2 else {"axes": {"rate": {"set": "rates"}}}
        evaluate = f"evaluate-{group}"
        authored |= {
            f"train-{group}": fit,
            evaluate: evaluate_step(f"Evaluate {group}", group, {"step": f"train-{group}"}) | {
                "sweep": {"axes": {"trained": {"input": "subject"}}},
            },
            **{f"{document}-{group}": {
                "label": f"{document} {group}", "kind": "analyze", "base": {"document": document},
                "inputs": {"states": {"step": evaluate}},
                "sweep": {"axes": {"evaluated": {"input": "states"}}},
            } for document in ("velocity-analysis", "wide-analysis")},
            f"report-{group}": report | {
                "label": f"Report {group}",
                "inputs": {"velocity_summary": {
                    "step": f"velocity-analysis-{group}", "element": "profile", "product": "figure",
                }},
                "sweep": {"axes": {"shown": {"input": "velocity_summary"}}},
            },
        }
    return Project.model_validate({"documents": documents, "steps": authored})


def saved_project(steps: int, folder: Path) -> None:
    """Copy the project of `steps` steps and its saved results to `folder`."""
    clone(_kept(steps), folder)


def copy_results(steps: int, folder: Path) -> None:
    """Give a project that `save_project` wrote in `folder` its saved results."""
    clone(_kept(steps) / "results", folder / "results")


def clone(source: Path, target: Path) -> None:
    """Copy the folder ``source`` to ``target``, sharing its files' blocks where the file system can."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.run(["cp", "-cRp", str(source), str(target)], check=True, timeout=60)
    else:
        shutil.copytree(source, target)


def _kept(steps: int) -> Path:
    """The run project of `steps` steps, run now unless it was run before from the same source.

    The in-process sizes, `SMALL` and twice `SMALL`, are run together, since most of a run's cost is its process.
    """
    sizes = _FAST_SIZES if steps in _FAST_SIZES else (steps,)
    source = sha256(host_source()["sha256"].encode())
    for path in (Path(__file__), _REPOSITORY / "uv.lock", _REPOSITORY / ".python-version"):
        source.update(path.read_bytes())
    root = _REPOSITORY / ".cache" / "populated-project"
    kept = {}
    for size in sizes:
        identity = source.copy()
        identity.update(populated_project(size).model_dump_json().encode())
        kept[size] = root / str(size) / identity.hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as lock:
        flock(lock, LOCK_EX)
        if missing := [size for size in sizes if not kept[size].exists()]:
            unused = time.time() - _UNUSED_SECONDS
            for other in root.glob("[0-9]*/*"):
                if other.is_dir() and other.stat().st_mtime < unused:
                    shutil.rmtree(other)
            for size in missing:
                kept[size].parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as staging:
                built = subprocess.run(
                    [sys.executable, "-m", __name__, staging, *map(str, missing)],
                    cwd=_REPOSITORY, capture_output=True, text=True, timeout=_BUILD_SECONDS,
                )
                if built.returncode:
                    raise RuntimeError(built.stderr)
                for size in missing:
                    (Path(staging) / str(size) / NAME).rename(kept[size])
        os.utime(kept[steps])
    return kept[steps]


def _run_everything(root: Path, steps: int) -> None:
    """Write the project in `root`, and run every step but the Trains on an inline Host in this process."""
    from fastapi.testclient import TestClient

    from feedbax.desktop.release import AppPaths
    from feedbax.host import HostClient
    from feedbax.web.app import create_app
    from tests.support.inline_host import InlineHost

    save_project(root / NAME, populated_project(steps))
    with tempfile.TemporaryDirectory(prefix="feedbax-populated-") as home:
        paths = AppPaths.resolve(instance_root=Path(home).resolve())
        paths.configure_studio()
        inline = InlineHost(paths.host)
        host = HostClient(paths.host, interpreter=None)
        # Studio closes the Host client it is given when it stops, so it gets its own.
        with TestClient(create_app(
            projects_dir=root, host=HostClient(paths.host, interpreter=None), automatic_run="off",
        )) as client:
            url = f"/api/projects/{NAME}"
            revision = client.post(url + "/op/readProject", json={}).json()["revision"]
            submitted = client.post(f"{url}/train-runs", json={
                "revision": revision, "token": "populate", "run_keys": [
                    {"variant": "default", "step": step, "row": "default"}
                    for step, definition in populated_project(steps).steps.items() if definition.kind != "train"
                ],
            })
            if submitted.status_code != 202:
                raise RuntimeError(submitted.text)
            cursor = None
            while any(job["outcome"] is None for job in host.jobs()):
                page = host.events(cursor, limit=1000, wait=1.0)
                cursor = page["head"] if "head" in page else page["cursor"]
            failed = [job["outcome"] for job in host.jobs() if job["state"] != "succeeded"]
            if failed:
                raise RuntimeError(json.dumps(failed, default=str))
        inline.stop()


if __name__ == "__main__":
    for size in map(int, sys.argv[2:]):
        _run_everything(Path(sys.argv[1]) / str(size), size)
