"""Profile the first `feedbax status` of a new backend, after a release and when nothing has changed, on a project with
saved results.

    uv run python scripts/first_read_profile.py FOLDER [--rows 22] [--groups 5] [--rounds 1]

The first run builds the fixture in FOLDER, which later runs reuse: each group is an Evaluate of `rows` seeds and two
Analyze steps that read it, six requests and jobs a seed, whose jobs run in this process. Each further round edits
the Evaluates' Task and runs everything again, so that every result has one more earlier attempt. Vary `rows` or
`groups` for the project's size and `rounds` for its history.

The measurement restores the fixture's home without what earlier backends kept, which a release makes unusable, opens the
application and runs the command twice, and then does the same in another process on the home the first one left. Then
it restores the home again, has one process make the read that follows an update, and runs the commands in another. It
prints each start's CPU time, then for each command the line a backend logs,
which splits the time by phase and the Store's share by what was read, and the instructions the process retired, which
hardly change with the machine's load. The Host runs in the same process, so `process CPU` includes its answer; `CPU`
is the command's own thread. Last come the CPU time and instructions of writing what is kept, which no command waits
for, and the size of what is kept.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

_CHECKOUT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_CHECKOUT))

_HOME, _KEPT, _PROJECT = "home", "home.kept", "projects/first-read"


def _document(round: int) -> dict:
    """The Task's validation trials in `round`."""
    return {"label": "Reach", "over": {"draw": "0..127"}, "variables": {
        "start": "polar(0.1 m, draw * 0.1°)", "target": f"polar({0.3 + round / 100:.2f} m, draw * 2°)",
    }}


def _project(groups: int, rows: int, round: int):
    from feedbax.contracts.project import Project
    from tests.support.compile_projects import _analyze
    from tests.support.populated_project import evaluate_step, parts

    documents, train, _ = parts()
    trial = train["base"]["inline"]["trial_documents"]
    task, model = trial["task"]["document"], trial["model"]["document"]
    documents[task]["payload"]["validation_trials"]["reach"] = _document(round)
    steps = {"train": train}
    for group in range(groups):
        seeds = list(range(group * rows, (group + 1) * rows))
        steps[f"evaluate-{group}"] = evaluate_step(
            f"Evaluate {group}", 0, {"kind": "initial_model", "source": {"document": model}}, task,
        ) | {"sweep": {"axes": {"seed": {"path": "params.seed", "values": seeds}}}}
        for definition in ("velocity-analysis", "wide-analysis"):
            steps[f"{definition}-{group}"] = _analyze(definition, f"evaluate-{group}") | {
                "label": f"{definition} {group}", "sweep": {"axes": {"seed": {"input": "states"}}},
            }
    return Project.model_validate({"documents": documents, "steps": steps})


def _application(folder: Path):
    """The folder's Studio application and the Host of its home, in this process."""
    from fastapi.testclient import TestClient

    from feedbax.desktop.release import AppPaths
    from feedbax.host import HostClient
    from feedbax.web.app import create_app
    from tests.support.inline_host import InlineHost

    paths = AppPaths.resolve(instance_root=folder / _HOME)
    paths.configure_studio()
    InlineHost(paths.host)
    host = HostClient(paths.host, interpreter=None)
    return TestClient(create_app(projects_dir=folder / "none", host=host, automatic_run="off")), host


def _command(client, folder: Path, *argv: str) -> None:
    from feedbax.bin.project_commands import run_project_command

    errors = io.StringIO()
    code = run_project_command(
        client.app.state, argv, cwd=folder / _PROJECT, environment={}, stdout=io.StringIO(), stderr=errors,
    )
    if code:
        raise SystemExit(f"feedbax {argv[0]} exited {code}: {errors.getvalue()}")


def _build(folder: Path, groups: int, rows: int, rounds: int) -> None:
    from tests.support.saved_project import save_project

    (folder / _HOME).mkdir(parents=True)
    client, host = _application(folder)
    with client:
        for round in range(rounds):
            project = _project(groups, rows, round)
            if round:
                for path in (folder / _PROJECT / "documents").glob("*.json"):
                    document = json.loads(path.read_text())
                    trials = document.get("payload", {}).get("validation_trials") or {}
                    if "reach" in trials:
                        trials["reach"] = _document(round)
                        path.write_text(json.dumps(document))
            else:
                save_project(folder / _PROJECT, project)
            _command(client, folder, "run", ".", *(step for step in project.steps if step != "train"))
            while True:
                jobs = host.jobs()
                left = sum(job["outcome"] is None for job in jobs)
                if not left:
                    break
                print(f"round {round + 1}: {left} of {len(jobs)} jobs left", file=sys.stderr, flush=True)
                time.sleep(5)
            if failed := [job["outcome"] for job in jobs if job["state"] != "succeeded"]:
                raise SystemExit(f"{len(failed)} jobs of the fixture failed: {failed[0]}")


def _read_again(folder: Path) -> None:
    """Read the project in a new backend after a release as the Service has one do, and keep what that made."""
    from feedbax.desktop.read_again import read_again
    from feedbax.project_location import ProjectFolderLocation

    _release(folder)
    print("The read after a release", flush=True)
    client, _ = _application(folder)
    with client:
        location = ProjectFolderLocation.selected(folder / _PROJECT)
        client.app.state.project_folders.open_native_selection(location)
        cpu = time.process_time()
        read_again(client.app.state, location.project_id)
        client.app.state.project_folders.compiles.writer.flush()
        print(f"Read and kept: {time.process_time() - cpu:.2f} s of CPU\n", flush=True)


def _release(folder: Path) -> None:
    """Put back the fixture's home as it was built, without what its backends kept."""
    shutil.rmtree(folder / _HOME, ignore_errors=True)
    shutil.copytree(folder / _KEPT, folder / _HOME)
    for kept in ("compiled", "store-reads"):
        shutil.rmtree(folder / _HOME / "cache" / kept, ignore_errors=True)


def _measure(folder: Path, *, released: bool) -> None:
    """Read in a new backend: after a release, on the fixture's home as it was built, or else on the home as it is."""
    from feedbax.process_usage import instructions_retired

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for name in ("httpx", "feedbax.feeds"):
        logging.getLogger(name).setLevel(logging.WARNING)
    cache = folder / _HOME / "cache"
    if released:
        _release(folder)
    print("After a release" if released else "Another start, nothing changed", flush=True)
    start = time.process_time()
    client, _ = _application(folder)
    with client:
        print(f"Start: {time.process_time() - start:.2f} s of CPU")
        for label in ("First read", "Second read"):
            instructions, cpu = instructions_retired(), time.process_time()
            _command(client, folder, "status", ".")
            retired = "" if instructions is None else f", {(instructions_retired() - instructions) / 1e9:.1f} G instructions"
            print(f"{label}: {time.process_time() - cpu:.2f} s of CPU{retired}", flush=True)
            instructions, cpu = instructions_retired(), time.process_time()
            client.app.state.project_folders.compiles.writer.flush()
            retired = "" if instructions is None else f", {(instructions_retired() - instructions) / 1e9:.1f} G instructions"
            print(f"Keeping what it made: {time.process_time() - cpu:.2f} s of CPU{retired}\n", flush=True)
    for kept in ("compiled", "store-reads"):
        size = sum(path.stat().st_size for path in (cache / kept).rglob("*") if path.is_file())
        print(f"{kept}: {size / 1e6:.1f} MB", flush=True)
    print(flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="an empty or absent folder, or one this command built")
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--rows", type=int, default=22)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--build", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--measure", choices=("release", "unchanged", "read-again"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    folder = args.folder.resolve()
    size = {"groups": args.groups, "rows": args.rows, "rounds": args.rounds}
    # The build and each measured start have a process of their own, so that each starts cold.
    own = [sys.executable, str(Path(__file__).resolve())]
    sizes = [f"--{name}={value}" for name, value in size.items()]
    if args.build:
        _build(folder, **size)
    elif args.measure == "read-again":
        _read_again(folder)
    elif args.measure:
        _measure(folder, released=args.measure == "release")
    elif (folder / _KEPT).is_dir():
        if json.loads((folder / "size.json").read_text()) != size:
            raise SystemExit(f"{folder} holds a fixture of another size: name another folder")
        for start in ("release", "unchanged", "read-again", "unchanged"):
            subprocess.run([*own, str(folder), *sizes, "--measure", start], check=True)
    else:
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit(f"{folder} holds something this command did not finish building: name another folder")
        subprocess.run([*own, str(folder), *sizes, "--build"], check=True)
        (folder / "size.json").write_text(json.dumps(size))
        (folder / _HOME).rename(folder / _KEPT)
        subprocess.run([*own, str(folder), *sizes], check=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # The inline Host's threads do not end with the main one.
    os._exit(0)


if __name__ == "__main__":
    main()
