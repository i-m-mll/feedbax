"""Profile one saved edit of an open project: what it recomputes, checks and sends, and where its time goes.

    uv run python -m scripts.edit_profile [PROJECT_FOLDER EDITS] [--rounds 3] [--part backend|window]
    uv run python -m scripts.edit_profile [PROJECT_FOLDER] --part steps [--pace 4 0.25]

EDITS is a JSON file that names each edit by the file of the number it changes and the keys that lead to it:
``{"evaluate": ["steps/cost.json", ["sweep", "axes", "noise", "values", 0]]}``. Without a folder, the project is
`edited_project(*FIXTURE)` of `tests/support/compile_projects.py`, with an edit of a Train, of an Evaluate and of an
Analyze. A folder is copied without its saved results, and runs on its own uv project's interpreter with this
checkout's Feedbax. Each edit is made once a round. The first edit of a session has no earlier one to reuse, so the first
round is reported apart from the median of the others.

The backend part saves each edit in this process, with the Host in it too, and does what one open window makes the
backend do: the window's two reads of the new revision, and its step events, each encoded as it is sent. It reports

- counts: the rows and requests that changed, the rows compiled again and built anew, the requests read again from the
  Store and the Host, and the rows and megabytes sent;
- by part, the instructions retired and the CPU seconds of the threads that did the work. A part does not include another
  it calls, so the parts and `the rest` add up to the whole process;
- the wall time from the save to the last event encoded. The threads share one interpreter lock, so the parts' CPU times
  nearly add up to it. What is written to Studio's cache afterwards is a part, but is not in that wall time. A
  garbage collection is charged to the part it interrupts; its seconds, of the whole edit, are the last line.

The window part is the browser test `web/e2e/studio/edit-profile.spec.ts`, which times the same edits in a real window,
from the save to the last row drawn, with the page's own work by part.

The steps part edits nothing. The browser test `web/e2e/studio/open-steps.spec.ts` opens each step of the project in
turn, one every ``--pace`` seconds, and reports by route the requests the page made, the time each took to answer, the
CPU seconds its handler spent, and how many the page gave up and what those still cost.

Instructions hardly change with the machine's load; times do. macOS alone counts instructions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import ctypes
from functools import wraps
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import threading
from time import perf_counter, process_time, thread_time
from typing import Any

from scripts.compile_memory import number_edit, project_copy
from scripts.compile_profile import FIXTURE, _collections, _interpreter

_CHECKOUT = Path(__file__).resolve().parents[1]
_QUIET = 120
"""Seconds without a step event after which an edit is taken to have stopped."""

COMPILE, STRUCTURE, STATUSES, BUILT, DIFFERING, ENCODED, KEPT, REST = PARTS = (
    "compile", "structure built", "statuses read", "statuses built", "what differs found", "replies and events encoded",
    "compiled work written to the cache", "the rest",
)

type Edits = dict[str, tuple[str, list[str | int]]]
type Measured = dict[str, dict[str, float]]


def _thread_instructions() -> int:
    """The instructions the calling thread has retired."""
    counts = (ctypes.c_uint64 * 2)()
    if ctypes.CDLL(None, use_errno=True).thread_selfcounts(1, counts, ctypes.sizeof(counts)):
        raise OSError(ctypes.get_errno(), "Could not read the thread's counts")
    return counts[0]


class Parts:
    """The instructions and CPU seconds of each part of the work, on whichever threads it runs."""

    def __init__(self) -> None:
        self._thread = threading.local()
        self._lock = threading.Lock()
        self.spent: defaultdict[str, list[float]] = defaultdict(lambda: [0, 0.0])

    def _turn(self, stack: list[str]) -> None:
        """Charge what the thread did since its last turn to the part it is in."""
        now = _thread_instructions(), thread_time()
        if stack:
            with self._lock:
                spent = self.spent[stack[-1]]
                spent[0] += now[0] - self._thread.at[0]
                spent[1] += now[1] - self._thread.at[1]
        self._thread.at = now

    @contextmanager
    def part(self, name: str) -> Iterator[None]:
        stack = self._thread.__dict__.setdefault("stack", [])
        self._turn(stack)
        stack.append(name)
        try:
            yield
        finally:
            self._turn(stack)
            stack.pop()

    def charge(self, owner: Any, name: str, part: str) -> None:
        """Charge every call of ``owner``'s function ``name`` to ``part``."""
        function = getattr(owner, name)

        @wraps(function)
        def charged(*args, **kwargs):
            with self.part(part):
                return function(*args, **kwargs)

        setattr(owner, name, charged)


def _charge(parts: Parts) -> None:
    from feedbax.planner import kept_compile
    from feedbax.planner.compile_session import CompileSession
    from feedbax.project_folder import ProjectFolder
    from feedbax.web.api import jobs
    from feedbax.web.services import project_plan
    from feedbax.web.services.plan_parts import PlanPart
    from feedbax.web.services.project_plan import ProjectPlanRead, ProjectPlanService

    for owner, name, part in (
        (CompileSession, "_compile", COMPILE),
        (ProjectFolder, "plan_progress", COMPILE),
        (ProjectPlanService, "_steps_compiled", STRUCTURE),
        (ProjectPlanService, "_states_advanced", STRUCTURE),
        (ProjectPlanService, "structure", STRUCTURE),
        (ProjectPlanService, "_check_steps", STATUSES),
        (ProjectPlanService, "check", BUILT),
        (ProjectPlanRead, "response", BUILT),
        (project_plan, "next_part", DIFFERING),
        (PlanPart, "sent", DIFFERING),
        (jobs, "sent_json", ENCODED),
        (kept_compile, "_write_steps", KEPT),
    ):
        parts.charge(owner, name, part)


def _request_ids(plan) -> dict:
    """By row, the request of its run, or those of its elements."""
    from feedbax.planner.project_plan import PlannedAnalyzeRun

    return {
        row.key: {element: node.request_id for element, node in row.elements.items()}
        if isinstance(row, PlannedAnalyzeRun) else {None: getattr(row, "request_id", None)}
        for row in plan.rows
    }


class _Window:
    """What one open window makes a backend do after each save, with the step events it is sent."""

    def __init__(self, state: Any, folder: Path, parts: Parts) -> None:
        self.folders, self.plans, self.parts = state.project_folders, state.project_plan, parts
        self.project = self.folders.open_native_folder(folder)[0].snapshot.project_id
        state.job_activity.snapshot()
        self._arrived = threading.Condition()
        self.events: list[tuple[float, Any, int]] = []
        self._held: dict[str, dict[tuple[str, str], int]] = {"structure": {}, "statuses": {}}
        """Of the plan's structure and of its statuses, the part of each step the window holds."""
        threading.Thread(target=self._follow, args=(state.journal, state.journal.cursor), daemon=True).start()

    def _follow(self, journal, cursor) -> None:
        from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled
        from feedbax.web.api.jobs import plan_step_event

        while True:
            answer = journal.appends(cursor, 5)
            for append in answer.appends:
                for value in append.values.values():
                    if isinstance(value, StudioPlanStepCompiled | StudioPlanStepChecked | StudioPlanCheckFailed):
                        sent = len(plan_step_event(value, append.cursor))
                        with self._arrived:
                            self.events.append((perf_counter(), value, sent))
                            self._arrived.notify_all()
            cursor = answer.cursor

    def read(self) -> dict:
        """Read the saved revision as the window does, and wait for its last event."""
        from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled
        from feedbax.web.api.jobs import _Sent

        self.events.clear()
        started = perf_counter()
        revision = self.folders.read(self.project).revision
        held = {kind: frozenset(parts.values()) for kind, parts in self._held.items()}
        structure = self.plans.structure(self.project, revision=revision, held=held["structure"])
        runs = self.plans.check(self.project, revision=revision, held=held["statuses"])
        replies = len(_Sent(structure).body) + len(_Sent(runs).body)
        replied = perf_counter() - started
        order = {(at.variant, at.step_id) for at in runs.order}

        def checked() -> bool:
            assert not any(isinstance(event, StudioPlanCheckFailed) for _, event, _ in self.events), self.events[-1]
            return order <= {
                (event.step.variant, event.step.step_id) for _, event, _ in self.events
                if isinstance(event, StudioPlanStepChecked) and event.revision == revision
            }

        with self._arrived:
            while not checked():
                assert self._arrived.wait(_QUIET), "The edit's checks stopped"
            events = tuple(self.events)
        self.folders.compiles and self.folders.compiles.writer.flush()
        compiled = [event for _, event, _ in events if isinstance(event, StudioPlanStepCompiled)]
        self._take("structure", structure, *(event.structure for event in compiled))
        self._take("statuses", runs, *(event.runs for _, event, _ in events if isinstance(event, StudioPlanStepChecked)))
        plan = self.folders.read_plan(self.project, revision=revision).plan
        return {
            "plan": plan,
            "wall": {
                "to both replies": replied,
                "to the last step compiled": max(
                    (at - started for at, event, _ in events if isinstance(event, StudioPlanStepCompiled)), default=0.0,
                ),
                "to the last event": events[-1][0] - started,
            },
            "counts": {
                "steps compiled again": len(compiled),
                "rows compiled again": sum(len(plan.parts[at.step.variant, at.step.step_id].rows) for at in compiled),
                "rows sent: structure": len(structure.window_map.rows)
                + sum(len(event.structure.window_map.rows) for event in compiled),
                "rows sent: statuses": len(runs.window_map.rows)
                + sum(len(event.runs.window_map.rows) for _, event, _ in events if isinstance(event, StudioPlanStepChecked)),
                "MB sent": (replies + sum(sent for *_, sent in events)) / 1e6,
            },
        }


    def _take(self, kind: str, *sent: Any) -> None:
        """Hold the parts of a reply and of the events after it, each of which completes one the window holds."""
        for number, message in enumerate(sent):
            for stated in message.parts:
                assert stated.since is None or stated.since in self._held[kind].values() or number == 0
                self._held[kind][stated.variant, stated.step_id] = stated.part


def _edits_of(source: Path | None, edits: Path | None, root: Path) -> tuple[Path, Edits]:
    """A copy of the project in ``root``, and its edits."""
    if source is not None:
        assert edits is not None
        return project_copy(source, root), {name: tuple(at) for name, at in json.loads(edits.read_text()).items()}
    from tests.support.compile_projects import edited_project
    from tests.support.saved_project import save_project

    project, fixture = edited_project(*FIXTURE)
    return save_project(root / "edited", project), fixture


def _backend(source: Path | None, edits: Path | None, rounds: int) -> dict[str, list[Measured]]:
    """Each edit's measures, by round."""
    from fastapi.testclient import TestClient

    from feedbax.desktop.release import AppPaths
    from feedbax.host import HostClient
    from feedbax.planner.compile_counts import Derivation, counting
    from feedbax.process_usage import instructions_retired
    from feedbax.web.app import create_app
    from feedbax.web.services import project_plan as service
    from tests.support.inline_host import InlineHost

    parts, asked = Parts(), []
    _charge(parts)
    read_statuses = service.read_settled_project_plan

    class Counted:
        def __init__(self, reader) -> None:
            self._reader = reader

        def __getattr__(self, name: str):
            return getattr(self._reader, name)

        def read_plan_attempts(self, **query):
            asked.append(len(query["requests"]))
            return self._reader.read_plan_attempts(**query)

    service.read_settled_project_plan = lambda settled, reader, **query: read_statuses(settled, Counted(reader), **query)
    measured: dict[str, list[Measured]] = {}
    with tempfile.TemporaryDirectory(prefix="edit-profile-", ignore_cleanup_errors=True) as scratch:
        root = Path(scratch).resolve()
        folder, named = _edits_of(source, edits, root)
        paths = AppPaths.resolve(instance_root=root / "home")
        paths.configure_studio()
        InlineHost(paths.host)
        saves: dict[str, Callable[[int], None]] = {
            name: number_edit(folder / file, member) for name, (file, member) in named.items()
        }
        app = create_app(projects_dir=root / "none", host=HostClient(paths.host, interpreter=None), automatic_run="off")
        with TestClient(app) as client:
            window = _Window(client.app.state, folder, parts)
            before = _request_ids(window.read()["plan"])
            for number in range(1, rounds + 1):
                for name, save in saves.items():
                    save(number)
                    parts.spent.clear(), asked.clear()
                    retired, cpu = instructions_retired(), process_time()
                    with _collections() as collecting:
                        found = window.read()
                    whole = instructions_retired() - retired, process_time() - cpu
                    spent = {part: tuple(parts.spent[part]) for part in PARTS}
                    spent[REST] = tuple(all - sum(each[at] for each in spent.values()) for at, all in enumerate(whole))
                    after = _request_ids(found["plan"])
                    changed = {key for key, ids in after.items() if ids != before.get(key)}
                    counts = {
                        "rows": len(after), "rows whose request changed": len(changed),
                        "requests changed": sum(
                            request != before.get(key, {}).get(element)
                            for key in changed for element, request in after[key].items()
                        ),
                        "requests read again": sum(asked),
                    }
                    measured.setdefault(name, []).append({
                        "counts": counts | found["counts"],
                        "instructions": {part: each[0] / 1e9 for part, each in spent.items()} | {"all": whole[0] / 1e9},
                        "cpu": {part: each[1] for part, each in spent.items()} | {"all": whole[1]},
                        "wall": found["wall"] | {"in garbage collections": float(sum(collecting))},
                    })
                    before = after
            # What the hook costs stays out of the times above: one more edit of each kind is counted alone.
            for name, save in saves.items():
                save(rounds + 1)
                with counting(Derivation("feedbax.planner.project_plan:_encode_row", key=lambda at: at["key"])) as counted:
                    window.read()
                for each in measured[name]:
                    each["counts"]["run rows built anew"] = len(counted["_encode_row"].inputs)
        sys.stdout.flush()
    return measured


def _window(source: Path | None, edits: Path | None, rounds: int, interpreter: Path) -> dict[str, list[Measured]]:
    """Each edit's measures in a real window, by round."""
    asked = {"ROUNDS": str(rounds)} | ({"EDITS": str(edits)} if edits is not None else {})
    return _browser("edit-profile.spec.ts", source, interpreter, asked)


def _browser(spec: str, source: Path | None, interpreter: Path, asked: dict[str, str]) -> Any:
    """What the browser test ``spec`` reports of the project, with ``asked`` as its `FEEDBAX_EDIT_PROFILE_` variables."""
    with tempfile.TemporaryDirectory(prefix="edit-profile-") as scratch:
        report = Path(scratch) / "report.json"
        environment = os.environ | {"FEEDBAX_STUDIO_TIER": "release"} | {
            f"FEEDBAX_EDIT_PROFILE_{name}": value for name, value in (asked | {"REPORT": str(report)}).items()
        }
        if source is not None:
            environment |= {"FEEDBAX_STUDIO_E2E_PYTHON": str(interpreter), "FEEDBAX_EDIT_PROFILE_PROJECT": str(source)}
        subprocess.run(
            ["bun", "scripts/run-browser-tests.ts", "--config", "playwright.studio.config.ts", spec],
            cwd=_CHECKOUT / "web", env=environment, check=True, stdout=sys.stderr,
        )
        return json.loads(report.read_text())


def _child(interpreter: Path, source: Path | None, edits: Path | None, rounds: int) -> dict[str, list[Measured]]:
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    environment["PYTHONPATH"] = os.pathsep.join((str(_CHECKOUT), *filter(None, [environment.get("PYTHONPATH")])))
    done = subprocess.run(
        [
            str(interpreter), "-m", "scripts.edit_profile", *([str(source), str(edits)] if source is not None else []),
            "--rounds", str(rounds), "--measure",
        ],
        cwd=_CHECKOUT, env=environment, capture_output=True, text=True, check=False,
    )
    if done.returncode:
        raise RuntimeError(f"The backend measurement failed:\n{done.stderr}")
    return json.loads(done.stdout.splitlines()[-1])


def _report(title: str, measured: dict[str, list[Measured]]) -> None:
    """A table by kind of measure: each edit's first round, then the median of the others."""
    names = tuple(measured)
    print(f"\n{title}\n{'':38}" + "".join(f"{name:>20}" for name in names))
    print(f"{'':38}" + f"{'first':>10}{'later':>10}" * len(names))
    kinds = next(iter(measured.values()))[0]
    for kind in kinds:
        print(kind)
        for item in dict.fromkeys(item for rounds in measured.values() for each in rounds for item in each[kind]):
            cells = ""
            for rounds in measured.values():
                values = [each[kind].get(item, 0) for each in rounds]
                for value in (values[0], median(values[1:] or values)):
                    cells += f"{value:>10,.0f}" if kind == "counts" and not item.startswith("MB") else f"{value:>10.2f}"
            print(f"  {item:36}{cells}")


def _report_steps(found: dict) -> None:
    requests = found["requests"]
    print(f"\n{found['steps']} steps opened, one every {found['pace']:g} s, in {found['opening']:.0f} s")
    print(f"  {'route':36}{'asked':>7}{'median s':>10}{'max s':>8}{'CPU s':>8}{'given up':>10}{'their CPU s':>13}")
    routes: dict[str, list[dict]] = {}
    for each in requests:
        routes.setdefault(each["route"], []).append(each)

    def spent(of: list[dict]) -> float:
        return sum(each.get("cpu", 0) for each in of)

    for route, of in sorted([*routes.items(), ("all", requests)], key=lambda item: -spent(item[1])):
        waits = [each["answered"] - each["asked"] for each in of if "answered" in each]
        left = [each for each in of if "abandoned" in each]
        print(
            f"  {route:36}{len(of):>7}{median(waits) if waits else 0:>10.2f}{max(waits, default=0):>8.2f}"
            f"{spent(of):>8.1f}{len(left):>10}{spent(left):>13.1f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, nargs="?", help="a project folder; its saved results are not copied")
    parser.add_argument("edits", type=Path, nargs="?", help="a JSON file of its edits")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--part", choices=("backend", "window", "steps"), help="measure only this part")
    parser.add_argument("--pace", type=float, nargs="+", default=[4, 0.25], help="seconds between the steps opened")
    parser.add_argument("--json", type=Path, help="a folder for what each pace of the steps part measured")
    parser.add_argument("--measure", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    source = arguments.project.resolve() if arguments.project is not None else None
    edits = arguments.edits.resolve() if arguments.edits is not None else None
    if arguments.part != "steps" and (source is None) != (edits is None):
        parser.error("a project folder needs a file of its edits")
    if arguments.measure:
        print(json.dumps(_backend(source, edits, arguments.rounds)))
        return 0
    interpreter = _interpreter(source) if source is not None else Path(sys.executable)
    print(f"Feedbax {_CHECKOUT}, project {source or f'edited_project{FIXTURE}'}")
    if arguments.part == "steps":
        for pace in arguments.pace:
            found = _browser("open-steps.spec.ts", source, interpreter, {"PACE": str(round(pace * 1000))})
            _report_steps(found)
            if arguments.json is not None:
                (arguments.json / f"steps-{pace:g}.json").write_text(json.dumps(found))
        return 0
    if arguments.part != "window":
        _report("The backend", _child(interpreter, source, edits, arguments.rounds))
    if arguments.part != "backend":
        _report("The window", _window(source, edits, arguments.rounds, interpreter))
    return 0


if __name__ == "__main__":
    status = main()
    sys.stdout.flush()
    # The folder service's threads outlive the measure.
    os._exit(status)
