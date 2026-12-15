"""Profile a project's first plan compile: its time, its compiler functions' times, and its repeated work.

    uv run python scripts/compile_profile.py [PROJECT_FOLDER]

Each measurement opens a copy of the folder without its saved results in a new process, with this checkout's
Feedbax on the project's own interpreter (its uv project's `.venv`, else this one), and reads the plan once:

- the first `read_plan`, wall, CPU and instructions retired, the time inside garbage collections, and the process's peak
  memory, with garbage collection as Feedbax sets it and with collection off;
- inclusive direct times of `TIMED`;
- calls and distinct inputs of each of `COUNTED`, and deep copies, from `feedbax.planner.compile_counts`.

Without a folder, it compiles the project `many_models(*FIXTURE)` of `tests/support/compile_projects.py`, after a small
project that loads what any compile loads, and also reports what one more row of each kind in `ADDED` costs.

Instructions retired hardly change with the machine's load, so compare those on a busy machine. macOS alone reports
them to a process.

With `--step NAME`, the read compiles only that step and the steps it reads, and reports each step's own thread CPU
time; the timers and counts then cover that step alone, not the steps it reads.

The count process runs beside the timed ones: what it counts does not depend on time. No sampler or cProfile is used:
cProfile inflates this workload 2.7 times and unevenly.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from math import prod
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.planner.project_plan import ProjectPlan

_CHECKOUT = Path(__file__).resolve().parents[1]
_PLAN = "feedbax.planner.project_plan"

TIMED = (
    f"{_PLAN}:_Compiler.compile_step",
    f"{_PLAN}:_Compiler.lower_row",
    f"{_PLAN}:_Compiler._lower_evaluate_payload",
    f"{_PLAN}:_Compiler.lower_evaluate_model",
    f"{_PLAN}:_Compiler.lower_evaluate_trials",
    f"{_PLAN}:_Compiler._lower_initial_evaluate",
    f"{_PLAN}:_Compiler.compile_analyze_step",
    f"{_PLAN}:_Compiler.lower_analyze_row",
    f"{_PLAN}:_Compiler.compile_report_step",
    f"{_PLAN}:_Compiler.expand_rows",
    f"{_PLAN}:_Compiler.resolve_row",
    f"{_PLAN}:_Compiler.compose",
    f"{_PLAN}:_encode_row",
    "feedbax.planner.project_analyze:lower_analyze",
    "feedbax.contracts.request_identity:encode_request",
    "feedbax.contracts.request_identity:restore_encoded_spec",
    "feedbax.execution.trial_resolution:pair_trial_source",
    "feedbax.expression_compile:compile_expression",
    "feedbax.contracts.expression_check:check",
    "feedbax.compiler.set_fields:lower_trial_sets",
    "feedbax.compiler.resolution:resolve_graph_parameters",
    "feedbax.tasks.document:compile_task",
    "feedbax.objectives.document:compile_objective",
    "feedbax.contracts.canonical_json:canonical_json_v2_bytes",
    "feedbax.compiler.model_document:lower_model_document",
    "feedbax.compiler.model_attachment:lower_evaluate_attachments",
    f"{_PLAN}:_Compiler.evaluate_model_variation",
    f"{_PLAN}:_evaluation_field_port",
    "feedbax.planner.trial_names:trial_name_parts",
    "feedbax.planner.trial_names:trial_coordinate_value_names",
    "feedbax.contracts.rollout:authored_rollout_settings",
    "feedbax.training.evaluation_variant:resolve_evaluation_variant",
    "feedbax.compiler.graph_schema:validate_graph_connection_schema",
)
"""Compiler functions timed, outermost call inclusive."""

COUNTED = (
    "feedbax.contracts.canonical_json:canonical_json_v2_bytes",
    "feedbax.contracts.expression_text:parse_stored_expression",
    "feedbax.contracts.expression_text:_parsed_stored_text",
    "feedbax.contracts.expression_check:check",
    "feedbax.contracts.model_address:ModelAddress.to_text",
    "feedbax.contracts.stored_members:project_member",
    "feedbax.component_registry.registry:ComponentRegistry.resolve_component_spec",
    "feedbax.expression_compile:compile_expression",
    "feedbax.contracts.project:apply_differences",
    "feedbax.contracts.project:check_typed_payload",
    "feedbax.contracts.identity:content_key",
    "feedbax.contracts.request_identity:restore_encoded_spec",
    "feedbax.contracts.request_identity:encode_request",
    "feedbax.objectives.document:compile_objective",
    "feedbax.tasks.document:compile_task",
    "feedbax.compiler.resolution:resolve_graph_parameters",
    "feedbax.compiler.set_fields:lower_trial_sets",
    "feedbax.execution.trial_resolution:pair_trial_source",
    "feedbax.planner.project_analyze:lower_analyze",
    "feedbax.compiler.model_document:lower_model_document",
    "feedbax.compiler.model_attachment:lower_evaluate_attachments",
    f"{_PLAN}:_Compiler.lower_evaluate_model",
    f"{_PLAN}:_Compiler.evaluate_model_variation",
    "feedbax.planner.trial_names:trial_name_parts",
    "feedbax.planner.trial_names:trial_value_names",
    "feedbax.contracts.member_family:family_selections",
    "feedbax.compiler.set_fields:_Union.entry",
    f"{_PLAN}:_evaluation_field_port",
    "feedbax.planner.trial_names:trial_coordinate_value_names",
    "feedbax.contracts.task_document:StoredTaskDocument.lower",
    "feedbax.contracts.rollout:resolve_trial_ids",
    "feedbax.contracts.rollout:RolloutParameters.condition_id",
    "feedbax.contracts.project_sweep:sweep_value_identity_bytes",
)
"""Derivations whose calls and distinct inputs are counted."""

FIXTURE = (5, 6, 1, 20)
"""The steps, entries, seeds and masses of the project profiled without a folder."""
SMALL_FIXTURE = (2, 4, 1, 8)
ADDED = {
    "A rollout seed": (2, 4, 2, 8), "One Model number": (2, 4, 1, 16), "A Set entry across runs": (2, 8, 1, 8),
}
"""Each kind of row, with `SMALL_FIXTURE` and as many more rows of that kind. A row is an Evaluate row and its Analyze
row."""

_MODES = ("collected", "uncollected", "timed", "counted")


type Source = Path | tuple[int, ...]
"""A project folder, or the sizes of a `many_models` project."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, nargs="?", help="A project folder; its saved results are not copied.")
    parser.add_argument("--step", help="Compile only this step and the steps it reads, and profile it alone.")
    parser.add_argument("--measure", choices=_MODES, help=argparse.SUPPRESS)
    parser.add_argument("--fixture", type=int, nargs=4, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    source: Source = arguments.project.resolve() if arguments.project is not None else tuple(arguments.fixture or FIXTURE)
    if arguments.measure is not None:
        print(json.dumps(_measure(arguments.measure, source, arguments.step)))
        return 0
    interpreter = _interpreter(source) if isinstance(source, Path) else Path(sys.executable)
    print(f"Feedbax {_CHECKOUT}, Python {interpreter}, project {source if isinstance(source, Path) else f'many_models{source}'}")
    added = {} if isinstance(source, Path) or arguments.step else {"": SMALL_FIXTURE} | ADDED
    with ThreadPoolExecutor(1) as beside:
        counted = beside.submit(_child, interpreter, "counted", source, arguments.step)
        sizes = {name: beside.submit(_child, interpreter, "collected", size, None) for name, size in added.items()}
        timed = {mode: _child(interpreter, mode, source, arguments.step) for mode in ("collected", "uncollected", "timed")}
        _report(timed, counted.result())
        if added:
            _report_added({name: size.result() for name, size in sizes.items()})
    return 0


def _interpreter(project: Path) -> Path:
    from feedbax.project_environment import environment_root

    root = environment_root(project)
    if root is not None and (candidate := root / ".venv" / "bin" / "python").exists():
        return candidate
    return Path(sys.executable)


def _child(interpreter: Path, mode: str, source: Source, step: str | None) -> dict:
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    environment["PYTHONPATH"] = os.pathsep.join((str(_CHECKOUT), *filter(None, [environment.get("PYTHONPATH")])))
    done = subprocess.run(
        [
            str(interpreter), __file__, "--measure", mode,
            *([str(source)] if isinstance(source, Path) else ["--fixture", *map(str, source)]),
            *(("--step", step) if step else ()),
        ],
        env=environment, capture_output=True, text=True, timeout=600, check=False,
    )
    if done.returncode:
        raise RuntimeError(f"The {mode} measurement failed:\n{done.stderr}")
    return json.loads(done.stdout.splitlines()[-1])


def _instructions() -> int | None:
    """The instructions this process has retired in all its threads, where the system tells it."""
    if sys.platform != "darwin":
        return None
    import ctypes

    # `rusage_info_v4` of <sys/resource.h>: a 16-byte id, then 64-bit counters, of which `ri_instructions` is the 30th.
    usage = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)):
        raise OSError("proc_pid_rusage failed")
    return usage[2 + 29]


@contextmanager
def _collections() -> Iterator[list[float]]:
    """The seconds each garbage collection in the block took."""
    import gc
    from time import perf_counter

    seconds: list[float] = []
    started = 0.0

    def seen(phase: str, _: dict) -> None:
        nonlocal started
        if phase == "start":
            started = perf_counter()
        else:
            seconds.append(perf_counter() - started)

    gc.callbacks.append(seen)
    try:
        yield seconds
    finally:
        gc.callbacks.remove(seen)


def _peak_memory() -> int:
    """The most memory this process has held, in bytes."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


@contextmanager
def _reader(source: Source) -> Iterator[Callable[[], ProjectPlan]]:
    """What compiles ``source`` whole for the first time in this process."""
    from feedbax.application.composition import load_application

    registries = load_application().bundle
    if not isinstance(source, Path):
        from feedbax._recent import forget_every_recent
        from feedbax.planner.project_plan import compile_project
        from tests.support.compile_projects import many_models, swept_evaluate

        compile_project(swept_evaluate(1, 1, 1), registries)
        project = many_models(*source)
        forget_every_recent()

        def read() -> ProjectPlan:
            plan = compile_project(project, registries)
            assert not plan.diagnostics, plan.diagnostics
            return plan

        yield read
        return
    from feedbax.web.services.project_folder import ProjectFolderService

    (declaration,) = source.glob("*.feedbax")
    store = json.loads(declaration.read_text())["store"]
    with tempfile.TemporaryDirectory(prefix="compile-profile-") as scratch:
        root = Path(scratch)
        shutil.copytree(source, root / source.name, ignore=lambda folder, _: {store} if Path(folder) == source else set())
        folders = ProjectFolderService(root / "home", registries)
        project_id = folders.open_native_folder(root / source.name)[0].snapshot.project_id
        yield lambda: folders.read_plan(project_id, revision=None).plan


def _measure(mode: str, source: Source, step: str | None) -> dict:
    from contextlib import nullcontext
    import gc
    from time import perf_counter, process_time, thread_time

    from feedbax.planner.compile_counts import UNDIGESTED, Derivation, counting, distinct_arguments
    from feedbax.planner.project_plan import _Compiler

    with _reader(source) as read:
        derivations = {
            "timed": TIMED, "counted": tuple(Derivation(name, distinct_arguments) for name in COUNTED),
        }.get(mode)
        steps: dict[str, float] = {}
        counted: list = []
        if step is not None:
            # The step's own time is reported per step; the timer would name the wrapper below.
            if derivations is TIMED:
                derivations = tuple(name for name in TIMED if name != f"{_PLAN}:_Compiler.compile_step")
            compile_step = _Compiler.compile_step

            def compile_one(compiler, variant, name, active):
                watched = counting(*derivations) if name == step and derivations is not None else nullcontext(None)
                with watched as counts:
                    started = thread_time()
                    runs = compile_step(compiler, variant, name, active)
                    steps[f"{variant}/{name}"] = thread_time() - started
                if counts is not None:
                    counted.append(counts)
                return runs

            _Compiler.compile_step = compile_one
            _Compiler.order = lambda compiler: tuple(
                (variant, step) for variant, project in compiler.variants.items() if step in project.steps
            )
        if mode == "uncollected":
            gc.disable()
        # The hook watches every deep copy once entered, so the first-read times are taken without it.
        whole = counting(*derivations) if derivations is not None and step is None else nullcontext(None)
        with whole as counts, _collections() as collections:
            wall, cpu, retired = perf_counter(), process_time(), _instructions()
            plan = read()
            wall, cpu = perf_counter() - wall, process_time() - cpu
            instructions = None if retired is None else _instructions() - retired
        if counted:
            (counts,) = counted
    measured = {
        "wall": wall, "cpu": cpu, "instructions": instructions, "collecting": sum(collections),
        "longest_collection": max(collections, default=0.0), "peak": _peak_memory(),
        "rows": len(plan.rows), "requests": len(plan.requests), "steps": steps,
    }
    if counts is None:
        return measured
    return measured | {
        "deepcopies": counts.deepcopies, "deep_model_copies": counts.deep_model_copies,
        "derivations": {
            name: {
                "calls": count.calls, "seconds": count.seconds,
                "distinct": len(count.inputs.keys() - {UNDIGESTED}), "undigested": count.inputs[UNDIGESTED],
            }
            for name, count in counts.derivations.items()
        },
    }


def _report(timed: dict[str, dict], counted: dict) -> None:
    collected, uncollected = timed["collected"], timed["uncollected"]
    print(f"\n{collected['rows']} rows, {collected['requests']} requests")
    for measured, name, note in (
        (collected, "First read_plan", "collection as Feedbax sets it"), (uncollected, "", "collection off"),
    ):
        retired = measured["instructions"]
        giga = f"{retired / 1e9:8.2f} G instructions" if retired is not None else ""
        print(f"{name:17s} {measured['wall']:6.2f} s wall  {measured['cpu']:6.2f} s CPU  {giga}   ({note})")
        print(
            f"{'':17s} {measured['collecting']:6.2f} s collecting, {measured['longest_collection']:.2f} s the longest; "
            f"peak memory {measured['peak'] / 1e6:.0f} MB"
        )
    print(f"{'':17s} {timed['timed']['wall']:6.2f} s wall   (with the timers below)")
    if collected["steps"]:
        print(f"\n{'Own thread CPU per step':55s} {'collected':>9s} {'off':>8s}")
        for name, seconds in sorted(collected["steps"].items(), key=lambda item: -item[1]):
            print(f"{name:55s} {seconds:9.2f} {uncollected['steps'][name]:8.2f}")
    print(f"\n{'Inclusive time':55s} {'calls':>9s} {'seconds':>8s}")
    for name, count in sorted(timed["timed"]["derivations"].items(), key=lambda item: -item[1]["seconds"]):
        print(f"{name:55s} {count['calls']:9d} {count['seconds']:8.2f}")
    print(f"\n{'Repeated work':55s} {'calls':>9s} {'distinct':>9s}")
    for name, count in sorted(counted["derivations"].items(), key=lambda item: -item[1]["calls"]):
        undigested = f"  ({count['undigested']} calls not digestible)" if count["undigested"] else ""
        print(f"{name:55s} {count['calls']:9d} {count['distinct']:9d}{undigested}")
    print(f"{'copy.deepcopy (outermost)':55s} {counted['deepcopies']:9d}")
    print(f"{'model_copy(deep=True) (outermost)':55s} {counted['deep_model_copies']:9d}")


def _report_added(sizes: dict[str, dict]) -> None:
    """What one row of each kind in `ADDED` costs: the larger project less `SMALL_FIXTURE`, over the rows added."""
    small = sizes.pop("")
    print(f"\n{'One more Evaluate row and its Analyze row':55s} {'G instr':>9s} {'ms CPU':>8s}")
    for name, large in sizes.items():
        rows = prod(ADDED[name]) - prod(SMALL_FIXTURE)
        giga = "" if small["instructions"] is None else f"{(large['instructions'] - small['instructions']) / rows / 1e9:.3f}"
        print(f"{name:55s} {giga:>9s} {(large['cpu'] - small['cpu']) / rows * 1000:8.1f}")


if __name__ == "__main__":
    sys.exit(main())
