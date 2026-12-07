"""Profile a project's first plan compile: its time, its compiler functions' times, and its repeated work.

    uv run python scripts/compile_profile.py PROJECT_FOLDER

Each measurement opens a copy of the folder without its saved results in a new process, with this checkout's
Feedbax on the project's own interpreter (its uv project's `.venv`, else this one), and reads the plan once:

- the first `read_plan`, wall and CPU, with garbage collection as Feedbax sets it and with collection off;
- inclusive direct times of `TIMED`;
- calls and distinct inputs of each of `COUNTED`, and deep copies, from `feedbax.planner.compile_counts`.

The count process runs beside the timed ones: what it counts does not depend on time. No sampler or cProfile is used:
cProfile inflates this workload 2.7 times and unevenly.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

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
    "feedbax.expression_compile:_compile_expression",
    "feedbax.contracts.expression_check:check",
    "feedbax.compiler.set_fields:lower_trial_sets",
    "feedbax.compiler.resolution:resolve_graph_parameters",
    "feedbax.tasks.document:compile_task",
    "feedbax.objectives.document:compile_objective",
    "feedbax.contracts.canonical_json:canonical_json_v2_bytes",
    "feedbax.compiler.model_document:lower_model_document",
    "feedbax.compiler.model_attachment:lower_evaluate_attachments",
    f"{_PLAN}:_Compiler.evaluate_model_variation",
)
"""Compiler functions timed, outermost call inclusive."""

COUNTED = (
    "feedbax.contracts.canonical_json:canonical_json_v2_bytes",
    "feedbax.contracts.expression_text:parse_stored_expression",
    "feedbax.contracts.expression_text:_parsed_stored_text",
    "feedbax.contracts.expression_check:_check",
    "feedbax.expression_compile:_compile_expression",
    "feedbax.contracts.model_address:ModelAddress.to_text",
    "feedbax.contracts.stored_members:project_member",
    "feedbax.component_registry.registry:ComponentRegistry.resolve_component_spec",
    "feedbax.expression_compile:compile_expression",
    "feedbax.contracts.project:apply_differences",
    "feedbax.contracts.project:check_typed_payload",
    "feedbax.execution.trial_resolution:_content",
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
)
"""Derivations whose calls and distinct inputs are counted."""

_MODES = ("collected", "uncollected", "timed", "counted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, help="A project folder; its saved results are not copied.")
    parser.add_argument("--measure", choices=_MODES, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    project = arguments.project.resolve()
    if arguments.measure is not None:
        print(json.dumps(_measure(arguments.measure, project)))
        return 0
    interpreter = _interpreter(project)
    print(f"Feedbax {_CHECKOUT}, Python {interpreter}, project {project}")
    with ThreadPoolExecutor(2) as pool:
        counted = pool.submit(_child, interpreter, "counted", project)
        timed = {mode: _child(interpreter, mode, project) for mode in ("collected", "uncollected", "timed")}
        _report(timed, counted.result())
    return 0


def _interpreter(project: Path) -> Path:
    from feedbax.project_environment import environment_root

    root = environment_root(project)
    if root is not None and (candidate := root / ".venv" / "bin" / "python").exists():
        return candidate
    return Path(sys.executable)


def _child(interpreter: Path, mode: str, project: Path) -> dict:
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    environment["PYTHONPATH"] = os.pathsep.join((str(_CHECKOUT), *filter(None, [environment.get("PYTHONPATH")])))
    done = subprocess.run(
        [str(interpreter), __file__, "--measure", mode, str(project)],
        env=environment, capture_output=True, text=True, timeout=600, check=False,
    )
    if done.returncode:
        raise RuntimeError(f"The {mode} measurement failed:\n{done.stderr}")
    return json.loads(done.stdout.splitlines()[-1])


def _measure(mode: str, project: Path) -> dict:
    from contextlib import nullcontext
    import gc
    from time import perf_counter, process_time

    from feedbax.application.composition import load_application
    from feedbax.planner.compile_counts import UNDIGESTED, Derivation, counting, distinct_arguments
    from feedbax.web.services.project_folder import ProjectFolderService

    (declaration,) = project.glob("*.feedbax")
    store = json.loads(declaration.read_text())["store"]
    with tempfile.TemporaryDirectory(prefix="compile-profile-") as scratch:
        root = Path(scratch)
        shutil.copytree(project, root / project.name, ignore=lambda folder, _: {store} if Path(folder) == project else set())
        bundle = load_application().bundle
        folders = ProjectFolderService(
            root / "home", operations=bundle.operations, components=bundle.components,
            functions=bundle.expression_functions, python_tasks=bundle.python_tasks,
            training_methods=bundle.training_methods, figure_templates=bundle.figure_templates,
        )
        project_id = folders.open_native_folder(root / project.name)[0].snapshot.project_id
        derivations = {
            "timed": TIMED, "counted": tuple(Derivation(name, distinct_arguments) for name in COUNTED),
        }.get(mode)
        if mode == "uncollected":
            gc.disable()
        # The hook watches every deep copy once entered, so the first-read times are taken without it.
        with counting(*derivations) if derivations is not None else nullcontext(None) as counts:
            wall, cpu = perf_counter(), process_time()
            plan = folders.read_plan(project_id, revision=None).plan
            wall, cpu = perf_counter() - wall, process_time() - cpu
    measured = {"wall": wall, "cpu": cpu, "rows": len(plan.rows), "requests": len(plan.requests)}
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
    print(f"First read_plan   {collected['wall']:6.2f} s wall  {collected['cpu']:6.2f} s CPU   (collection as Feedbax sets it)")
    print(f"                  {uncollected['wall']:6.2f} s wall  {uncollected['cpu']:6.2f} s CPU   (collection off)")
    print(f"                  {timed['timed']['wall']:6.2f} s wall                    (with the timers below)")
    print(f"\n{'Inclusive time':55s} {'calls':>9s} {'seconds':>8s}")
    for name, count in sorted(timed["timed"]["derivations"].items(), key=lambda item: -item[1]["seconds"]):
        print(f"{name:55s} {count['calls']:9d} {count['seconds']:8.2f}")
    print(f"\n{'Repeated work':55s} {'calls':>9s} {'distinct':>9s}")
    for name, count in sorted(counted["derivations"].items(), key=lambda item: -item[1]["calls"]):
        undigested = f"  ({count['undigested']} calls not digestible)" if count["undigested"] else ""
        print(f"{name:55s} {count['calls']:9d} {count['distinct']:9d}{undigested}")
    print(f"{'copy.deepcopy (outermost)':55s} {counted['deepcopies']:9d}")
    print(f"{'model_copy(deep=True) (outermost)':55s} {counted['deep_model_copies']:9d}")


if __name__ == "__main__":
    sys.exit(main())
