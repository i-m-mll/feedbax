"""Measure what a project's compiles keep in memory, and what collecting it costs.

    uv run python -m scripts.compile_memory [PROJECT_FOLDER | --fixture STEPS ENTRIES SEEDS MASSES]
    uv run python -m scripts.compile_memory [...] --edits N [--edit FILE MEMBER] [--collect]

The first form reads the plan once, as `scripts/compile_profile.py` does, and reports what the read keeps: the objects
the garbage collector tracks by class, the models and how many distinct contents they have, the instructions retired,
the time of one full collection, and a digest of the request ids, which two checkouts must agree on.

The second form reads the plan in a backend's folder service, then again after each of N saved edits, and reports the
garbage collections of the edits by generation, their longest, and the memory and tracked objects after every 10 edits.
Each edit writes a new number at MEMBER, a dotted path in the project's FILE; the fixture needs no `--edit`. With
`--collect`, garbage is collected before each of those measures, so that they show what is kept alone. `memory_MB` is
what the system charges the process, which includes freed pages it has not taken back; `in_use_MB` is what is
allocated. Run with `PYTHONMALLOC=malloc`, so that the second counts Python's small objects too.

The folder is copied without its saved results, and nothing is written to it. It runs in this process, so run it with
the project's own interpreter and this checkout on `PYTHONPATH`. Instructions hardly change with the machine's load;
compare times only between alternating runs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from time import perf_counter, sleep

from scripts.compile_profile import FIXTURE, Source, _instructions, _peak_memory, _reader

_EVERY = 10
"""The edits between two measures of memory."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, nargs="?")
    parser.add_argument("--fixture", type=int, nargs=4, default=FIXTURE)
    parser.add_argument("--edits", type=int)
    parser.add_argument("--edit", nargs=2, metavar=("FILE", "MEMBER"))
    parser.add_argument("--collect", action="store_true")
    arguments = parser.parse_args()
    source: Source = arguments.project.resolve() if arguments.project is not None else tuple(arguments.fixture)
    if arguments.edits is None:
        measured = _read_once(source)
    else:
        if isinstance(source, Path) and arguments.edit is None:
            parser.error("--edits on a project folder needs --edit FILE MEMBER")
        measured = _read_after_edits(source, arguments.edits, arguments.edit, arguments.collect)
    print(json.dumps(measured))
    return 0


def _billions(instructions: int | None) -> float | None:
    return None if instructions is None else round(instructions / 1e9, 2)


def _retired_since(start: int | None) -> int | None:
    return None if start is None else _instructions() - start


def _read_once(source: Source) -> dict:
    from pydantic import BaseModel

    from feedbax.contracts.identity import content_key

    with _reader(source) as read:
        gc.collect()
        before = {id(value) for value in gc.get_objects()}
        started = _instructions()
        plan = read()
        instructions = _retired_since(started)
        gc.collect()
        started = perf_counter()
        gc.collect()
        collection = perf_counter() - started
        kept = [value for value in gc.get_objects() if id(value) not in before]
        models = [value for value in kept if isinstance(value, BaseModel)]
        return {
            "instructions_G": _billions(instructions), "peak_MB": round(_peak_memory() / 1e6),
            "full_collection_s": round(collection, 3), "tracked": len(kept),
            "classes": dict(Counter(type(value).__name__ for value in kept).most_common(15)),
            "models": len(models), "contents": len({content_key(model) for model in models}),
            "requests": len(plan.requests), "request_ids": sha256(json.dumps(sorted(plan.requests)).encode()).hexdigest(),
        }


@contextmanager
def _collections() -> Iterator[list[list[float]]]:
    """The seconds of each garbage collection in the block, by generation."""
    seconds: list[list[float]] = [[], [], []]
    started = 0.0

    def seen(phase: str, info: dict) -> None:
        nonlocal started
        if phase == "start":
            started = perf_counter()
        else:
            seconds[info["generation"]].append(perf_counter() - started)

    gc.callbacks.append(seen)
    try:
        yield seconds
    finally:
        gc.callbacks.remove(seen)


def _footprint() -> int | None:
    """The memory this process is charged with now, in bytes, where the system tells it."""
    if sys.platform != "darwin":
        return None
    import ctypes

    # `ri_phys_footprint` is the 8th counter of `rusage_info_v4`; see `compile_profile._instructions`.
    usage = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)):
        raise OSError("proc_pid_rusage failed")
    return usage[2 + 7]


def _in_use() -> int | None:
    """The bytes allocated from the system's allocator and not freed, where it tells."""
    if sys.platform != "darwin":
        return None
    import ctypes

    # `malloc_statistics_t`: blocks_in_use, size_in_use, max_size_in_use, size_allocated; no zone is all of them.
    statistics = (ctypes.c_size_t * 4)()
    ctypes.CDLL(None).malloc_zone_statistics(None, ctypes.byref(statistics))
    return statistics[1]


def project_copy(source: Path, root: Path) -> Path:
    """A copy of project folder ``source`` in ``root``, without its saved results."""
    (declaration,) = source.glob("*.feedbax")
    store = json.loads(declaration.read_text())["store"]
    return Path(shutil.copytree(
        source, root / source.name, ignore=lambda at, _: {store} if Path(at) == source else set(),
    ))


def number_edit(file: Path, member: Sequence[str | int]) -> Callable[[int], None]:
    """What saves the edit of a given number: it writes a new number at ``member``, the keys and places that lead
    to it in ``file``, and returns once this process has heard of the change."""
    from feedbax.file_feed import process_files

    content = json.loads(file.read_text())
    at = content
    for part in member[:-1]:
        at = at[part]
    first = at[member[-1]]

    def save(number: int) -> None:
        at[member[-1]] = first + (number if isinstance(first, int) else number / 65536)
        files, follower = process_files()
        names = [str(file), str(file.parent.resolve() / file.name)]
        with files.handle() as handle:
            handle.read(names)
            file.write_text(json.dumps(content, indent=2))
            _, cursor = handle.read(set(names))
        assert follower.delivered(cursor, 30)

    return save


def _open(source: Source, root: Path, edit: tuple[str, str] | None) -> tuple[Path, Callable[[int], None]]:
    """A copy of ``source`` in ``root``, and what saves its edit of a given number."""
    if isinstance(source, Path):
        assert edit is not None
        folder = project_copy(source, root)
    else:
        from tests.support.compile_projects import many_models
        from tests.support.saved_project import save_project

        folder, edit = save_project(root / "many", many_models(*source)), ("steps/evaluate-0.json", "sweep.axes.mass.values.0")
    return folder, number_edit(
        folder / edit[0], [int(part) if part.isdigit() else part for part in edit[1].split(".")],
    )


def _read_after_edits(source: Source, edits: int, edit: tuple[str, str] | None, collect: bool) -> dict:
    from feedbax.application.composition import load_application
    from feedbax.web.services.project_folder import ProjectFolderService

    def quiet() -> None:
        while any(thread.name == "compile-session" for thread in threading.enumerate()):
            sleep(0.02)

    registries = load_application().bundle
    with tempfile.TemporaryDirectory(prefix="compile-memory-") as scratch:
        folder, save = _open(source, Path(scratch), edit)
        folders = ProjectFolderService(Path(scratch) / "home", registries)
        project = folders.open_native_folder(folder)[0].snapshot.project_id
        runs = len(folders.read_plan(project, revision=None).plan.runs)
        quiet()
        memory, in_use, tracked, waits = {}, {}, {}, []
        with _collections() as collections:
            started = _instructions()
            for number in range(1, edits + 1):
                save(number)
                asked = perf_counter()
                read = folders.read_plan(project, revision=folders.read(project).revision).plan
                waits.append(perf_counter() - asked)
                assert len(read.runs) == runs
                del read
                quiet()
                if number == 1 or number % _EVERY == 0:
                    if collect:
                        gc.collect()
                    footprint = _footprint()
                    allocated = _in_use()
                    memory[number] = None if footprint is None else round(footprint / 1e6)
                    in_use[number] = None if allocated is None else round(allocated / 1e6, 1)
                    tracked[number] = len(gc.get_objects())
            instructions = _retired_since(started)
        waits.sort()
        return {
            "instructions_G": _billions(instructions), "peak_MB": round(_peak_memory() / 1e6),
            "collecting_s": [round(sum(each), 2) for each in collections],
            "collections": [len(each) for each in collections],
            "longest_s": [round(max(each, default=0.0), 2) for each in collections],
            "wait_median_s": round(waits[len(waits) // 2], 2), "wait_longest_s": round(waits[-1], 2),
            "memory_MB": memory, "in_use_MB": in_use, "tracked": tracked,
        }


if __name__ == "__main__":
    status = main()
    sys.stdout.flush()
    # The folder service's threads outlive the measure.
    os._exit(status)
