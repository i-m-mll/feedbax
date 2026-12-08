"""Measure how a RunPod GPU's SISU throughput changes with the number of SISU Trains it runs at once.

Billable: it opens one RunPod machine within a machine budget the owner granted in Studio. Run it only with the
owner's approval, never unattended, and never as part of a test suite. ``--quote`` prints the quote and stops before
any approval.

The subject is rlrmp3's SISU Train step (``hold-adversary``) at the first of its listed combinations, with 8 runs that
differ only in ``seed``, an update count they cannot reach and a sparse checkpoint rule. It runs in a throwaway copy:
a clone of the project's committed repository, its lock moved to the Feedbax that Studio runs, the step rewritten,
every other Train cut to a few updates, and committed. Before quoting, the script makes on This Mac the results the
step reads (the nominal Train and its calibration), which a machine cannot run in the same approval; their values
differ from the project's, and the step's work per update does not. The copy is left in place and its path printed:
deleting a folder Studio has opened stops Studio's service, closing every window. The project is only read.

One approval opens the machine and admits every run. The script waits until every run has published its first update
and reports the compile time once: from when the machine is first seen open to when every run is first seen to have
published. Rates exclude it, and every wait between points: a run's rate is its updates per second between its first
and last change of reported progress within a point, the first report at a point being discarded.

The points are 8, 4, 2 and 1 runs at once, reached by stopping runs through Studio's Stop, the run with seed
``--last-seed`` last. At each the script measures until every remaining run has advanced ``updates`` updates past its
discarded first report: three reports at Studio's 16-update progress. Between two points whose run counts differ by
two or more (8 and 4, 4 and 2) it passes through the midpoint (6, 3) and reads it until every run has advanced
``probe`` updates. When the per-run rate there differs from the point above it by more than ``bend``, the curve bends
inside that interval, and the midpoint is measured like any point; otherwise the short reading is reported, marked
``probe``, and the ladder goes on. At each point it also samples the machine's GPU utilization and memory and its load
over SSH, unless ``--no-sample``.

A run that ends without the script's Stop is recorded (its run, seed, last update, time and error line), dropped,
and listed beside the table; a point it interrupts is read again with the runs left, and a later point with more
runs than are left is measured at the runs left. After such a failure the last remaining run is kept to update
``extend`` before the end, unless the machine closes first. The measurement aborts on the script's own errors, a run
that does not advance for ``stall`` seconds, no runs left, or an approval that would commit more than
``--spend-limit``. The machine is closed on every exit path. Results are discarded: no number from them is a
training result.

``--here`` measures the same prepared copy on This Mac instead, at 4, 2 and 1 runs at once, with the same table and
the compile from admission; it opens no machine and spends nothing.

Exit 0 when the ladder completed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import tomllib
import traceback
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from feedbax.contracts.jobs import LOCAL_TARGET_ID, RunPodMachine
from scripts.remote_studio import (
    TERMINAL, Interrupted, Machines, OpeningFailed, Studio, StudioFailed, TrainsUnconfirmed, close_sessions,
    commit_argument, installed_control, installed_studio, open_window, opening_timeline, preflight, runpod_machines,
    signals_tear_down,
)

UNREACHABLE_UPDATES = 10_000_000
SPARSE_CHECKPOINTS = 1_000_000
LADDER = (8, 4, 2, 1)
SISU_PROJECT = Path("/Users/mll/dev/rlrmp3/project")
SISU_STEP = "hold-adversary"
MACHINE_MAXIMUM_MICROUSD = 400_000
"""The most the machine may spend."""
MACHINE_MINIMUM_SECONDS = 15 * 60
"""Opening about 4 minutes, the concurrent compile up to about 5, the ladder about 4 if the GPU runs 8 SISU runs as
fast as one, and closing about 1. If 8 runs saturate the GPU the ladder takes about 18 minutes; a machine whose
maximum ends sooner closes during the ladder, after the points measured so far are logged."""
SEED = 20261207
LAST_SEED = "20261213"
"""The seed whose run failed with CUDA_ERROR_ILLEGAL_ADDRESS on an A40 on 7 December (session af8095a6, run
ca42bb8f, seed-6), kept to the end so that it runs alone at 1."""
HERE_LADDER = (4, 2, 1)
"""Runs at once on This Mac, whose Host runs up to 4 compute jobs at once."""
UPSTREAM_UPDATES = 20
"""Updates of each Train the measured step reads through its inputs, made on This Mac before quoting."""


def _training_layer(layer: str, updates: int, every: int) -> dict[str, Any]:
    """A delta layer setting ``updates`` updates and a checkpoint every ``every``, over whatever a base step set."""
    paths = {"training_config.n_batches": updates, "training_config.checkpoints": [{"every": every}]}
    return {
        "layer_id": layer,
        "patches": [{"path": path, "value": value} for path, value in paths.items()],
        "acknowledges_ancestor_paths": list(paths),
    }


def measured_step(step: Mapping[str, Any], *, runs: int, updates: int, every: int) -> dict[str, Any]:
    """``step`` with ``runs`` runs that differ only in ``seed``, ``updates`` updates and a checkpoint every
    ``every``. A step with its own sweep is fixed at the first of its listed combinations: each value's patches
    become part of the step and each input it sweeps reads only that value's source, so ``seed`` is the one axis.

    Seed as the one axis keeps run labels ASCII: Studio joins the names of several axes' values with " · ", and a
    quote with a non-ASCII label is refused until [issue:3b265e8] is deployed. Once it is, keep the step's own axes."""
    seeds = {
        f"seed-{index}": {"label": str(SEED + index), "patches": {"seed": {"value": SEED + index, "op": "add"}}}
        for index in range(runs)
    }
    axes = (step.get("sweep") or {}).get("axes") or {}
    combination = (step.get("sweep") or {}).get("combination")
    manual = combination.get("manual") if isinstance(combination, dict) else None
    if axes and not manual:
        raise ValueError("A swept step is measured at the first of its listed combinations, and this one lists none.")
    first = manual[0] if manual else {}
    layer = _training_layer("packing", updates, every)
    inputs = dict(step.get("inputs", {}))
    for axis, value in first.items():
        if (name := axes[axis].get("input")) is not None:
            inputs[name] = [item for item in inputs[name] if item["step"] == value.split("/", 1)[0]]
            continue
        for path, patch in axes[axis]["values"][value].get("patches", {}).items():
            layer["patches"].append({"path": path, **patch})
            layer["acknowledges_ancestor_paths"].append(path)
    measured = dict(step) | {
        "deltas": [*step.get("deltas", []), layer], "sweep": {"axes": {"seed": {"label": "Seed", "values": seeds}}},
    }
    return measured | {"inputs": inputs} if inputs else measured


def _git(directory: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), *arguments], check=True, capture_output=True, text=True, timeout=60,
    ).stdout.strip()


def shortened(step: Mapping[str, Any], updates: int) -> dict[str, Any]:
    """``step`` with ``updates`` updates and a checkpoint at the last."""
    return dict(step) | {"deltas": [*step.get("deltas", []), _training_layer("packing-upstream", updates, updates)]}


def copy_subject(project: Path, workdir: Path, step: str, runs: int, feedbax: str) -> Path:
    """A throwaway copy of the project at ``project`` in which ``step`` is measured with ``runs`` runs, its lock naming
    the Feedbax commit ``feedbax``; the copy's project folder.

    The copy clones the project's committed repository, so uncommitted changes there are not measured. Every other
    Train step is cut to ``UPSTREAM_UPDATES`` updates, so that the results ``step`` reads can be made on This Mac in
    minutes (``prepare``). The machine installs the Feedbax the lock names from its Git source, so ``feedbax`` must be
    pushed there.

    A copy already in ``workdir`` is reused when it is this one: made from the project's current commit, for the
    same step, runs and Feedbax, with a clean checkout. Any other content of ``workdir`` is refused."""
    project = project.resolve()
    top = Path(_git(project, "rev-parse", "--show-toplevel"))
    clone = workdir / top.name
    folder = clone / project.relative_to(top)
    if clone.exists():
        _reusable(clone, folder, top, step, runs, feedbax)
        return folder
    if workdir.exists() and any(workdir.iterdir()):
        raise StudioFailed(f"{workdir} holds something other than a copy of {top.name}.")
    workdir.mkdir(parents=True, exist_ok=True)
    _git(workdir, "clone", "--quiet", str(top), str(clone))
    _lock_feedbax(clone / "pyproject.toml", feedbax)
    for path in (folder / "steps").glob("*.json"):
        document = json.loads(path.read_text())
        if path.stem == step:
            document = measured_step(document, runs=runs, updates=UNREACHABLE_UPDATES, every=SPARSE_CHECKPOINTS)
        elif document.get("kind") == "train":
            document = shortened(document, UPSTREAM_UPDATES)
        else:
            continue
        path.write_text(json.dumps(document, indent=2))
    _git(clone, "add", "--all")
    _git(clone, "commit", "--quiet", "--message", _copy_message(step, runs, feedbax))
    return folder


def _lock_feedbax(pyproject: Path, feedbax: str) -> None:
    """Source Feedbax for every group from the Git source of the ``remote`` group, at ``feedbax``, and relock.

    A machine syncs with ``--locked``, which reads the metadata of every source the lock names, including a path
    source of a group it does not install; a checkout on this Mac is absent there, so the copy names none."""
    text = pyproject.read_text()
    sources = tomllib.loads(text)["tool"]["uv"]["sources"]["feedbax"]
    (git,) = [source["git"] for source in sources if source.get("group") == "remote"]
    written = re.search(r"^feedbax = \[\n(?:    \{.*\},\n)+\]\n", text, flags=re.MULTILINE)
    if written is None:
        raise StudioFailed(f"{pyproject} lists its Feedbax sources in a form this script does not rewrite.")
    pyproject.write_text(text.replace(written.group(0), f'feedbax = {{ git = "{git}", rev = "{feedbax}" }}\n'))
    subprocess.run(["uv", "lock", "--quiet"], cwd=pyproject.parent, check=True, timeout=300)
    # Studio's service builds Feedbax from Git without this shell's PATH, where Git cannot reach git-lfs for
    # Feedbax's submodule; syncing here builds it into uv's cache first ([issue:0db40e1]).
    subprocess.run(["uv", "sync", "--locked", "--quiet"], cwd=pyproject.parent, check=True, timeout=600)
    if "editable+" in (lock := (pyproject.parent / "uv.lock").read_text()) or 'path = "' in lock:
        raise StudioFailed(f"{pyproject.parent / 'uv.lock'} still names a path source.")


def _copy_message(step: str, runs: int, feedbax: str) -> str:
    return f"Measure {step} at {runs} runs on Feedbax {feedbax[:12]}"


def _reusable(clone: Path, folder: Path, top: Path, step: str, runs: int, feedbax: str) -> None:
    """Refuse a copy that is not the one ``copy_subject`` would make now."""
    if _git(clone, "status", "--porcelain"):
        raise StudioFailed(f"The copy at {clone} has uncommitted changes.")
    if _git(clone, "log", "-1", "--format=%B") != _copy_message(step, runs, feedbax):
        raise StudioFailed(f"The copy at {clone} measures something else: {_git(clone, 'log', '-1', '--format=%s')}.")
    if _git(clone, "rev-parse", "HEAD~1") != _git(top, "rev-parse", "HEAD"):
        raise StudioFailed(f"The copy at {clone} was made from an earlier commit of {top}.")
    expected = measured_step(
        json.loads((top / folder.relative_to(clone) / "steps" / f"{step}.json").read_text()),
        runs=runs, updates=UNREACHABLE_UPDATES, every=SPARSE_CHECKPOINTS,
    )
    if "editable+" in (clone / "uv.lock").read_text():
        raise StudioFailed(f"The copy at {clone} locks Feedbax from a path, which a machine cannot sync.")
    if json.loads((folder / "steps" / f"{step}.json").read_text()) != expected:
        raise StudioFailed(f"The copy at {clone} was made by another version of this script.")


def upstream(folder: Path, step: str) -> list[tuple[str, str]]:
    """The input rows, as (step, row), that the first listed combination of ``step`` in the project at ``folder``
    reads; read from the project, since the copy's step no longer lists combinations."""
    document = json.loads((folder / "steps" / f"{step}.json").read_text())
    axes = document["sweep"]["axes"]
    first = document["sweep"]["combination"]["manual"][0]
    return [tuple(value.split("/", 1)) for axis, value in first.items() if "input" in axes[axis]]


def prepare(studio: Studio, project: str, step: str, inputs: Sequence[tuple[str, str]], *, log: Callable[[str], None],
            seconds: float = 1800) -> None:
    """Make on This Mac the results ``inputs`` and the Trains they read, so that ``step`` can be quoted alone."""
    if not inputs:
        return
    revision = studio.revision(project)
    (variant,) = studio.variants(project, revision)
    keys = [{"variant": variant, "step": name, "row": row} for name, row in inputs]
    body: dict[str, Any] = {"revision": revision, "run_keys": keys, "target": "local"}
    try:
        submission = studio.run(project, body | {"token": uuid4().hex})
    except TrainsUnconfirmed as refusal:
        log(f"Running on This Mac first: {', '.join(key['step'] for key in refusal.run_keys)} and what they feed.")
        submission = studio.run(project, body | {"token": uuid4().hex, "start_trains": refusal.run_keys})
    jobs = {item["job_id"] for item in submission["items"] if item.get("job_id")}
    started = time.monotonic()

    def ended() -> bool | None:
        listed = [job for job in studio.jobs(project) if job["job_id"] in jobs]
        if failed := [job for job in listed if job["status"] in TERMINAL and job["status"] != "succeeded"]:
            raise StudioFailed(f"Preparing on This Mac: {failed[0].get('label')} ended {failed[0]['status']}: "
                               f"{failed[0].get('reason')}")
        return True if len(listed) == len(jobs) and all(job["status"] == "succeeded" for job in listed) else None

    if ended():
        log(f"The {len(jobs)} input results are already made.")
        return
    deadline = time.time_ns() // 1_000_000 + int(seconds * 1000)
    studio.wait("the inputs made on This Mac", ended, until_ms=lambda: deadline)
    log(f"Made {len(jobs)} input results on This Mac in {time.monotonic() - started:.0f} s.")


@dataclass(frozen=True)
class PointTiming:
    updates: int = 48
    """Updates every run advances at a measured point after its discarded first report: three reports at Studio's
    16-update progress."""
    probe: int = 32
    """Updates every run advances at a midpoint's short reading."""
    bend: float = 0.25
    """The change of per-run rate from the point above beyond which a midpoint is measured in full."""
    stall: float = 300
    """Seconds a run may go without advancing, compile excluded."""
    extend: int = 300
    """After a run has failed, the update the last remaining run is kept to before the end."""


@dataclass(frozen=True)
class Sample:
    """What the machine reported once during a point."""

    gpu_utilization: float
    gpu_memory_mib: float
    gpu_total_mib: float
    process_memory_mib: tuple[float, ...]
    load: float
    cpus: int


SAMPLE_COMMAND = (
    "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits; echo ---; "
    "nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits; echo ---; "
    "cut -d' ' -f1 /proc/loadavg; nproc"
)


def parse_sample(text: str) -> Sample:
    gpu, processes, host = text.split("---\n")
    utilization, used, total = (float(part) for part in gpu.strip().split(","))
    load, cpus = host.split()
    return Sample(
        utilization, used, total, tuple(float(line) for line in processes.split() if line.strip()), float(load), int(cpus),
    )


def rate(seen: Sequence[tuple[float, int]]) -> float:
    """Updates per second between the first and the last change of reported progress."""
    (start, first), (end, last) = seen[1], seen[-1]
    return (last - first) / (end - start)


@dataclass(frozen=True)
class Point:
    slots: int
    rates: tuple[float, ...]
    updates: int
    """The fewest updates any run advanced."""
    seconds: float
    samples: tuple[Sample, ...]
    probe: bool = False

    @property
    def per_run(self) -> float:
        return statistics.mean(self.rates)

    @property
    def aggregate(self) -> float:
        return sum(self.rates)

    def line(self) -> str:
        cells = [
            f"{self.slots:>5}", f"{self.aggregate:>9.2f}", f"{self.per_run:>8.2f}",
            f"{min(self.rates):>6.2f}-{max(self.rates):<6.2f}", f"{self.updates:>7}", f"{self.seconds:>5.0f}",
        ]
        if self.samples:
            cells += [
                f"{statistics.mean(s.gpu_utilization for s in self.samples):>5.0f}",
                f"{max(s.gpu_memory_mib for s in self.samples):>7.0f}/{self.samples[0].gpu_total_mib:<6.0f}",
                f"{max((max(s.process_memory_mib, default=0) for s in self.samples)):>7.0f}",
                f"{statistics.mean(s.load for s in self.samples):>5.1f}/{self.samples[0].cpus}",
            ]
        return " ".join(cells) + ("  probe" if self.probe else "")


HEADER = "slots aggregate  per-run  min-max       updates    s  gpu%  mem MiB used/total  max/proc  load/cpus"


@dataclass(frozen=True)
class RunFailure:
    """A run that ended without the script's Stop."""

    job_id: str
    seed: str
    update: int | None
    """Its last reported update."""
    at: str
    """When the script saw it end, local time."""
    error: str

    def line(self) -> str:
        update = "-" if self.update is None else str(self.update)
        return f"run {self.job_id[:8]} seed {self.seed} ended at update {update}, seen {self.at}: {self.error}"


def seed_label(job: Mapping[str, Any]) -> str:
    """The run's seed, the last name in its label."""
    return str(job.get("label") or "").rsplit(" · ", 1)[-1]


def error_line(job: Mapping[str, Any]) -> str:
    lines = [line.strip() for line in str(job.get("reason") or job["status"]).splitlines() if line.strip()]
    return lines[-1] if lines else job["status"]


class _RunLost(Exception):
    """A run failed during a point; the point is read again with the runs left."""

    def __init__(self, left: int) -> None:
        self.left = left


def ladder_with_midpoints(ladder: Sequence[int]) -> list[tuple[int, int | None]]:
    """Each point of ``ladder`` after the first, with the midpoint passed on the way to it, if any."""
    return [(low, (high + low) // 2 if high - low >= 2 else None) for high, low in zip(ladder, ladder[1:])]


def quote(studio: Studio, project: str, step: str, runs: int, target: str) -> dict:
    """Quote every run of ``step``, which must have ``runs`` runs, on the machine ``target``."""
    rows = studio.rows(project, step)
    if len(rows) != runs:
        raise StudioFailed(f"Step {step} has {len(rows)} runs, not {runs}.")
    if problems := [row["reason"] for row in rows if row["status"] == "cannot_run"]:
        raise StudioFailed(f"The step cannot be quoted as it stands: {problems[0]}")
    return studio.quote(project, step, target)


@dataclass
class Compile:
    seconds: float
    """From when the venue was first seen open (on This Mac, admission) to when every run was first seen to have
    published its first update: the runs' start and their compile, which they do at the same time."""
    opening: float
    """From approval to when the machine was first seen open; 0 on This Mac."""


@dataclass
class Measure:
    studio: Studio
    machines: Machines | None
    """The provider; ``None`` on This Mac."""
    folder: Path
    step: str
    target: str
    """The machine, or ``LOCAL_TARGET_ID`` for This Mac."""
    sample: Callable[[UUID], Sample] | None
    """Sample the machine over SSH; ``None`` where it has no GPU to sample or cannot be reached."""
    ladder: tuple[int, ...] = LADDER
    spend_limit_microusd: int = 1_000_000
    timing: PointTiming = field(default_factory=PointTiming)
    log: Callable[[str], None] = print
    preflight: Callable[[str], None] | None = None
    last_seed: str | None = None
    """The seed of the run stopped last, so measured alone at 1."""
    sample_seconds: float = 5
    open_seconds: float = 1200
    """How long the venue may take from approval until every run has published its first update."""
    session: UUID | None = None
    compile: Compile | None = None
    points: list[Point] = field(default_factory=list)
    failures: list[RunFailure] = field(default_factory=list)
    failure: str | None = None
    tearing_down: bool = False
    _stop: threading.Event = field(default_factory=threading.Event)
    _project: str | None = None
    _last_update: dict[str, int] = field(default_factory=dict)
    _known: set[str] = field(default_factory=set)

    @property
    def here(self) -> bool:
        return self.target == LOCAL_TARGET_ID

    def _live(self) -> None:
        if self._stop.is_set():
            raise StudioFailed("The measurement is stopping.")

    def _wait[T](self, what: str, read: Callable[[], T | None], *, seconds: float) -> T:
        until = time.time_ns() // 1_000_000 + int(seconds * 1000)

        def live() -> T | None:
            self._live()
            return read()

        return self.studio.wait(what, live, until_ms=lambda: until)

    def _approve(self, project: str, quote: dict) -> UUID:
        spending = self.studio.spending(project)
        if spending is None or spending["mode"] != "budget":
            raise StudioFailed("Studio's machine spending is not a budget.")
        committed = spending["spent_microusd"] + spending["held_microusd"] + quote["ceiling_microusd"]
        if committed > self.spend_limit_microusd:
            raise StudioFailed(f"The approval would commit US${committed / 1e6:.6f}; the limit is "
                               f"US${self.spend_limit_microusd / 1e6:.2f}.")
        self.session = UUID(quote["id"])
        self.log(f"Quote {quote['machine']} ${quote['hourly_microusd'] / 1e6:.2f}/h, ceiling "
                 f"${quote['ceiling_microusd'] / 1e6:.2f}; committed ${committed / 1e6:.4f}.")
        self.session = self.studio.approve(project, quote)
        return self.session

    def _admit_here(self, project: str) -> None:
        """Start the step's first ``ladder[0]`` runs on This Mac."""
        rows = self.studio.rows(project, self.step)[: self.ladder[0]]
        if len(rows) != self.ladder[0]:
            raise StudioFailed(f"Step {self.step} has {len(rows)} runs, not {self.ladder[0]}.")
        self.studio.run(project, {
            "revision": rows[0]["revision"], "run_keys": [row["key"] for row in rows], "target": LOCAL_TARGET_ID,
            "token": uuid4().hex,
        })

    def _runs(self, project: str, known: set[str]) -> dict[str, dict]:
        """The step's runs this measurement admitted."""
        return {
            job["job_id"]: job for job in self.studio.jobs(project)
            if job["kind"] == "train" and job["job_id"] not in known and job.get("stage_id") == self.step
            and (self.here or job["target"].get("session_id") == str(self.session))
        }

    def _observe(self, project: str, known: set[str], stopped: set[str]) -> dict[str, dict]:
        """The runs still measured: not stopped and not failed. A run that ended without the script's Stop is
        recorded as a failure; with no runs left, or a machine that failed to open, the measurement ends."""
        runs = self._runs(project, known)
        failed = {failure.job_id for failure in self.failures}
        for job_id, job in runs.items():
            if job["status"] == "running" and job.get("progress"):
                self._last_update[job_id] = job["progress"]["completed_updates"]
            if job_id not in stopped and job_id not in failed and job["status"] in TERMINAL:
                failure = RunFailure(
                    job_id, seed_label(job), self._last_update.get(job_id), time.strftime("%H:%M:%S"), error_line(job),
                )
                self.failures.append(failure)
                failed.add(job_id)
                self.log(f"FAILED  {failure.line()}")
        if self.session is not None:
            machine = self.studio.sessions(project).get(self.session)
            if machine is not None and (opening := machine.get("opening_failure")):
                raise OpeningFailed(self.session, opening, opening_timeline(machine))
        live = {job_id: job for job_id, job in runs.items() if job_id not in stopped and job_id not in failed}
        if runs and not live:
            raise StudioFailed("No runs are left to measure.")
        return live

    @staticmethod
    def _progress(runs: Mapping[str, dict]) -> dict[str, int]:
        return {
            job_id: job["progress"]["completed_updates"] for job_id, job in runs.items()
            if job["status"] == "running" and job.get("progress")
        }

    def _compile(self, project: str, observe: Callable[[], dict[str, dict]], approved: float) -> Compile:
        """Wait until every run left has published its first update."""
        opened: float | None = approved if self.here else None

        def published() -> bool | None:
            nonlocal opened
            live = observe()
            seen = self._progress(live)
            if opened is None and self.studio.sessions(project).get(self.session, {}).get("state") == "open":
                opened = time.monotonic()
            return True if live and len(seen) == len(live) and min(seen.values()) >= 1 else None

        self._wait("every run's first update", published, seconds=self.open_seconds)
        done = time.monotonic()
        opened = opened if opened is not None else done
        return Compile(done - opened, opened - approved)

    def _read(
        self, read: Callable[[], dict[str, int]], slots: int, updates: int,
        changes: dict[str, list[tuple[float, int]]], samples: list[Sample],
    ) -> None:
        """Extend ``changes`` until every run has advanced ``updates`` updates since its first change."""
        sampled = 0.0
        while True:
            now = time.monotonic()
            progress = read()
            if len(progress) < slots:
                raise _RunLost(len(progress))
            if len(progress) > slots:
                raise StudioFailed(f"{len(progress)} runs report progress at {slots} runs at once.")
            for job_id, completed in progress.items():
                seen = changes.setdefault(job_id, [(now, completed)])
                if seen[-1][1] != completed:
                    seen.append((now, completed))
                elif now - seen[-1][0] > self.timing.stall:
                    raise StudioFailed(f"Run {job_id} did not advance in {self.timing.stall:g} s at {slots} runs.")
            if self.sample is not None and self.session is not None and now - sampled >= self.sample_seconds:
                samples.append(self.sample(self.session))
                sampled = now
            if all(len(seen) > 2 and seen[-1][1] - seen[1][1] >= updates for seen in changes.values()):
                return
            self._stop.wait(self.studio.poll_seconds)
            self._live()

    def _point(self, read: Callable[[], dict[str, int]], slots: int, above: Point | None, *, midpoint: bool) -> Point:
        """The point at ``slots`` runs, read again at fewer if a run fails during it."""
        while True:
            try:
                return self._point_once(read, slots, above, midpoint=midpoint)
            except _RunLost as lost:
                slots = lost.left
                self.log(f"Reading the point again at {slots} runs.")

    def _point_once(
        self, read: Callable[[], dict[str, int]], slots: int, above: Point | None, *, midpoint: bool,
    ) -> Point:
        start = time.monotonic()
        changes: dict[str, list[tuple[float, int]]] = {}
        samples: list[Sample] = []

        def point(probe: bool) -> Point:
            rates = tuple(rate(seen) for seen in changes.values())
            advanced = min(seen[-1][1] - seen[1][1] for seen in changes.values())
            return Point(slots, rates, advanced, time.monotonic() - start, tuple(samples), probe)

        if midpoint and above is not None:
            self._read(read, slots, self.timing.probe, changes, samples)
            reading = point(True)
            if abs(reading.per_run / above.per_run - 1) <= self.timing.bend:
                return reading
            self.log(f"{slots} runs: per-run rate {reading.per_run:.2f}/s against {above.per_run:.2f}/s; measuring it.")
        self._read(read, slots, self.timing.updates, changes, samples)
        return point(False)

    def _order(self, runs: Mapping[str, dict]) -> list[str]:
        """The runs in the order they are kept: the last seed first, then by seed."""
        return sorted(runs, key=lambda job_id: (seed_label(runs[job_id]) != self.last_seed, seed_label(runs[job_id])))

    def _ladder(self, project: str) -> None:
        known = self._known = {job["job_id"] for job in self.studio.jobs(project)}
        approved_at = time.monotonic()
        if self.here:
            self._admit_here(project)
        else:
            self._approve(project, quote(self.studio, project, self.step, self.ladder[0], self.target))
        stopped: set[str] = set()
        observe = partial(self._observe, project, known, stopped)
        read = lambda: self._progress(observe())  # noqa: E731
        self.compile = self._compile(project, observe, approved_at)
        if self.here:
            self.log(f"Compile {self.compile.seconds:.0f} s.")
        else:
            machine = self.studio.sessions(project).get(self.session, {})
            self.log(f"Open {self.compile.opening:.0f} s after approval; compile {self.compile.seconds:.0f} s."
                     f"\nOpening:\n{opening_timeline(machine)}")
        above = self._measure(read, len(observe()), None, midpoint=False)
        for slots, midpoint in ladder_with_midpoints(self.ladder):
            for count, is_midpoint in ((midpoint, True), (slots, False)):
                if count is None:
                    continue
                running = self._order(observe())
                count = min(count, len(running))
                if count == self.points[-1].slots:
                    continue
                self._stop_runs(project, known, stopped, running[count:])
                point = self._measure(read, count, above, midpoint=is_midpoint)
                if not is_midpoint:
                    above = point
        if self.failures:
            self._extend(observe)
        self._stop_runs(project, known, stopped, sorted(observe()))
        if self.session is not None:
            self._wait(f"machine {self.session} closing", lambda: self._closed(project, self.session),
                       seconds=self.timing.stall)

    def _extend(self, observe: Callable[[], dict[str, dict]]) -> None:
        """Keep the last run going to ``timing.extend`` updates, or until it ends or the machine closes."""
        self.log(f"A run failed; keeping the last run to update {self.timing.extend}.")

        def reached() -> bool | None:
            try:
                progress = self._progress(observe())
            except StudioFailed:
                return True
            return True if not progress or max(progress.values()) >= self.timing.extend else None

        self._wait(f"the last run's update {self.timing.extend}", reached, seconds=self.open_seconds)

    def _measure(self, read: Callable[[], dict[str, int]], slots: int, above: Point | None, *, midpoint: bool) -> Point:
        point = self._point(read, slots, above, midpoint=midpoint)
        self.points.append(point)
        self.log(point.line())
        return point

    def _stop_runs(self, project: str, known: set[str], stopped: set[str], runs: Collection[str]) -> None:
        """Stop ``runs`` through Studio's Stop and wait until each has ended."""
        if not runs:
            return
        stopped.update(runs)
        self.studio.stop(project, sorted(runs))
        self._wait(f"{len(runs)} runs stopped", lambda: True if all(
            job["status"] in TERMINAL for job_id, job in self._runs(project, known).items() if job_id in runs
        ) else None, seconds=self.timing.stall)

    def _closed(self, project: str, session: UUID) -> bool | None:
        """Close ``session`` once its Host has collected what its stopped runs left; whether it closed."""
        try:
            self.studio.close(project, session)
        except StudioFailed as error:
            if "session_busy" in str(error):
                return None
            raise
        return True

    def run(self) -> int:
        left: list[str] = []
        try:
            self._project = self.studio.open(self.folder)
            if self.preflight is not None:
                self.preflight(self._project)
            self._ladder(self._project)
        except (Interrupted, KeyboardInterrupt) as error:
            self.failure = f"Stopped by {str(error) or 'SIGINT'}; teardown ran."
        except StudioFailed as error:
            self.failure = str(error)
        except Exception as error:
            self.log(traceback.format_exc())
            self.failure = f"{type(error).__name__}: {error}"
        finally:
            self.tearing_down = True
            self._stop.set()
            if self.session is not None and self._project is not None and self.machines is not None:
                left = close_sessions(self.studio, self.machines, {self.session: self._project}, log=self.log)
            elif self.here and self._project is not None:
                left = self._stop_here(self._project)
        self.report(left)
        return 1 if self.failure or left else 0

    def _stop_here(self, project: str) -> list[str]:
        """Stop this measurement's runs on This Mac that are still going; what could not be stopped."""
        if not self._known:
            return []
        try:
            going = [job_id for job_id, job in self._runs(project, self._known).items() if job["status"] not in TERMINAL]
            if going:
                self.studio.stop(project, going)
        except StudioFailed as error:
            return [f"Teardown: stopping runs on This Mac: {error}"]
        return []

    def report(self, left: Sequence[str]) -> None:
        from feedbax.contracts.worker_environment import FORWARDED_KEYS

        precision = "set by the venue" if "JAX_DEFAULT_MATMUL_PRECISION" in FORWARDED_KEYS else "JAX's default"
        self.log(f"matmul precision: {precision}")
        if self.compile is not None:
            where = "on This Mac, from admission" if self.here else (
                f"from the machine open {self.compile.opening:.0f} s after approval")
            self.log(f"compile: {self.compile.seconds:.0f} s with {self.ladder[0]} runs at once, {where}")
        self.log(f"{self.step} on {'This Mac' if self.here else self.target} ({len(self.points)} points)\n{HEADER}")
        for point in self.points:
            self.log(point.line())
        for failure in self.failures:
            self.log(f"RUN FAILED  {failure.line()}")
        for failure in (*([self.failure] if self.failure else []), *left):
            self.log(f"FAILED  {failure}")


def check_machine(machine: RunPodMachine, runs: int) -> None:
    """Refuse a machine that could spend more than the measurement allows, cannot run long enough, or runs fewer
    Trains at once than the step admits."""
    maximum = machine.session_maximum_microusd
    if maximum > MACHINE_MAXIMUM_MICROUSD:
        raise StudioFailed(
            f"The machine may spend US${maximum / 1e6:.2f} per approval; the measurement allows "
            f"US${MACHINE_MAXIMUM_MICROUSD / 1e6:.2f}. Add one with `--maximum 0.40`."
        )
    if (seconds := maximum * 3600 // machine.hourly_microusd) < MACHINE_MINIMUM_SECONDS:
        raise StudioFailed(f"Within its maximum the machine runs {seconds // 60} minutes; the measurement needs "
                           f"{MACHINE_MINIMUM_SECONDS // 60}.")
    if machine.compute_slots < runs:
        raise StudioFailed(f"The machine runs {machine.compute_slots} runs at once; the step needs {runs}. "
                           f"Add one with `--runs-at-once {runs}`.")


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("machine", nargs="?", help="the RunPod machine, as runpod:MACHINE, where MACHINE is the key Studio stores it under, such as runpod-packing-a40")
    parser.add_argument("--here", action="store_true",
                        help=f"measure on This Mac at {', '.join(map(str, HERE_LADDER))} runs at once instead of a machine")
    parser.add_argument("--last-seed", default=LAST_SEED,
                        help="the seed of the run stopped last, so measured alone at 1 (default %(default)s)")
    parser.add_argument("--commit", type=commit_argument, required=True, help="the commit the installed and running Studio must be")
    parser.add_argument("--workdir", type=Path, required=True, help="the folder for the throwaway copy, somewhere cleared on its own such as a session scratchpad; a copy already there is reused")
    parser.add_argument("--project", type=Path, default=SISU_PROJECT, help="the project folder with the SISU Train step")
    parser.add_argument("--step", default=SISU_STEP, help="the SISU Train step")
    parser.add_argument("--control", type=Path, help="the running Studio app's private control socket; by default the installed app's")
    parser.add_argument("--spend-limit", type=float, default=1.00, help="US$ that what Studio's budget has spent and holds, plus the ceiling, may not exceed")
    parser.add_argument("--quote", action="store_true", help="print the quote and stop")
    parser.add_argument("--no-sample", action="store_true",
                        help="do not sample the machine's GPU and load over SSH, as where this process may not start "
                             "an SSH client")
    arguments = parser.parse_args(argv)
    if arguments.here:
        if arguments.machine is not None or arguments.quote:
            parser.error("--here measures on This Mac: give no machine and no --quote")
        arguments.target = LOCAL_TARGET_ID
        return arguments
    provider, _, arguments.target = (arguments.machine or "").partition(":")
    if provider != "runpod" or not arguments.target:
        parser.error("the machine is runpod:MACHINE")
    return arguments


def main(argv: list[str] | None = None) -> int:
    arguments = _arguments(argv)
    control = arguments.control or installed_control()
    installation = installed_studio(control)
    if not (feedbax := installation.serving_commit()).startswith(arguments.commit):
        raise SystemExit(f"Studio runs {feedbax[:12]}, not {arguments.commit}.")
    machines = None if arguments.here else runpod_machines(
        (arguments.target,), check=lambda _, machine: check_machine(machine, LADDER[0]),
    )
    studio = Studio(lambda folder: open_window(control, folder))
    try:
        folder = copy_subject(arguments.project, arguments.workdir, arguments.step, LADDER[0], feedbax)
        project = studio.open(folder)
        prepare(studio, project, arguments.step, upstream(arguments.project, arguments.step), log=print)
        if arguments.quote:
            print(json.dumps(quote(studio, project, arguments.step, LADDER[0], arguments.target), indent=2))
            return 0
        if machines is None:
            measure = Measure(
                studio, None, folder, arguments.step, LOCAL_TARGET_ID, None, ladder=HERE_LADDER,
                last_seed=arguments.last_seed,
            )
        else:
            shell = machines.shell
            assert shell is not None
            measure = Measure(
                studio, machines, folder, arguments.step, arguments.target,
                None if arguments.no_sample else lambda session: parse_sample(shell(session, SAMPLE_COMMAND)),
                spend_limit_microusd=round(arguments.spend_limit * 1e6),
                preflight=lambda project: preflight(studio, project, machines, installation, commit=arguments.commit),
                last_seed=arguments.last_seed,
            )
        with signals_tear_down(measure):
            return measure.run()
    finally:
        studio.close_windows()
        print(f"The copy is left at {arguments.workdir}.")


if __name__ == "__main__":
    sys.exit(main())
