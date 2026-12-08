"""Measure how a RunPod GPU's Train throughput grows with the number of Trains it runs at once.

Billable: it opens one RunPod machine per subject within a machine budget the owner granted in Studio. Run it only
with the owner's approval, never unattended, and never as part of a test suite. ``--quote`` prints each subject's
quote and stops before any approval.

Each subject is one Train step whose runs differ only in ``seed``, with an update count it cannot reach and a sparse
checkpoint rule. One approval opens the subject's machine and admits every run at once. At each point of the
subject's ladder, the script stops runs through Studio's Stop until that many remain, waits until every remaining
run reports progress, discards ``discard`` seconds, and measures each run's updates per second over ``window``
seconds, extended until every run has advanced ``advance`` updates, at most ``cap`` seconds. At each point it also
samples the machine's GPU utilization and memory and its load over SSH. Every point but the last has two or more
Trains running on one GPU through its Host.

A subject aborts when a run ends for any reason other than the script's own Stop, when a point reaches ``cap``
seconds with a run that did not advance, or when its approval would commit more than ``--spend-limit``. Every
machine is closed on every exit path. Results are discarded: no number from them is a training result.

Exit 0 when every subject's ladder completed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import threading
import time
import traceback
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

from feedbax.contracts.jobs import RunPodMachine
from scripts.remote_studio import (
    TERMINAL, Interrupted, Machines, OpeningFailed, Studio, StudioFailed, close_sessions, commit_argument,
    installed_control, installed_studio, open_window, opening_timeline, preflight, runpod_machines,
    signals_tear_down, subject_project, write_project,
)

UNREACHABLE_UPDATES = 10_000_000
SPARSE_CHECKPOINTS = 1_000_000
POINT_MASS_LADDER = (16, 12, 8, 6, 4, 3, 2, 1)
SISU_LADDER = (8, 6, 4, 3, 2, 1)
SISU_STEP = "hold-adversary"
STAND_IN_LENGTH = 6
"""How many times longer the stand-in's trials are than its SISU step's. See ``stand_in_subject``."""
MACHINE_MAXIMUM_MICROUSD = 400_000
"""The most each subject's machine may spend, so that two subjects spend at most US$0.80."""
MACHINE_MINIMUM_SECONDS = 25 * 60
"""Opening up to 4.5 minutes, the concurrent compile up to about 6, and the ladder 8 to 14."""
SEED = 20261207


def measured_step(step: Mapping[str, Any], *, runs: int, updates: int, every: int) -> dict[str, Any]:
    """``step`` with ``runs`` runs that differ only in ``seed``, ``updates`` updates and a checkpoint every
    ``every``. A step with its own sweep keeps the first of its listed combinations, crossed with the seeds."""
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
    layer = {"layer_id": "packing", "patches": [
        {"path": "training_config.n_batches", "value": updates},
        {"path": "training_config.checkpoints", "value": [{"every": every}]},
    ]}
    sweep: dict[str, Any] = {"axes": axes | {"seed": {"label": "Seed", "values": seeds}}}
    if axes:
        sweep["combination"] = {"manual": [first | {"seed": name} for name in seeds]}
    return dict(step) | {"deltas": [*step.get("deltas", []), layer], "sweep": sweep}


def point_mass_subject(folder: Path, runs: int) -> str:
    """Write the smoke's point-mass Train with ``runs`` seeds into ``folder``; its step."""
    project = subject_project(updates=UNREACHABLE_UPDATES, interval=SPARSE_CHECKPOINTS).model_dump(
        mode="json", by_alias=True, exclude_unset=True,
    )
    (step,) = project["steps"]
    del project["steps"][step]["base"]["inline"]["seed"]
    project["steps"][step] = measured_step(
        project["steps"][step], runs=runs, updates=UNREACHABLE_UPDATES, every=SPARSE_CHECKPOINTS,
    )
    from feedbax.contracts.project import Project

    write_project(folder, Project.model_validate(project))
    return step


def copied_subject(source: Path, folder: Path, step: str, runs: int) -> str:
    """Copy the project at ``source`` into ``folder`` without its Store, and make ``step`` the measured step."""
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("results"))
    path = folder / "steps" / f"{step}.json"
    path.write_text(json.dumps(
        measured_step(json.loads(path.read_text()), runs=runs, updates=UNREACHABLE_UPDATES, every=SPARSE_CHECKPOINTS),
        indent=2,
    ))
    return step


def stand_in_subject(source: Path, folder: Path, step: str, runs: int) -> str:
    """Write a Feedbax-only stand-in for the SISU Train ``step`` of the project at ``source`` into ``folder``; its step.

    The stand-in is the supervised Train that ``step`` is based on, with the documents it reads, and trials
    ``STAND_IN_LENGTH`` times as long. Its model, plant, noise, batch, replicates, optimizer and the Sets its trials use
    are the SISU step's own. One SISU update (rlrmp3 ``sisu_step``, arm A, 4 search steps) rolls out a batch of
    ``T``-step trials 7 times, all in sequence: once forward without the push, 4 times forward and back in the search,
    and twice in the weight update, of which only the pushed rollout is differentiated. Counting a backward pass as
    twice a forward, that is 17 forward passes in 12 sequential rollouts of ``T`` steps. One supervised update on
    ``6T``-step trials is 18 forward passes in 12 sequential rollouts of ``T`` steps: the same sequential depth, and
    about 6% more arithmetic (arms B and C differentiate both rollouts of the update, 19 passes, 5% more than the
    stand-in). What differs:

    - Memory. Its single backward pass holds the activations of ``6T`` steps. SISU's largest holds ``T`` in arm A
      (``2T`` in arms B and C, which differentiate both rollouts of the update), so the stand-in needs about 6 times
      the activation memory per run (3 times for B and C).
    - Kernels. SISU's work is 7 separate rollout loops with the push search and its rescaling between them; the
      stand-in's is one longer loop. The per-step kernels are the same size (the same batch through the same model).
    - Small work. SISU draws a second, Set-free batch each update and evaluates its paired deviation and records;
      these are small next to the rollouts and are absent here.
    """
    from feedbax.contracts.project import Project
    from feedbax.contracts.project_io import load_text_project

    authored = load_text_project(source).project.model_dump(mode="json", by_alias=True, exclude_unset=True)
    base = authored["steps"][step]["base"].get("step")
    if base is None:
        raise ValueError(f"{step} is not based on a step, so it has no supervised Train to stand in for it.")
    supervised = authored["steps"][base]
    documents = _reached(supervised, authored["documents"])
    task = documents[supervised["base"]["inline"]["trial_documents"]["task"]["document"]]["payload"]
    task["fixed_steps"] *= STAND_IN_LENGTH
    write_project(folder, Project.model_validate({"documents": documents, "steps": {
        base: measured_step(supervised, runs=runs, updates=UNREACHABLE_UPDATES, every=SPARSE_CHECKPOINTS),
    }}))
    return base


def _reached(value: Any, documents: Mapping[str, Any]) -> dict[str, Any]:
    """The documents that ``value`` names, and those they name in turn."""
    reached: dict[str, Any] = {}
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str) and item in documents and item not in reached:
            reached[item] = documents[item]
            pending.append(documents[item])
    return reached


@dataclass(frozen=True)
class PointTiming:
    discard: float = 15
    window: float = 60
    advance: int = 100
    cap: float = 180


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


@dataclass(frozen=True)
class Point:
    slots: int
    rates: tuple[float, ...]
    seconds: float
    samples: tuple[Sample, ...]

    @property
    def aggregate(self) -> float:
        return sum(self.rates)

    def line(self) -> str:
        cells = [
            f"{self.slots:>5}", f"{self.aggregate:>9.1f}", f"{statistics.mean(self.rates):>8.1f}",
            f"{min(self.rates):>7.1f}-{max(self.rates):<7.1f}", f"{self.seconds:>5.0f}",
        ]
        if self.samples:
            cells += [
                f"{statistics.mean(s.gpu_utilization for s in self.samples):>5.0f}",
                f"{max(s.gpu_memory_mib for s in self.samples):>7.0f}/{self.samples[0].gpu_total_mib:<6.0f}",
                f"{max((max(s.process_memory_mib, default=0) for s in self.samples)):>7.0f}",
                f"{statistics.mean(s.load for s in self.samples):>5.1f}/{self.samples[0].cpus}",
            ]
        return " ".join(cells)


HEADER = "slots aggregate  per-run   min-max         s  gpu%  mem MiB used/total  max/proc  load/cpus"


def rate(seen: Sequence[tuple[float, int]], seconds: float) -> float:
    """Updates per second between the first and the last change of reported progress, which are the times progress
    was reported, or over the whole point when progress changed fewer than twice."""
    if len(seen) > 2:
        (start, first), (end, last) = seen[1], seen[-1]
        return (last - first) / (end - start)
    return (seen[-1][1] - seen[0][1]) / seconds


@dataclass(frozen=True)
class Subject:
    name: str
    folder: Path
    step: str
    target: str
    ladder: tuple[int, ...]


def quote(studio: Studio, project: str, subject: Subject) -> dict:
    """Quote every run of the subject's step on its machine."""
    rows = studio.rows(project, subject.step)
    if len(rows) != subject.ladder[0]:
        raise StudioFailed(f"{subject.name}: step {subject.step} has {len(rows)} runs, not {subject.ladder[0]}.")
    if problems := [row["reason"] for row in rows if row["status"] == "cannot_run"]:
        raise StudioFailed(f"{subject.name}: cannot be quoted as it stands: {problems[0]}")
    return studio.quote(project, subject.step, subject.target)


@dataclass
class Measure:
    studio: Studio
    machines: Machines
    subjects: Sequence[Subject]
    sample: Callable[[UUID], Sample] | None
    """Sample a machine over SSH; ``None`` where the machine has no GPU to sample."""
    spend_limit_microusd: int = 1_000_000
    timing: PointTiming = field(default_factory=PointTiming)
    log: Callable[[str], None] = print
    preflight: Callable[[str], None] | None = None
    sample_seconds: float = 5
    open_seconds: float = 1200
    """How long a machine may take from approval until every run reports progress, compile included."""
    sessions: dict[UUID, str] = field(default_factory=dict)
    points: dict[str, list[Point]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    tearing_down: bool = False
    _approval: threading.Lock = field(default_factory=threading.Lock)
    _stop: threading.Event = field(default_factory=threading.Event)
    _projects: dict[str, str] = field(default_factory=dict)
    _unopened: set[str] = field(default_factory=set)

    def _live(self) -> None:
        if self._stop.is_set():
            raise StudioFailed("The measurement is stopping.")

    def _wait[T](self, what: str, read: Callable[[], T | None], *, seconds: float) -> T:
        until = time.time_ns() // 1_000_000 + int(seconds * 1000)

        def live() -> T | None:
            self._live()
            return read()

        return self.studio.wait(what, live, until_ms=lambda: until)

    def _open(self, subject: Subject) -> str:
        if subject.name not in self._projects:
            self._projects[subject.name] = self.studio.open(subject.folder)
        return self._projects[subject.name]

    def _approve(self, subject: Subject, quote: dict) -> UUID:
        project = self._projects[subject.name]
        with self._approval:
            self._live()
            spending = self.studio.spending(project)
            if spending is None or spending["mode"] != "budget":
                raise StudioFailed("Studio's machine spending is not a budget.")
            committed = spending["spent_microusd"] + spending["held_microusd"] + quote["ceiling_microusd"] * len(self._unopened)
            if committed > self.spend_limit_microusd:
                raise StudioFailed(
                    f"{subject.name} would commit US${committed / 1e6:.6f}; the limit is US${self.spend_limit_microusd / 1e6:.2f}."
                )
            session = UUID(quote["id"])
            self.sessions[session] = subject.name
            self.log(f"{subject.name}: quote {quote['machine']} ${quote['hourly_microusd'] / 1e6:.2f}/h, "
                     f"ceiling ${quote['ceiling_microusd'] / 1e6:.2f}; committed ${committed / 1e6:.4f}.")
            approved = self.studio.approve(project, quote)
            self.sessions[approved] = subject.name
            self._unopened.discard(subject.name)
        return approved

    def _runs(self, project: str, known: set[str], session: UUID) -> dict[str, dict]:
        return {
            job["job_id"]: job for job in self.studio.jobs(project)
            if job["kind"] == "train" and job["job_id"] not in known and job["target"].get("session_id") == str(session)
        }

    def _check(self, subject: Subject, runs: Mapping[str, dict], stopped: set[str]) -> None:
        for job_id, job in runs.items():
            if job_id not in stopped and job["status"] in TERMINAL:
                raise StudioFailed(f"{subject.name}: run {job_id} ended {job['status']}: {job.get('reason')}")

    def _progress(self, subject: Subject, project: str, known: set[str], session: UUID, stopped: set[str]) -> dict[str, int]:
        runs = self._runs(project, known, session)
        self._check(subject, runs, stopped)
        machine = self.studio.sessions(project).get(session)
        if machine is not None and (failure := machine.get("opening_failure")):
            raise OpeningFailed(session, failure, opening_timeline(machine))
        return {
            job_id: job["progress"]["completed_updates"] for job_id, job in runs.items()
            if job_id not in stopped and job["status"] == "running" and job.get("progress")
        }

    def _point(self, subject: Subject, read: Callable[[], dict[str, int]], session: UUID, slots: int) -> Point:
        timing = self.timing
        self._stop.wait(timing.discard)
        self._live()
        start = time.monotonic()
        changes: dict[str, list[tuple[float, int]]] = {}
        samples: list[Sample] = []
        sampled = 0.0
        while True:
            now = time.monotonic()
            for job_id, updates in read().items():
                seen = changes.setdefault(job_id, [(now, updates)])
                if seen[-1][1] != updates:
                    seen.append((now, updates))
            if self.sample is not None and now - sampled >= self.sample_seconds:
                samples.append(self.sample(session))
                sampled = now
            elapsed = now - start
            advanced = {job_id: seen[-1][1] - seen[0][1] for job_id, seen in changes.items()}
            if len(changes) != slots:
                raise StudioFailed(f"{subject.name}: {len(changes)} runs report progress at {slots} slots.")
            if elapsed >= timing.window and min(advanced.values()) >= timing.advance:
                break
            if elapsed >= timing.cap:
                if min(advanced.values()) == 0:
                    raise StudioFailed(f"{subject.name}: a run did not advance in {timing.cap:g} s at {slots} slots.")
                break
            self._stop.wait(self.studio.poll_seconds)
            self._live()
        rates = tuple(rate(seen, time.monotonic() - start) for seen in changes.values())
        return Point(slots, rates, time.monotonic() - start, tuple(samples))

    def _subject(self, subject: Subject) -> None:
        project = self._open(subject)
        known = {job["job_id"] for job in self.studio.jobs(project)}
        session = self._approve(subject, quote(self.studio, project, subject))
        stopped: set[str] = set()
        read = partial(self._progress, subject, project, known, session, stopped)
        opened = time.monotonic()
        self._wait(f"{subject.name}: every run reporting progress", lambda: True if len(read()) == subject.ladder[0] else None,
                   seconds=self.open_seconds)
        machine = self.studio.sessions(project).get(session, {})
        self.log(f"{subject.name}: {subject.ladder[0]} runs report progress {time.monotonic() - opened:.0f} s after "
                 f"approval; opening:\n{opening_timeline(machine)}")
        points = self.points.setdefault(subject.name, [])
        for slots in subject.ladder:
            running = sorted(job_id for job_id in self._runs(project, known, session) if job_id not in stopped)
            if surplus := running[slots:]:
                self._stop_runs(subject, project, known, session, stopped, surplus)
            self._wait(f"{subject.name}: {slots} runs reporting progress",
                       lambda: True if len(read()) == slots else None, seconds=self.timing.cap)
            point = self._point(subject, read, session, slots)
            points.append(point)
            self.log(f"{subject.name}: {point.line()}")
        self._stop_runs(subject, project, known, session, stopped, self._runs(project, known, session).keys() - stopped)
        self._wait(f"{subject.name}: machine {session} closing", lambda: self._closed(project, session), seconds=self.timing.cap)

    def _stop_runs(
        self, subject: Subject, project: str, known: set[str], session: UUID, stopped: set[str], runs: Collection[str],
    ) -> None:
        """Stop ``runs`` through Studio's Stop and wait until each has ended."""
        stopped.update(runs)
        self.studio.stop(project, sorted(runs))
        self._wait(f"{subject.name}: {len(runs)} runs stopped", lambda: True if all(
            job["status"] in TERMINAL for job_id, job in self._runs(project, known, session).items() if job_id in runs
        ) else None, seconds=self.timing.cap)

    def _closed(self, project: str, session: UUID) -> bool | None:
        """Close ``session`` once its Host has collected what its stopped runs left; whether it closed."""
        try:
            self.studio.close(project, session)
        except StudioFailed as error:
            if "session_busy" in str(error):
                return None
            raise
        return True

    def _arm(self, subject: Subject) -> None:
        try:
            self._subject(subject)
        except StudioFailed as error:
            self.failures[subject.name] = str(error)
        except Exception as error:
            self.log(traceback.format_exc())
            self.failures[subject.name] = f"{type(error).__name__}: {error}"
        if subject.name in self.failures:
            self.log(f"{subject.name} aborted: {self.failures[subject.name]}")

    def run(self) -> int:
        arms: list[threading.Thread] = []
        left: list[str] = []
        try:
            for subject in self.subjects:
                self._open(subject)
                self._unopened.add(subject.name)
            if self.preflight is not None:
                self.preflight(self._projects[self.subjects[0].name])
            arms = [threading.Thread(target=self._arm, args=(subject,), daemon=True) for subject in self.subjects]
            for arm in arms:
                arm.start()
            for arm in arms:
                arm.join()
        except (Interrupted, KeyboardInterrupt) as error:
            self.failures["signal"] = f"Stopped by {str(error) or 'SIGINT'}; teardown ran."
        except StudioFailed as error:
            self.failures["setup"] = str(error)
        finally:
            self.tearing_down = True
            self._stop.set()
            with self._approval:
                sessions = {session: self._projects[name] for session, name in self.sessions.items()}
            left = close_sessions(self.studio, self.machines, sessions, log=self.log)
        for arm in arms:
            arm.join(timeout=self.studio.poll_seconds * 4)
        self.report(left)
        return 1 if self.failures or left else 0

    def report(self, left: Sequence[str]) -> None:
        from feedbax.contracts.worker_environment import FORWARDED_KEYS

        precision = "set by the venue" if "JAX_DEFAULT_MATMUL_PRECISION" in FORWARDED_KEYS else "JAX's default"
        self.log(f"matmul precision: {precision}")
        for subject in self.subjects:
            points = self.points.get(subject.name, [])
            self.log(f"{subject.name} ({len(points)} of {len(subject.ladder)} points)\n{HEADER}")
            for point in points:
                self.log(point.line())
        for failure in (*self.failures.values(), *left):
            self.log(f"FAILED  {failure}")


def check_machine(machine: RunPodMachine, runs: int) -> None:
    """Refuse a machine that could spend more than the measurement allows, cannot run long enough, or runs fewer
    Trains at once than the subject admits."""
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
        raise StudioFailed(f"The machine runs {machine.compute_slots} runs at once; the subject needs {runs}. "
                           f"Add one with `--runs-at-once {runs}`.")


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", type=Path, help="the running Studio app's private control socket; by default the installed app's")
    parser.add_argument("--workdir", type=Path, required=True, help="a new folder for the subjects' projects; Studio must be able to open it")
    parser.add_argument("--point-mass", metavar="MACHINE", help="measure the point-mass subject on runpod:MACHINE")
    parser.add_argument("--sisu", metavar="MACHINE", help="measure the SISU subject on runpod:MACHINE")
    parser.add_argument("--sisu-project", type=Path, help="the project folder with the SISU Train step")
    parser.add_argument("--sisu-step", default=SISU_STEP, help="the SISU Train step")
    parser.add_argument(
        "--subject", choices=("stand-in", "copy"), default="stand-in",
        help="stand-in: a Feedbax-only supervised Train of the same per-update compute (see stand_in_subject); "
             "copy: the SISU step itself, in a copy of its project without its Store, which needs rlrmp3 on the machine",
    )
    parser.add_argument("--commit", type=commit_argument, help="the commit the installed and running Studio must be; required unless --quote")
    parser.add_argument("--spend-limit", type=float, default=1.00, help="US$ that what Studio's budget has spent and holds, plus the ceilings still to open, may not exceed")
    parser.add_argument("--quote", action="store_true", help="print each subject's quote and stop")
    arguments = parser.parse_args(argv)
    if arguments.point_mass is None and arguments.sisu is None:
        parser.error("name a machine with --point-mass, --sisu or both")
    if arguments.sisu is not None and arguments.sisu_project is None:
        parser.error("--sisu requires --sisu-project")
    if not arguments.quote and arguments.commit is None:
        parser.error("--commit is required unless --quote")
    return arguments


def _target(venue: str) -> str:
    provider, _, target = venue.partition(":")
    if provider != "runpod" or not target:
        raise SystemExit(f"{venue}: a machine is runpod:<machine>")
    return target


def subjects(arguments: argparse.Namespace) -> list[Subject]:
    arguments.workdir.mkdir(parents=True)
    chosen = []
    if arguments.point_mass is not None:
        folder = arguments.workdir / "point-mass"
        step = point_mass_subject(folder, POINT_MASS_LADDER[0])
        chosen.append(Subject("point-mass", folder, step, _target(arguments.point_mass), POINT_MASS_LADDER))
    if arguments.sisu is not None:
        name = {"stand-in": "sisu-stand-in", "copy": "sisu"}[arguments.subject]
        write = {"stand-in": stand_in_subject, "copy": copied_subject}[arguments.subject]
        folder = arguments.workdir / name
        step = write(arguments.sisu_project, folder, arguments.sisu_step, SISU_LADDER[0])
        chosen.append(Subject(name, folder, step, _target(arguments.sisu), SISU_LADDER))
    return chosen


def main(argv: list[str] | None = None) -> int:
    arguments = _arguments(argv)
    chosen = subjects(arguments)
    control = arguments.control or installed_control()
    studio = Studio(lambda folder: open_window(control, folder))
    try:
        if arguments.quote:
            quotes = {subject.name: quote(studio, studio.open(subject.folder), subject) for subject in chosen}
            print(json.dumps(quotes, indent=2))
            return 0
        targets = {subject.target: subject.ladder[0] for subject in chosen}
        machines = runpod_machines(tuple(targets), check=lambda target, machine: check_machine(machine, targets[target]))
        shell = machines.shell
        assert shell is not None
        installation = installed_studio(control)
        measure = Measure(
            studio, machines, chosen, lambda session: parse_sample(shell(session, SAMPLE_COMMAND)),
            spend_limit_microusd=round(arguments.spend_limit * 1e6),
            preflight=lambda project: preflight(studio, project, machines, installation, commit=arguments.commit),
        )
        with signals_tear_down(measure):
            return measure.run()
    finally:
        studio.close_windows()


if __name__ == "__main__":
    sys.exit(main())
