"""Cut a remote Train midway, resume it from the checkpoint This Mac holds, and compare it with an uninterrupted Train.

Billable: it opens three RunPod machines within a machine budget the owner granted in Studio. Run it only with the
owner's approval, never unattended, and never as part of a test suite. ``--quote`` prints the first quote and stops
before any approval.

Preflight, before any quote: the installed and running Studio are ``--commit``; Studio is in budget mode with over an
hour left; after the script closes every machine Studio lists as off, no session is unclosed and the provider lists
nothing owned by Feedbax. The script's windows hold their tickets open, so a deploy waits until it closes them.

Two arms on two copies of one project, ``control`` and ``cut``, each with its own Store, run at once and fail
independently:

- Control: machine 0 trains ``control`` to the end; it is collected and closed, and its checkpoints must reach the
  Train's last update.
- Cut: when This Mac holds a checkpoint of ``cut`` at update k >= 2 intervals, machine 1 is deleted at the provider,
  without Stop or Close, right after a poll that sees the Train's progress advance; the attempt must appear on This
  Mac interrupted at k. Machine 2 resumes it and is deleted in the same way at k2 >= k + 2 intervals. This Mac resumes
  the second interrupted attempt to the end.

Each resumed result must start from the checkpoint it was cut at and publish one interval later first. On machine 2,
its checkpoint one interval after the cut must agree with ``control`` there; on This Mac, its first loss after the
resume must (see ``Bounds``). Comparisons that need a
failed arm are unavailable. Before every approval the committed spending, ``spent + held`` in Studio's budget plus the
ceilings of the machines still to open, must stay within ``--spend-limit``. A machine whose opening failed is quoted
again, at most three tries per machine.

Exit 0 when every check passes, 2 when only the baseline fails (the platform is not repeatable), 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import UUID

import numpy as np

from scripts.remote_studio import (
    SUBJECT_STEP, TERMINAL, CloseTiming, Interrupted, Machines, OpeningFailed, QuoteRefused, Studio, StudioFailed,
    close_sessions, commit_argument, copy_project, installed_control, installed_studio, now_ms, open_window,
    opening_timeline, outside, preflight, runpod_machines, signals_tear_down, subject_project, write_project,
)

if TYPE_CHECKING:
    from feedbax.contracts.jobs import RunPodMachine

DEFAULT_UPDATES = 20_000
DEFAULT_INTERVAL = 50
LOSS = ("train_loss",)
MACHINES = ("machine 0", "machine 1", "machine 2")


# Checkpoint values

@dataclass(frozen=True)
class Checkpoint:
    update: int
    parameters: dict[str, np.ndarray]
    losses: dict[int, float]
    """``train_loss`` by absolute update, for every update through this one that the history holds."""
    clock: tuple[int, int, int]
    """Completed updates, schedule origin and seed."""


def held_updates(store: Path, attempt: str) -> tuple[int, ...]:
    """The updates of ``attempt`` whose checkpoints ``store`` holds, cheaply, without verifying them."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.store_closure import read_store_closure_ref
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.train_job import TrainJobEntry

    if not (store / "store.json").is_file():
        return ()
    provider = ImmutableArtifactBlobProvider(store)
    raw = provider.read_ref(f"jobs/{attempt}")
    if raw is None:
        return ()
    root = read_store_closure_ref(raw).roots[0]
    if not isinstance(root, ContentObjectRef):
        raise StudioFailed(f"The Store's entry for {attempt} is not one object.")
    entry = TrainJobEntry.model_validate_json(provider.get_object(root))
    return tuple(checkpoint.pointer.completed_updates for checkpoint in entry.checkpoints)


def resumed_from(store: Path, attempt: str) -> int:
    """The update of the checkpoint ``attempt``, a succeeded Resume, started from, as its receipt records it: its
    predecessor's held entry when the Resume read it."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.train_job import read_named_train_job

    provider = ImmutableArtifactBlobProvider(store)
    view = SuccessView(provider)
    ref = view.attempt_ref(attempt)
    if ref is None:
        raise StudioFailed(f"The Store holds no result of {attempt}.")
    recovery = view.read_owned_success(ref).receipt.recovery
    if recovery is None:
        raise StudioFailed(f"{attempt} records no checkpoint it resumed from.")
    if (predecessor := read_named_train_job(provider, recovery.run_id)) is None:
        raise StudioFailed(f"The Store holds no entry of {recovery.run_id}, which {attempt} resumed from.")
    (update,) = (
        checkpoint.pointer.completed_updates for checkpoint in predecessor.checkpoints
        if checkpoint.pointer.transaction_id == recovery.transaction_id
    )
    return update


def read_checkpoints(store: Path, attempt: str) -> dict[int, Checkpoint]:
    """Every checkpoint of ``attempt`` that ``store`` holds, verified, by update."""
    from feedbax.persistence.array_container import decode_array_container
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content
    from feedbax.persistence.model_tree import read_model_tree
    from feedbax.persistence.train_job import read_train_job
    from feedbax.persistence.train_metrics import metric_segments, read_metric_prefix

    provider = ImmutableArtifactBlobProvider(store)
    held = {}
    for checkpoint in read_train_job(provider, attempt).checkpoints:
        manifest = verify_method_checkpoint_content(provider, checkpoint.pointer, checkpoint.content)
        model = read_model_tree(provider, manifest.model.tree, manifest.model.encoding)
        parameters = {}
        for index, replica in enumerate(model.replicas):
            decoded = decode_array_container(
                provider.get_object(replica.arrays), expected_descriptor_sha256=replica.descriptor.array_descriptor_sha256,
            )
            parameters |= {f"{index}{name}": np.asarray(value) for name, value in decoded.tensors.items()}
        update = checkpoint.pointer.completed_updates
        history = read_metric_prefix(provider, checkpoint.metrics_prefix, completed=update)
        losses = {}
        for (_, node), segment in zip(history.chunks, metric_segments(provider, history), strict=True):
            values = np.asarray(segment[LOSS], dtype=np.float64).reshape(node.end_inclusive - node.start_exclusive, -1)
            losses |= {node.start_exclusive + 1 + offset: float(row.mean()) for offset, row in enumerate(values)}
        clock = manifest.clock
        held[update] = Checkpoint(update, parameters, losses, (clock.completed_updates, clock.schedule_origin, clock.seed))
    return held


def parameter_difference(value: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray]) -> float:
    """The norm of the difference over every parameter, relative to the reference's norm."""
    if value.keys() != reference.keys():
        return math.inf
    difference = math.sqrt(sum(float(np.sum((value[name] - reference[name]).astype(np.float64) ** 2)) for name in value))
    scale = math.sqrt(sum(float(np.sum(reference[name].astype(np.float64) ** 2)) for name in reference))
    return difference / scale


def loss_difference(value: Mapping[int, float], reference: Mapping[int, float], updates: range) -> float:
    """The largest relative difference of the per-update losses over ``updates``."""
    if any(update not in value or update not in reference for update in updates):
        return math.inf
    return max(abs(value[update] - reference[update]) / abs(reference[update]) for update in updates)


def first_loss_difference(resumed: Mapping[int, Checkpoint], control: Mapping[int, Checkpoint], *, at: int) -> float:
    """The relative difference of the loss at update ``at + 1``, the first after a resume from ``at``."""
    first = at + 1
    value = next((checkpoint.losses[first] for checkpoint in resumed.values() if first in checkpoint.losses), None)
    reference = next((checkpoint.losses[first] for checkpoint in control.values() if first in checkpoint.losses), None)
    if value is None or reference is None:
        return math.inf
    return abs(value - reference) / abs(reference)


@dataclass(frozen=True)
class Bounds:
    """Relative agreement with the uninterrupted Train."""

    baseline: float = 1e-6
    """``cut`` and ``control`` before the cut, on two machines of one profile. Above it the platform is not
    repeatable and the smoke is inconclusive."""
    same_gpu: float = 1e-5
    """One interval after a resume on a new machine of the same profile."""
    first_loss: float = 0.02
    """The loss of the first update after a resume on This Mac, computed from the restored parameters before This Mac
    applies any update. Judged only when the cut chain's parameters at the resume are within this bound too. Smoke
    run 5 measured 2.6e-3 (gate 1.9e-3); a resume from update 0 measures 0.59."""
    final_loss: float = 0.01
    """The final loss of a chain that ends on This Mac; a wider gap is reported for investigation."""


Verdict = Literal["pass", "FAIL", "not judged", "unavailable"]


@dataclass(frozen=True)
class Check:
    name: str
    value: float | None
    """None when an arm it needs failed."""
    bound: float
    judged: bool = True
    """False when an earlier comparison failed, so this one starts from a state that is already off."""
    missing: str = ""
    """Which arm failed, when ``value`` is None."""

    @classmethod
    def unavailable(cls, name: str, missing: str) -> Check:
        return cls(name, None, 0.0, judged=False, missing=missing)

    @property
    def verdict(self) -> Verdict:
        if self.value is None:
            return "unavailable"
        if not self.judged:
            return "not judged"
        return "pass" if self.value <= self.bound else "FAIL"

    def line(self) -> str:
        if self.value is None:
            return f"unavailable  {self.name} ({self.missing})"
        return f"{self.verdict}  {self.name}: {self.value:.3g} (bound {self.bound:g})"


def resume_checks(
    name: str, control: Mapping[int, Checkpoint], resumed: Mapping[int, Checkpoint], *, at: int, interval: int,
    bound: float, judged: bool = True,
) -> list[Check]:
    """Compare a continuation from update ``at`` with ``control`` one interval later."""
    after = at + interval
    if after not in resumed or after not in control:
        return [Check(f"{name}: checkpoint at {after} held", math.inf, 0.0, judged)]
    window = range(at + 1, after + 1)
    return [
        Check(f"{name}: parameters at {after}", parameter_difference(resumed[after].parameters, control[after].parameters), bound, judged),
        Check(f"{name}: losses {at + 1}-{after}", loss_difference(resumed[after].losses, control[after].losses, window), bound, judged),
    ]


def first_publication(held: tuple[int, ...], *, at: int, interval: int) -> Check:
    return Check(f"resume from {at} publishes {at + interval} first", 0.0 if held[:1] == (at + interval,) else math.inf, 0.0)


@dataclass(frozen=True)
class Report:
    baseline: Check
    checks: tuple[Check, ...]
    failures: tuple[str, ...]
    """Each arm's failure, a signal, and provider resources teardown could not remove."""

    @property
    def code(self) -> int:
        if self.failures or any(check.verdict == "FAIL" for check in self.checks):
            return 1
        return 2 if self.baseline.verdict == "FAIL" else 0

    def lines(self) -> list[str]:
        return [*(f"FAILED  {failure}" for failure in self.failures), *(check.line() for check in (self.baseline, *self.checks))]


@dataclass
class SyncLog:
    """When This Mac first held each checkpoint of one attempt, in Unix seconds, sampled at each poll; and the Train's
    progress at the latest poll."""

    held: dict[int, float] = field(default_factory=dict)
    progressed: int | None = None

    def observe(self, now: float, progressed: int, held: tuple[int, ...]) -> bool:
        """Record one poll; whether the Train's progress advanced since the previous poll."""
        advanced = self.progressed is not None and progressed != self.progressed
        self.progressed = progressed
        for update in held:
            self.held.setdefault(update, now)
        return advanced

    def lags(self, published: Mapping[int, float]) -> dict[int, float]:
        """Seconds from the machine's publication of each held checkpoint to This Mac holding it."""
        return {update: self.held[update] - published[update] for update in sorted(self.held) if update in published}


@dataclass
class Rate:
    """The Train's observed updates per second, from the first and the latest poll that saw its progress."""

    first: tuple[float, int] | None = None
    last: tuple[float, int] | None = None

    def observe(self, job: Mapping[str, Any]) -> None:
        if (progress := job.get("progress")) is None:
            return
        sample = time.monotonic(), progress["completed"]
        if self.first is None:
            self.first = sample
        self.last = sample

    def line(self) -> str:
        if self.first is None or self.last is None or self.last[0] <= self.first[0]:
            return "no progress observed"
        seconds = self.last[0] - self.first[0]
        return f"{(self.last[1] - self.first[1]) / seconds:.1f} updates/s over {seconds:.0f} s"


# The procedure

@dataclass(frozen=True)
class Timing:
    machine_grace_seconds: float = 120
    """A wait on a machine ends this long after the machine's own end."""
    this_mac_seconds: float = 1800
    tries: int = 3
    """Quotes and approvals per machine whose opening fails; a quote refused for stock counts as one."""
    retry_seconds: float = 20
    settle_seconds: float = 60
    """How long a replacement waits for a failed machine's charge to settle within the spend limit."""
    queue_seconds: float = 60
    close_opening_seconds: float = 15
    close_seconds: float = 180


@dataclass
class ControlResult:
    attempt: str
    reference: dict[int, Checkpoint]


@dataclass(frozen=True)
class Lost:
    """What one cut lost, and how long each checkpoint took to reach This Mac."""

    seconds: float | None
    """Training from the kept checkpoint's publication to the deletion; None when its publication was not observed."""
    updates: int
    lags: dict[int, float]
    """Seconds from the machine publishing each held checkpoint to This Mac holding it, by update."""

    def line(self) -> str:
        trained = "an unobserved time" if self.seconds is None else f"{self.seconds:.1f} s"
        return (f"lost {trained} of training ({self.updates} updates); publication to held on This Mac by checkpoint (s): "
                + ", ".join(f"{update} {lag:.1f}" for update, lag in self.lags.items()))


@dataclass
class CutResult:
    """What the cut arm reached, in order."""

    k: int | None = None
    first_sync: Check | None = None
    before: dict[int, Checkpoint] | None = None
    second_start: int | None = None
    """The update machine 2's Resume starts from: the first attempt's held entry when it was asked for, which a sync
    landing after the cut can carry past ``k``."""
    k2: int | None = None
    second_sync: Check | None = None
    second_held: tuple[int, ...] | None = None
    continuation: dict[int, Checkpoint] | None = None
    third_start: int | None = None
    """The update This Mac's Resume started from, as its receipt records it."""
    third_held: tuple[int, ...] | None = None
    here: dict[int, Checkpoint] | None = None
    lost: list[Lost] = field(default_factory=list)
    """Each cut's, in order."""


class Gate(Protocol):
    """Holds a machine's Train after it publishes a chosen checkpoint, so that a cut follows the order of states rather
    than how fast the Train runs. A rehearsal on loopback machines has one; a RunPod machine does not."""

    def hold(self, session: UUID, update: int) -> None:
        """Hold the Train on ``session``'s machine after it publishes ``update``; called before the machine opens."""

    def release(self, session: UUID) -> None: ...


@dataclass
class Smoke:
    studio: Studio
    machines: Machines
    workdir: Path
    target: str
    subject: Path
    step: str
    interval: int
    bounds: Bounds = field(default_factory=Bounds)
    sync_bound_seconds: float = 30.0
    """A checkpoint the machine published longer than this before it was deleted must be held on This Mac."""
    spend_limit_microusd: int = 1_000_000
    timing: Timing = field(default_factory=Timing)
    log: Callable[[str], None] = print
    preflight: Callable[[str], None] | None = None
    """Run with the control project's id once both windows are open, before any quote."""
    held: Callable[[Path, str], tuple[int, ...]] = held_updates
    checkpoints: Callable[[Path, str], dict[int, Checkpoint]] = read_checkpoints
    resumed: Callable[[Path, str], int] = resumed_from
    gate: Gate | None = None
    sessions: dict[UUID, str] = field(default_factory=dict)
    """Each machine this smoke quoted for approval, with the project it was quoted for."""
    tearing_down: bool = False
    control: ControlResult | None = None
    cut: CutResult = field(default_factory=CutResult)
    failures: dict[str, str] = field(default_factory=dict)
    _unopened: set[str] = field(default_factory=lambda: set(MACHINES))
    _approval: threading.Lock = field(default_factory=threading.Lock)
    _stop: threading.Event = field(default_factory=threading.Event)

    def prepare(self) -> tuple[Path, Path]:
        folders = self.workdir / "control", self.workdir / "cut"
        for folder in folders:
            copy_project(self.subject, folder)
        return folders

    def _store(self, folder: Path) -> Path:
        return folder / "results"

    def _live(self) -> None:
        if self._stop.is_set():
            raise StudioFailed("The smoke is stopping.")

    def _wait[T](self, what: str, read: Callable[[], T | None], **deadline: Any) -> T:
        def live() -> T | None:
            self._live()
            return read()

        return self.studio.wait(what, live, **deadline)

    def _on_machine[T](self, session: UUID, project: str, what: str, read: Callable[[], T | None]) -> T:
        """Wait for ``read`` while ``session``'s machine has not failed to open, until the machine's end and its
        grace."""
        closes: list[int] = []

        def poll() -> T | None:
            machine = self.studio.sessions(project).get(session)
            if machine is not None:
                if failure := machine.get("opening_failure"):
                    raise OpeningFailed(session, failure, opening_timeline(machine))
                closes[:] = [machine["closes_at_ms"]]
            return read()

        grace = int(self.timing.machine_grace_seconds * 1000)
        return self._wait(f"{what} before machine {session} ends", poll, until_ms=lambda: closes[0] + grace if closes else None)

    def _committed(self, project: str) -> int:
        spending = self.studio.spending(project)
        if spending is None or spending["mode"] != "budget":
            raise StudioFailed("Studio's machine spending is not a budget.")
        return spending["spent_microusd"] + spending["held_microusd"]

    def _approve(self, name: str, project: str, quote: dict, *, settle: bool) -> UUID:
        """Approve ``quote`` if what is spent, held and still to open stays within the spend limit, waiting for a
        failed machine's charge to settle when ``settle``."""
        ceiling = quote["ceiling_microusd"]
        deadline = time.monotonic() + (self.timing.settle_seconds if settle else 0)
        with self._approval:
            while True:
                self._live()
                committed = self._committed(project) + ceiling * len(self._unopened | {name})
                if committed <= self.spend_limit_microusd:
                    break
                if time.monotonic() >= deadline:
                    raise StudioFailed(
                        f"{name} would commit US${committed / 1e6:.6f} with what is spent, held and still to open; "
                        f"the limit is US${self.spend_limit_microusd / 1e6:.2f}."
                    )
                time.sleep(self.studio.poll_seconds)
            session = UUID(quote["id"])
            self.sessions[session] = project
            self.log(f"{name}: quote {quote['machine']} ${quote['hourly_microusd'] / 1e6:.2f}/h, ceiling ${ceiling / 1e6:.2f}; "
                     f"committed ${committed / 1e6:.4f} of ${self.spend_limit_microusd / 1e6:.2f}.")
            approved = self.studio.approve(project, quote)
            self.sessions[approved] = project
            self._unopened.discard(name)
        return approved

    def _new_train(self, project: str, known: set[str], continues: str | None) -> str | None:
        for job in self.studio.jobs(project):
            if job["kind"] == "train" and job["continues"] == continues and job["job_id"] not in known:
                if job["status"] in TERMINAL - {"succeeded"}:
                    raise StudioFailed(f"Attempt {job['job_id']} ended {job['status']}: {job.get('reason')}")
                return job["job_id"]
        return None

    def _acquire(self, name: str, project: str, *, continues: str | None = None, cut: int | None = None) -> tuple[UUID, str]:
        """Quote and approve ``name`` until it opens and its Train appears; the session and the attempt. With a gate,
        the Train is held after it publishes ``cut``."""
        tries: list[str] = []
        for attempt in range(self.timing.tries):
            if attempt:
                self._stop.wait(self.timing.retry_seconds)
                self._live()
            try:
                quote = self.studio.quote(project, self.step, self.target, continues=continues)
            except QuoteRefused as error:
                if not error.stock:
                    raise
                tries.append(str(error))
                self.log(f"{name}: {error}")
                continue
            known = {job["job_id"] for job in self.studio.jobs(project)}
            if self.gate is not None and cut is not None:
                self.gate.hold(UUID(quote["id"]), cut)
            session = self._approve(name, project, quote, settle=attempt > 0)
            try:
                train = self._on_machine(session, project, f"the Train on {name}", partial(self._new_train, project, known, continues))
            except OpeningFailed as failed:
                self.log(f"{name}: {failed}\n{failed.timeline}")
                tries.append(str(failed))
                with self._approval:
                    self._unopened.add(name)
                continue
            machine = self.studio.sessions(project).get(session, {})
            self.log(f"{name}: machine {session} opened:\n{opening_timeline(machine)}")
            return session, train
        raise StudioFailed(f"{name} did not open in {self.timing.tries} tries: " + " | ".join(tries))

    def _collected(self, project: str, attempt: str, rate: Rate) -> dict | None:
        job = self.studio.job(project, attempt)
        if job is None:
            return None
        rate.observe(job)
        if job["status"] in TERMINAL - {"succeeded"}:
            raise StudioFailed(f"Attempt {attempt} ended {job['status']}: {job.get('reason')}")
        return job if job["status"] == "succeeded" else None

    def _cut(
        self, name: str, project: str, store: Path, attempt: str, session: UUID, *, origin: int, after: int,
    ) -> tuple[int, Check]:
        """End ``session`` once This Mac holds a checkpoint of ``attempt``, which starts at update ``origin``, at
        ``after`` or later, right after a poll that saw the Train's progress advance: the machine was running then,
        and every publication before that poll was observed. With a gate, the Train is held at ``after``, so it is enough
        that This Mac holds that checkpoint and has observed its publication. Return the update the interrupted attempt is held at,
        and the check that every checkpoint published ``sync_bound_seconds`` before the deletion is held."""
        sync = SyncLog()
        rate = Rate()

        def ready() -> tuple[int, int] | None:
            job = self.studio.job(project, attempt)
            if job is None:
                return None
            if job["status"] in TERMINAL:
                raise StudioFailed(f"Attempt {attempt} was {job['status']} before the cut: {job.get('reason')}")
            if job["status"] != "running":
                return None
            rate.observe(job)
            progressed = (job.get("progress") or {}).get("completed", origin)
            held = self.held(store, attempt)
            advanced = sync.observe(time.time(), progressed, held)
            reached = [update for update in held if update >= after]
            if self.gate is not None:
                advanced = after in held and after in outside(
                    "The session events", lambda: self.machines.publications(session, attempt),
                )
            return (max(reached), max(progressed, *held)) if reached and advanced else None

        held, progressed = self._on_machine(session, project, f"a held checkpoint at {after} or later", ready)
        deleted = time.time()
        self.machines.end(session)
        if self.gate is not None:
            self.gate.release(session)
        self.log(f"{name}: ended the machine at the provider, holding {held} of {progressed} updates; the Train ran {rate.line()}.")

        def interrupted() -> dict | None:
            job = self.studio.job(project, attempt)
            if job is not None and job["status"] in TERMINAL - {"interrupted"}:
                raise StudioFailed(f"Attempt {attempt} ended {job['status']} after the cut: {job.get('reason')}")
            return job if job is not None and job["status"] == "interrupted" and job["can_resume"] else None

        self._on_machine(session, project, "the interrupted attempt", interrupted)
        kept = self.held(store, attempt)
        at = max(kept)
        if at < held:
            raise StudioFailed(f"The interrupted attempt is held at {at}, but This Mac held {held} before the cut.")
        published = outside("The session events", lambda: self.machines.publications(session, attempt))
        lost = Lost(deleted - published[at] if at in published else None, progressed - at, sync.lags(published))
        self.cut.lost.append(lost)
        self.log(f"{name}: kept update {at}, {lost.line()}")
        missing = [
            update for update, when in published.items() if when < deleted - self.sync_bound_seconds and update not in kept
        ]
        return at, Check(
            f"{name}: checkpoints published over {self.sync_bound_seconds:g} s before deletion, not held",
            float(len(missing)), 0.0,
        )

    def _control_arm(self, project: str, store: Path) -> None:
        session, attempt = self._acquire("machine 0", project)
        rate = Rate()
        job = self._on_machine(session, project, "control collected", lambda: self._collected(project, attempt, rate))
        self.log(f"control: the Train ran {rate.line()}.")
        self.studio.close(project, session)
        last = (job.get("progress") or {}).get("total")
        held = self.held(store, attempt)
        if last is None or max(held, default=None) != last:
            raise StudioFailed(f"Control was collected with checkpoints through {max(held, default=None)}, not the Train's last update {last}.")
        self.control = ControlResult(attempt, self.checkpoints(store, attempt))

    def _cut_arm(self, project: str, store: Path) -> None:
        result = self.cut
        session, first = self._acquire("machine 1", project, cut=2 * self.interval)
        result.k, result.first_sync = self._cut("cut 1", project, store, first, session, origin=0, after=2 * self.interval)
        self.studio.close(project, session)
        result.before = self.checkpoints(store, first)
        k = result.second_start = max(self.held(store, first))
        session, second = self._acquire("machine 2", project, continues=first, cut=k + 2 * self.interval)
        result.k2, result.second_sync = self._cut("cut 2", project, store, second, session, origin=k, after=k + 2 * self.interval)
        self.studio.close(project, session)
        result.second_held = self.held(store, second)
        result.continuation = self.checkpoints(store, second)
        third = self.studio.resume_here(project, self.step, second, "remote-resume-smoke-here")
        rate = Rate()
        until = now_ms() + int(self.timing.this_mac_seconds * 1000)
        self._wait("the resume on This Mac", lambda: self._collected(project, third, rate), until_ms=lambda: until)
        self.log(f"This Mac: the Train ran {rate.line()}.")
        result.third_start = self.resumed(store, third)
        result.third_held = self.held(store, third)
        result.here = self.checkpoints(store, third)

    def _arm(self, name: str, body: Callable[[], None]) -> None:
        try:
            body()
        except StudioFailed as error:
            self.failures[name] = str(error)
        except Exception as error:
            self.log(traceback.format_exc())
            self.failures[name] = f"{type(error).__name__}: {error}"
        if name in self.failures:
            self.log(f"{name} arm failed: {self.failures[name]}")

    def run(self) -> Report:
        arms: list[threading.Thread] = []
        try:
            control_folder, cut_folder = self.prepare()
            control, cut = (self.studio.open(folder) for folder in (control_folder, cut_folder))
            if self.preflight is not None:
                self.preflight(control)
            arms = [
                threading.Thread(target=self._arm, args=("control", partial(self._control_arm, control, self._store(control_folder))), daemon=True),
                threading.Thread(target=self._arm, args=("cut", partial(self._cut_arm, cut, self._store(cut_folder))), daemon=True),
            ]
            for arm in arms:
                arm.start()
            for arm in arms:
                arm.join()
        except (Interrupted, KeyboardInterrupt) as error:
            self.failures["signal"] = f"Stopped by {str(error) or 'SIGINT'}; teardown ran."
        except StudioFailed as error:
            self.failures["setup"] = str(error)
        finally:
            left = self.teardown()
        for arm in arms:
            arm.join(timeout=self.studio.poll_seconds * 4)
        return Report(*self._judge(), failures=(*self.failures.values(), *left))

    def _judge(self) -> tuple[Check, tuple[Check, ...]]:
        control, cut = self.control, self.cut
        no_control, no_cut = "the control arm failed", "the cut arm failed"
        reference = control.reference if control is not None else None
        if cut.before is None or cut.k is None:
            baseline = Check.unavailable("baseline: cut and control before the cut", no_cut)
        elif reference is None:
            baseline = Check.unavailable(f"baseline: cut and control at {cut.k}", no_control)
        else:
            at = reference.get(cut.k)
            value = math.inf if at is None or cut.k not in cut.before else parameter_difference(cut.before[cut.k].parameters, at.parameters)
            baseline = Check(f"baseline: cut and control at {cut.k}", value, self.bounds.baseline)
        agrees = baseline.verdict == "pass"
        checks = [
            cut.first_sync or Check.unavailable("cut 1: checkpoints held at the cut", no_cut),
            cut.second_sync or Check.unavailable("cut 2: checkpoints held at the cut", no_cut),
        ]
        if cut.second_held is None or cut.continuation is None or cut.second_start is None:
            checks.append(Check.unavailable("new machine: resume", no_cut))
        else:
            new = [first_publication(cut.second_held, at=cut.second_start, interval=self.interval)]
            if reference is None:
                new.append(Check.unavailable("new machine: agreement with control", no_control))
            else:
                new += resume_checks("new machine", reference, cut.continuation, at=cut.second_start, interval=self.interval,
                                     bound=self.bounds.same_gpu, judged=agrees)
            agrees = agrees and all(check.verdict == "pass" for check in new)
            checks += new
        if cut.third_held is None or cut.here is None or cut.third_start is None:
            checks.append(Check.unavailable("This Mac: resume", no_cut))
            return baseline, tuple(checks)
        checks.append(first_publication(cut.third_held, at=cut.third_start, interval=self.interval))
        if reference is None:
            checks.append(Check.unavailable("This Mac: agreement with control", no_control))
            return baseline, tuple(checks)
        here, end, k2, bound = cut.here, max(reference), cut.third_start, self.bounds.first_loss
        final = here.get(end)
        restored = cut.continuation.get(k2) if cut.continuation is not None else None
        gated = restored is not None and k2 in reference and parameter_difference(
            restored.parameters, reference[k2].parameters,
        ) <= bound
        checks += [
            Check("This Mac: first loss after the resume", first_loss_difference(here, reference, at=k2), bound, agrees and gated),
            Check("final loss", math.inf if final is None or end not in final.losses else
                  abs(final.losses[end] - reference[end].losses[end]) / abs(reference[end].losses[end]), self.bounds.final_loss, agrees),
            Check("final clock", 0.0 if final is not None and final.clock == reference[end].clock else math.inf, 0.0, agrees),
        ]
        return baseline, tuple(checks)

    def teardown(self) -> list[str]:
        """Close every session and delete at the provider whatever remains. Returns what remains at the provider, as
        failures."""
        self.tearing_down = True
        self._stop.set()
        with self._approval:
            sessions = dict(self.sessions)
        timing = CloseTiming(self.timing.queue_seconds, self.timing.close_opening_seconds, self.timing.close_seconds)
        return close_sessions(self.studio, self.machines, sessions, log=self.log, timing=timing)


SMOKE_MAXIMUM_MICROUSD = 333_333
"""The most each of the smoke's three machines may spend, so that the smoke spends at most US$1."""
SMOKE_MINIMUM_SECONDS = 20 * 60
"""The least time each machine needs: up to 8 minutes to install the venue, then its Train and collection. Issue
8ef72c8 estimated the whole smoke at about 21 machine-minutes over three machines."""


def check_smoke_machine(machine: RunPodMachine) -> None:
    """Refuse a machine that could spend more than the smoke allows, or that it cannot afford long enough."""
    maximum = machine.session_maximum_microusd
    if maximum > SMOKE_MAXIMUM_MICROUSD:
        raise StudioFailed(
            f"The machine may spend US${maximum / 1e6:.2f} per approval; the smoke allows "
            f"US${SMOKE_MAXIMUM_MICROUSD / 1e6:.6f}. Add one with `feedbax runpod machines --add <GPU> --maximum 0.333333`."
        )
    seconds = maximum * 3600 // machine.hourly_microusd
    if seconds < SMOKE_MINIMUM_SECONDS:
        raise StudioFailed(
            f"At its hourly ceiling the machine runs {seconds // 60} minutes within its maximum; the smoke needs "
            f"{SMOKE_MINIMUM_SECONDS // 60}. Choose a cheaper GPU."
        )


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", type=Path, help="the running Studio app's private control socket; by default the installed app's")
    parser.add_argument("--venue", required=True, help="runpod:<machine>, a machine added in Studio or with `feedbax runpod machines --add`")
    parser.add_argument("--workdir", type=Path, required=True, help="a folder for the project copies and their Stores; Studio must be able to open them")
    parser.add_argument("--commit", type=commit_argument, help="the commit the installed and running Studio must be; required unless --quote")
    parser.add_argument("--spend-limit", type=float, default=1.00, help="US$ that what Studio's budget has spent and holds, plus the ceilings still to open, may not exceed")
    parser.add_argument("--project", type=Path, help="a project folder to use instead of the default subject")
    parser.add_argument("--step", default=SUBJECT_STEP, help="the Train step of --project")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL, help="the step's checkpoint interval")
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES, help="updates of the default subject")
    parser.add_argument("--sync-bound", type=float, default=30.0, help="seconds within which a published checkpoint must be held here")
    parser.add_argument("--quote", action="store_true", help="print the first machine quote and stop")
    arguments = parser.parse_args(argv)
    if not arguments.quote and arguments.commit is None:
        parser.error("--commit is required unless --quote")
    return arguments


def _subject(arguments: argparse.Namespace) -> Path:
    if arguments.project is not None:
        return arguments.project
    folder = arguments.workdir / "subject"
    write_project(folder, subject_project(updates=arguments.updates, interval=arguments.interval))
    return folder


def main(argv: list[str] | None = None) -> int:
    arguments = _arguments(argv)
    provider, _, target = arguments.venue.partition(":")
    if not provider or not target or (provider != "runpod" and not arguments.quote):
        raise SystemExit("--venue must be runpod:<machine>")
    arguments.workdir.mkdir(parents=True, exist_ok=True)
    subject = _subject(arguments)
    control = arguments.control or installed_control()
    studio = Studio(lambda folder: open_window(control, folder))
    try:
        if arguments.quote:
            folder = arguments.workdir / "control"
            copy_project(subject, folder)
            print(json.dumps(studio.quote(studio.open(folder), arguments.step, target), indent=2))
            return 0
        machines = runpod_machines((target,), check=lambda _, machine: check_smoke_machine(machine))
        installation = installed_studio(control)
        smoke = Smoke(
            studio, machines, arguments.workdir, target, subject, arguments.step, arguments.interval,
            sync_bound_seconds=arguments.sync_bound, spend_limit_microusd=round(arguments.spend_limit * 1e6),
            preflight=lambda project: preflight(studio, project, machines, installation, commit=arguments.commit),
        )
        with signals_tear_down(smoke):
            report = smoke.run()
        print(*report.lines(), sep="\n")
        return report.code
    finally:
        studio.close_windows()


if __name__ == "__main__":
    sys.exit(main())
