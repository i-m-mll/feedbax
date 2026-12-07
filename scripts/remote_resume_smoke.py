"""Cut a remote Train midway, resume it from the checkpoint This Mac holds, and compare it with an uninterrupted Train.

Billable: it opens three RunPod machines, each approved by the owner with Touch ID when Studio asks, or with no prompt
within a machine budget the owner granted in Studio. Run it only with the owner's approval, never unattended, and never
as part of a test suite. ``--quote`` prints the first quote and stops before any approval.

Procedure, on two copies of one project, ``control`` and ``cut``, each with its own Store:

1. Machine 0 trains ``control`` to the end; machine 1 trains ``cut``. Both open at once. Machine 0 closes as soon as
   ``control`` is collected.
2. When This Mac holds a checkpoint of ``cut`` at update k >= 2 intervals, machine 1 is deleted at the provider,
   without Stop or Close, right after a poll that sees the Train's progress advance. The attempt must appear on This Mac interrupted at k.
3. Machine 2 resumes it. When This Mac holds the continuation's checkpoint at k2 >= k + 2 intervals, machine 2 is
   deleted in the same way.
4. This Mac resumes the second interrupted attempt to the end.

Each resumed result must start from the checkpoint it was cut at and publish one interval later first; its
checkpoint one interval after the cut must agree with ``control`` there (see ``Bounds``).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx
import numpy as np

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.examples import load_shipped_projects

if TYPE_CHECKING:
    from feedbax.contracts.jobs import RunPodMachine
    from feedbax.orchestration.session import ProviderResource, SessionRecord

SUBJECT_STEP = "train"
SUBJECT_SEED = 20261206
DEFAULT_UPDATES = 20_000
DEFAULT_INTERVAL = 50
LOSS = ("train_loss",)
APPROVAL_SECONDS = 300
"""An approval waits for the owner's Touch ID, then freezes and stages the project."""


def subject_project(*, updates: int, interval: int) -> Project:
    """The shipped point-mass reaching Train with Adam, saving every ``interval`` updates. Its learning rate warms up
    over two intervals and then decays, so a resume that restarts the schedule starts again near zero."""
    example = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    step = example["steps"]["simple-reaches"]
    payload = step["base"]["inline"]
    payload["settings"] = {"optimizer": {"type": "adam", "learning_rate": {
        "type": "warmup_cosine_decay_schedule", "init_value": 0.0, "peak_value": 3e-3,
        "warmup_steps": 2 * interval, "decay_steps": updates, "end_value": 1.5e-4,
    }}}
    payload["training_config"] = {"n_batches": updates, "batch_size": 16, "checkpoints": [{"every": interval}]}
    payload["seed"] = SUBJECT_SEED
    used = {reference["document"] for reference in payload["trial_documents"].values()}
    return Project.model_validate({
        "documents": {name: document for name, document in example["documents"].items() if name in used},
        "steps": {SUBJECT_STEP: step | {"label": "Train"}},
    })


def write_project(folder: Path, project: Project) -> None:
    """Write ``project`` into the new ``folder``, whose Store is its own ``results`` directory."""
    folder.mkdir(parents=True)
    for name, data in dump_text_project(project, ProjectConfiguration(project=folder.name, store="results")).items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def copy_project(source: Path, folder: Path) -> None:
    """Copy an authored project without its Store."""
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("results"))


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
        raise SmokeFailed(f"The Store's entry for {attempt} is not one object.")
    entry = TrainJobEntry.model_validate_json(provider.get_object(root))
    return tuple(checkpoint.pointer.completed_updates for checkpoint in entry.checkpoints)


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


@dataclass(frozen=True)
class Bounds:
    """Relative agreement with the uninterrupted Train."""

    baseline: float = 1e-6
    """``cut`` and ``control`` before the cut, on two machines of one profile. Above it the platform is not
    repeatable and the smoke is inconclusive."""
    same_gpu: float = 1e-5
    """One interval after a resume on a new machine of the same profile."""
    this_mac: float = 1e-3
    """One interval after a resume on This Mac."""
    final_loss: float = 0.01
    """The final loss of a chain that ends on This Mac; a wider gap is reported for investigation."""


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    bound: float
    judged: bool = True
    """False when an earlier arm failed, so this one starts from a state that is already off."""

    @property
    def passed(self) -> bool:
        return not self.judged or self.value <= self.bound

    def line(self) -> str:
        verdict = ("pass" if self.value <= self.bound else "FAIL") if self.judged else "not judged"
        return f"{verdict}  {self.name}: {self.value:.3g} (bound {self.bound:g})"


def resume_checks(
    name: str, control: Mapping[int, Checkpoint], resumed: Mapping[int, Checkpoint], *, at: int, interval: int,
    bound: float,
) -> list[Check]:
    """Compare a continuation from update ``at`` with ``control`` one interval later."""
    after = at + interval
    if after not in resumed or after not in control:
        return [Check(f"{name}: checkpoint at {after} held", math.inf, 0.0)]
    window = range(at + 1, after + 1)
    return [
        Check(f"{name}: parameters at {after}", parameter_difference(resumed[after].parameters, control[after].parameters), bound),
        Check(f"{name}: losses {at + 1}-{after}", loss_difference(resumed[after].losses, control[after].losses, window), bound),
    ]


@dataclass
class SyncLog:
    """When This Mac first saw each checkpoint of one attempt published by its machine (the Train's reported
    progress reaching it) and held in its own Store. Both times are This Mac's, sampled at each poll."""

    origin: int
    interval: int
    published: dict[int, float] = field(default_factory=dict)
    held: dict[int, float] = field(default_factory=dict)
    progressed: int | None = None

    def observe(self, now: float, progressed: int, held: tuple[int, ...]) -> bool:
        """Record one poll; whether the Train's progress advanced since the previous poll."""
        advanced = self.progressed is not None and progressed != self.progressed
        self.progressed = progressed
        first = 0 if self.origin == 0 else self.origin + self.interval
        for update in (*range(first, progressed + 1, self.interval), *held):
            self.published.setdefault(update, now)
        for update in held:
            self.held.setdefault(update, now)
        return advanced

    def lags(self) -> dict[int, float]:
        return {update: self.held[update] - self.published[update] for update in sorted(self.held)}

    def missing(self, kept: set[int], *, before: float) -> list[int]:
        return [update for update, seen in self.published.items() if seen < before and update not in kept]


# Studio's HTTP API

class SmokeFailed(RuntimeError):
    pass


class Inconclusive(SmokeFailed):
    pass


@dataclass(frozen=True)
class Window:
    """A Studio window's session: its project, and a client on the backend that serves it."""

    project: str
    client: httpx.Client


def open_window(control: Path, folder: Path) -> Window:
    """Open ``folder`` as Studio's native client opens a window: a ticket from the app's private control socket,
    exchanged at the origin of the backend that serves the folder for the window's session cookie."""
    from feedbax.desktop.control import TicketRefused, call_ticket

    try:
        ready = call_ticket(control, {"project_folder": str(folder.resolve())}, timeout=120)
    except TicketRefused as error:
        raise SmokeFailed(f"Studio refused to open {folder}: {error.fault}") from error
    origin = ready["origin"]
    client = httpx.Client(base_url=origin, headers={"Origin": origin}, timeout=60)
    exchanged = client.post("/_desktop/exchange", headers={"X-Feedbax-Ticket": ready["ticket"]})
    if exchanged.status_code != 204:
        client.close()
        raise SmokeFailed(f"Studio refused the window session for {folder}: HTTP {exchanged.status_code} {exchanged.text}")
    return Window(ready["project"]["id"], client)


@dataclass
class Studio:
    """The routes the Studio window uses, each on the backend that serves its project."""

    open_window: Callable[[Path], Window]
    poll_seconds: float = 0.5
    deadline_seconds: float = 3600.0
    windows: dict[str, httpx.Client] = field(default_factory=dict)

    def _json(self, response: httpx.Response, *expected: int) -> Any:
        if response.status_code not in (expected or (200,)):
            raise SmokeFailed(f"{response.request.method} {response.request.url.path}: HTTP {response.status_code} {response.text}")
        return response.json() if response.content else None

    def open(self, folder: Path) -> str:
        """Open ``folder`` in Studio; its project id."""
        window = self.open_window(folder)
        self.windows[window.project] = window.client
        return window.project

    def close_windows(self) -> None:
        for client in self.windows.values():
            client.close()
        self.windows.clear()

    def revision(self, project: str) -> str:
        return self._json(self.windows[project].get(f"/api/projects/{project}"))["revision"]

    def row(self, project: str, step: str) -> dict:
        revision = self.revision(project)
        rows = self._json(self.windows[project].get(f"/api/projects/{project}/train-runs", params={"revision": revision}))["rows"]
        (row,) = (row for row in rows if row["key"]["step"] == step)
        return row | {"revision": revision}

    def quote(self, project: str, step: str, target: str, *, continues: str | None = None) -> dict:
        row = self.row(project, step)
        body = {"revision": row["revision"], "run_keys": [row["key"]], "target": target}
        if continues is not None:
            body["continues"] = continues
        return self._json(self.windows[project].post(f"/api/projects/{project}/train-runs/quote", json=body, timeout=120))

    def approve(self, project: str, quote: dict) -> UUID:
        receipt = self._json(
            self.windows[project].post(
                f"/api/projects/{project}/train-runs/approve", json={"quote": quote["id"]}, timeout=APPROVAL_SECONDS,
            ), 202,
        )
        return UUID(receipt["session_id"])

    def train_here(self, project: str, step: str, token: str) -> str:
        row = self.row(project, step)
        submission = self._json(self.windows[project].post(f"/api/projects/{project}/train-runs", json={
            "revision": row["revision"], "run_keys": [row["key"]], "token": token, "start_trains": [row["key"]],
        }), 202)
        (item,) = submission["items"]
        if item["job_id"] is None:
            raise SmokeFailed(f"Train was not admitted: {item['reason']}")
        return item["job_id"]

    def resume_here(self, project: str, job_id: str, token: str) -> str:
        return self._json(self.windows[project].post(f"/api/jobs/{job_id}/resume", json={"token": token}), 202)["job_id"]

    def jobs(self, project: str) -> list[dict]:
        return self._json(self.windows[project].get("/api/jobs", params={"project": project}))["jobs"]

    def job(self, project: str, job_id: str) -> dict | None:
        return next((job for job in self.jobs(project) if job["job_id"] == job_id), None)

    def sessions(self, project: str) -> dict[UUID, dict]:
        """The app's machines, as the window of ``project`` lists them."""
        listed = self._json(self.windows[project].get("/api/sessions"))
        return {UUID(item["id"]): item for item in listed if item["id"] != "local"}

    def close(self, project: str, session: UUID) -> None:
        self._json(self.windows[project].post(f"/api/sessions/{session}/close"), 204)

    def wait[T](self, what: str, read: Callable[[], T | None]) -> T:
        deadline = time.monotonic() + self.deadline_seconds
        while (value := read()) is None:
            if time.monotonic() > deadline:
                raise SmokeFailed(f"Timed out waiting for {what}.")
            time.sleep(self.poll_seconds)
        return value


@dataclass(frozen=True)
class Machines:
    """The provider, seen from This Mac, for what Studio deliberately does not do: delete a machine mid-Train, and
    list what remains. It reads the app's session records and never writes them."""

    controller: Path
    """The session driver's root in the app's state."""
    remove: Callable[[ProviderResource], None]
    inventory: Callable[[], Sequence[ProviderResource]]

    def _record(self, session: UUID) -> SessionRecord:
        from feedbax.orchestration.session import session_records

        (record,) = (record for record in session_records(self.controller) if record.launch.request.id == session)
        return record

    def end(self, session: UUID) -> None:
        """Delete the session's machine at the provider, without Stop and without the Host's Close."""
        venue = self._record(session).venue
        if venue is None:
            raise SmokeFailed(f"Session {session} has no machine.")
        self.remove(venue)

    def remaining(self, sessions: tuple[UUID, ...]) -> tuple[ProviderResource, ...]:
        """The provider resources of ``sessions`` that still exist, machines first."""
        intents = {self._record(session).launch.intent for session in sessions}
        owned = [item for item in self.inventory() if item.intent in intents]
        return tuple(sorted(owned, key=lambda item: item.kind != "venue"))


def opening_timeline(machine: Mapping[str, Any]) -> str:
    """One line per opening observation, in seconds since the first, with what the provider reported."""
    observations = machine.get("opening_observations") or []
    if not observations:
        return "No opening step was recorded."
    origin = observations[0]["observed_at_ms"]
    lines = []
    for item in observations:
        venue = item.get("venue")
        reported = "" if venue is None else f" {venue['status']}, SSH {venue['ssh']}" + (
            f", started at +{(venue['started_at_ms'] - origin) / 1000:.1f} s" if venue.get("started_at_ms") else ""
        )
        lines.append(f"  +{(item['observed_at_ms'] - origin) / 1000:.1f} s {item['step']}{reported}")
    return "\n".join(lines)


# The procedure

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
    log: Callable[[str], None] = print
    sessions: dict[UUID, str] = field(default_factory=dict)
    """Each machine this smoke opened, with the project it was opened for."""

    def prepare(self) -> tuple[Path, Path]:
        folders = self.workdir / "control", self.workdir / "cut"
        for folder in folders:
            copy_project(self.subject, folder)
        return folders

    def _store(self, folder: Path) -> Path:
        return folder / "results"

    def _check_openings(self) -> None:
        """Stop with the failure of any machine this smoke opened that failed to open, and where its time went."""
        for project in set(self.sessions.values()):
            listed = self.studio.sessions(project)
            for session in (session for session, owner in self.sessions.items() if owner == project):
                machine = listed.get(session, {})
                if failure := machine.get("opening_failure"):
                    raise SmokeFailed(f"Machine {session} did not open: {failure}\n" + opening_timeline(machine))

    def _train_attempt(self, project: str, *, continues: str | None = None, live: bool) -> str | None:
        self._check_openings()
        for job in self.studio.jobs(project):
            if job["kind"] == "train" and job["continues"] == continues and (not live or job["status"] == "running"):
                return job["job_id"]
        return None

    def _open(self, project: str, *, continues: str | None = None) -> UUID:
        quote = self.studio.quote(project, self.step, self.target, continues=continues)
        self.log(f"Quote {quote['machine']}: ${quote['hourly_microusd'] / 1e6:.2f}/h, ceiling ${quote['ceiling_microusd'] / 1e6:.2f}. Approve in Studio.")
        session = self.studio.approve(project, quote)
        self.sessions[session] = project
        return session

    def _collected(self, project: str, attempt: str) -> dict | None:
        job = self.studio.job(project, attempt)
        if job is not None and job["status"] in {"failed", "interrupted", "stopped"}:
            raise SmokeFailed(f"Attempt {attempt} ended {job['status']}: {job.get('reason')}")
        return job if job is not None and job["status"] == "succeeded" else None

    def _cut(
        self, name: str, project: str, store: Path, attempt: str, session: UUID, *, origin: int, after: int,
    ) -> tuple[int, Check]:
        """End ``session`` once This Mac holds a checkpoint of ``attempt``, which starts at update ``origin``, at
        ``after`` or later, right after a poll that saw the Train's progress advance: the machine was running then,
        and every publication before that poll was observed. Return the update the interrupted attempt is held at, and the check
        that every checkpoint published ``sync_bound_seconds`` before the deletion is held."""
        sync = SyncLog(origin, self.interval)

        def ready() -> tuple[int, int] | None:
            job = self.studio.job(project, attempt)
            if job is None:
                return None
            if job["status"] != "running":
                raise Inconclusive(f"Attempt {attempt} was {job['status']} before the cut.")
            progressed = (job.get("progress") or {}).get("completed_updates", origin)
            held = held_updates(store, attempt)
            advanced = sync.observe(time.monotonic(), progressed, held)
            reached = [update for update in held if update >= after]
            return (max(reached), max(progressed, *held)) if reached and advanced else None

        held, progressed = self.studio.wait(f"a held checkpoint at {after} or later as the Train advances", ready)
        deleted = time.monotonic()
        self.machines.end(session)
        self.log(f"{name}: ended the machine at the provider, holding {held} of {progressed} updates.")

        def interrupted() -> dict | None:
            job = self.studio.job(project, attempt)
            return job if job is not None and job["status"] == "interrupted" and job["can_resume"] else None

        self.studio.wait("the interrupted attempt", interrupted)
        kept = held_updates(store, attempt)
        at = max(kept)
        if at < held:
            raise SmokeFailed(f"The interrupted attempt is held at {at}, but This Mac held {held} before the cut.")
        lags = sync.lags()
        self.log(f"{name}: kept update {at}, lost {progressed - at} updates; sync lag by checkpoint (s): "
                 + ", ".join(f"{update} {lag:.1f}" for update, lag in lags.items()))
        missing = sync.missing(set(kept), before=deleted - self.sync_bound_seconds)
        return at, Check(
            f"{name}: checkpoints published over {self.sync_bound_seconds:g} s before deletion, not held",
            float(len(missing)), 0.0,
        )

    def _first_publication(self, store: Path, attempt: str, at: int) -> list[Check]:
        updates = held_updates(store, attempt)
        return [Check(f"resume from {at} publishes {at + self.interval} first", 0.0 if updates[:1] == (at + self.interval,) else math.inf, 0.0)]

    def run(self) -> list[Check]:
        control_folder, cut_folder = self.prepare()
        control, cut = (self.studio.open(folder) for folder in (control_folder, cut_folder))
        control_store, cut_store = self._store(control_folder), self._store(cut_folder)
        try:
            machine_0 = self._open(control)
            machine_1 = self._open(cut)
            first = self.studio.wait("the cut Train", lambda: self._train_attempt(cut, live=True))
            k, first_sync = self._cut("cut 1", cut, cut_store, first, machine_1, origin=0, after=2 * self.interval)
            control_attempt = self.studio.wait("the control Train", lambda: self._train_attempt(control, live=False))
            self.studio.wait("control collected", lambda: self._collected(control, control_attempt))
            self.studio.close(control, machine_0)
            self.studio.close(cut, machine_1)
            reference = read_checkpoints(control_store, control_attempt)
            before = read_checkpoints(cut_store, first)
            baseline = Check(f"baseline: cut and control at {k}", parameter_difference(before[k].parameters, reference[k].parameters), self.bounds.baseline)
            self.log(baseline.line())
            if not baseline.passed:
                raise Inconclusive(f"Two machines of one profile disagree before the cut: {baseline.value:.3g}.")

            machine_2 = self._open(cut, continues=first)
            second = self.studio.wait("the continuation on machine 2", lambda: self._train_attempt(cut, continues=first, live=True))
            k2, second_sync = self._cut(
                "cut 2", cut, cut_store, second, machine_2, origin=k, after=k + 2 * self.interval,
            )
            self.studio.close(cut, machine_2)
            checks = [baseline, first_sync, second_sync, *self._first_publication(cut_store, second, k)]
            checks += resume_checks("new machine", reference, read_checkpoints(cut_store, second), at=k, interval=self.interval, bound=self.bounds.same_gpu)

            third = self.studio.resume_here(cut, second, "remote-resume-smoke-here")
            self.studio.wait("the resume on This Mac", lambda: self._collected(cut, third))
            here = read_checkpoints(cut_store, third)
            end = max(reference)
            last = [
                *self._first_publication(cut_store, third, k2),
                *resume_checks("This Mac", reference, here, at=k2, interval=self.interval, bound=self.bounds.this_mac),
                Check("final loss", abs(here[end].losses[end] - reference[end].losses[end]) / abs(reference[end].losses[end]),
                      self.bounds.final_loss),
                Check("final clock", 0.0 if here[end].clock == reference[end].clock else math.inf, 0.0),
            ]
            judged = all(check.passed for check in checks)
            return checks + [replace(check, judged=judged) for check in last]
        finally:
            self.teardown()

    def teardown(self) -> None:
        """Close every session; delete at the provider whatever a refused Close leaves, and say so."""
        for session, project in self.sessions.items():
            if self.studio.sessions(project).get(session, {}).get("state") not in {None, "off"}:
                try:
                    self.studio.close(project, session)
                except SmokeFailed as error:
                    self.log(f"Close {session}: {error}")
        left = self.machines.remaining(tuple(self.sessions))
        for resource in left:
            self.log(f"Deleting {resource.kind} {resource.id} at the provider; its uncollected results are lost.")
            self.machines.remove(resource)
        if still := self.machines.remaining(tuple(self.sessions)):
            raise SmokeFailed(f"Provider resources remain: {', '.join(item.id for item in still)}. Delete them now.")
        self.log(f"No machine or secret remains of {len(self.sessions)} sessions.")


SMOKE_MAXIMUM_MICROUSD = 333_333
"""The most each of the smoke's three machines may spend, so that the smoke spends at most US$1."""
SMOKE_MINIMUM_SECONDS = 20 * 60
"""The least time each machine needs: up to 8 minutes to install the venue, then its Train and collection. Issue
8ef72c8 estimated the whole smoke at about 21 machine-minutes over three machines."""


def check_smoke_machine(machine: RunPodMachine) -> None:
    """Refuse a machine that could spend more than the smoke allows, or that it cannot afford long enough."""
    maximum = machine.session_maximum_microusd
    if maximum > SMOKE_MAXIMUM_MICROUSD:
        raise SmokeFailed(
            f"The machine may spend US${maximum / 1e6:.2f} per approval; the smoke allows "
            f"US${SMOKE_MAXIMUM_MICROUSD / 1e6:.6f}. Add one with `feedbax runpod machines --add <GPU> --maximum 0.333333`."
        )
    seconds = maximum * 3600 // machine.hourly_microusd
    if seconds < SMOKE_MINIMUM_SECONDS:
        raise SmokeFailed(
            f"At its hourly ceiling the machine runs {seconds // 60} minutes within its maximum; the smoke needs "
            f"{SMOKE_MINIMUM_SECONDS // 60}. Choose a cheaper GPU."
        )


def runpod_machines(target: str) -> Machines:
    """The RunPod account, the machine ``target`` and the session records of the installed Studio, read as Studio
    reads them."""
    from feedbax.desktop.machines import read_machines
    from feedbax.desktop.release import AppPaths, Release
    from feedbax.desktop.remote_runs import runpod_credentials, runpod_root, studio_ssh_identity
    from feedbax.orchestration.runpod import SubprocessRunPodTransport
    from feedbax.orchestration.runpod_session_provider import RunPodAcquisition

    paths = AppPaths.resolve()
    machine = read_machines(paths.settings).machines.get(target)
    if machine is None:
        raise SmokeFailed(f"Studio has no machine {target}. Add one in Studio or with `feedbax runpod machines --add`.")
    check_smoke_machine(machine)
    release = Release.load(Path.home() / "Applications" / "Feedbax Studio.app" / "Contents")
    api_key = runpod_credentials(release).read()
    if not api_key:
        raise SmokeFailed("Studio has no RunPod account. Connect one with `feedbax runpod connect`.")
    root = runpod_root(paths)
    acquisition = RunPodAcquisition(
        root / "provider", SubprocessRunPodTransport(), api_key=api_key, identity=studio_ssh_identity(paths),
    )
    return Machines(root / "controller", acquisition.remove, acquisition.inventory)


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", type=Path, help="the running Studio app's private control socket; by default the installed app's")
    parser.add_argument("--venue", required=True, help="runpod:<machine>, a machine added in Studio or with `feedbax runpod machines --add`")
    parser.add_argument("--workdir", type=Path, required=True, help="a folder for the project copies and their Stores; Studio must be able to open them")
    parser.add_argument("--project", type=Path, help="a project folder to use instead of the default subject")
    parser.add_argument("--step", default=SUBJECT_STEP, help="the Train step of --project")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL, help="the step's checkpoint interval")
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES, help="updates of the default subject")
    parser.add_argument("--sync-bound", type=float, default=30.0, help="seconds within which a published checkpoint must be held here")
    parser.add_argument("--quote", action="store_true", help="print the first machine quote and stop")
    return parser.parse_args(argv)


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
    control = arguments.control or _installed_control()
    studio = Studio(lambda folder: open_window(control, folder))
    try:
        if arguments.quote:
            folder = arguments.workdir / "control"
            copy_project(subject, folder)
            print(json.dumps(studio.quote(studio.open(folder), arguments.step, target), indent=2))
            return 0
        smoke = Smoke(studio, runpod_machines(target), arguments.workdir, target, subject, arguments.step, arguments.interval, sync_bound_seconds=arguments.sync_bound)
        try:
            checks = smoke.run()
        except Inconclusive as error:
            print(f"INCONCLUSIVE: {error}")
            return 2
        for check in checks:
            print(check.line())
        print("not exercised  a continuation that succeeds on a pod and is collected (lane D's loopback test covers it)")
        print("note  sync lags are measured on This Mac from observed progress; they exclude venue-to-observation time (about 1 s)")
        return 0 if all(check.passed for check in checks) else 1
    finally:
        studio.close_windows()


def _installed_control() -> Path:
    from feedbax.desktop.release import AppPaths

    return AppPaths.resolve().control / "service.sock"


if __name__ == "__main__":
    sys.exit(main())
