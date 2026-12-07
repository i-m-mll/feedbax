"""Cut a remote Train midway, resume it from the checkpoint This Mac holds, and compare it with an uninterrupted Train.

Billable: it opens three RunPod machines within a machine budget the owner granted in Studio. Run it only with the
owner's approval, never unattended, and never as part of a test suite. ``--quote`` prints the first quote and stops
before any approval.

Preflight, before any quote: the installed and running Studio are ``--commit``; a Studio window is open, so a deploy
waits; Studio is in budget mode with over an hour left; after the script closes every machine Studio lists as off, no
session is unclosed and the provider lists nothing owned by Feedbax.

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
import re
import shutil
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import httpx
import numpy as np

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.examples import load_shipped_projects

if TYPE_CHECKING:
    from feedbax.contracts.jobs import RunPodMachine
    from feedbax.orchestration.session import ProviderResource

SUBJECT_STEP = "train"
SUBJECT_SEED = 20261206
DEFAULT_UPDATES = 20_000
DEFAULT_INTERVAL = 50
LOSS = ("train_loss",)
APPROVAL_SECONDS = 300
"""An approval waits for the owner's Touch ID, then freezes and stages the project."""
TERMINAL = frozenset({"succeeded", "failed", "stopped", "interrupted", "corrupt"})
MACHINES = ("machine 0", "machine 1", "machine 2")
STOCK_REFUSAL = re.compile(r"no host on CUDA \S+ or newer is free|RunPod has no stock")
"""The quote refusals of ``RunPodAcquisition`` that mean stock vanished, so another quote may succeed."""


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
        sample = time.monotonic(), progress["completed_updates"]
        if self.first is None:
            self.first = sample
        self.last = sample

    def line(self) -> str:
        if self.first is None or self.last is None or self.last[0] <= self.first[0]:
            return "no progress observed"
        seconds = self.last[0] - self.first[0]
        return f"{(self.last[1] - self.first[1]) / seconds:.1f} updates/s over {seconds:.0f} s"


# Studio's HTTP API

class SmokeFailed(RuntimeError):
    pass


class QuoteRefused(SmokeFailed):
    @property
    def stock(self) -> bool:
        return STOCK_REFUSAL.search(str(self)) is not None


class OpeningFailed(SmokeFailed):
    def __init__(self, session: UUID, reason: str, timeline: str) -> None:
        super().__init__(f"Machine {session} did not open: {reason}")
        self.timeline = timeline


class Interrupted(BaseException):
    """A signal asked the smoke to stop; teardown still runs."""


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
    except OSError as error:
        raise SmokeFailed(f"Studio's control socket did not answer: {error!r}") from error
    origin = ready["origin"]
    client = httpx.Client(base_url=origin, headers={"Origin": origin}, timeout=60)
    try:
        exchanged = client.post("/_desktop/exchange", headers={"X-Feedbax-Ticket": ready["ticket"]})
    except httpx.HTTPError as error:
        client.close()
        raise SmokeFailed(f"Studio did not answer the window session for {folder}: {error!r}") from error
    if exchanged.status_code != 204:
        client.close()
        raise SmokeFailed(f"Studio refused the window session for {folder}: HTTP {exchanged.status_code} {exchanged.text}")
    return Window(ready["project"]["id"], client)


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class Studio:
    """The routes the Studio window uses, each on the backend that serves its project."""

    open_window: Callable[[Path], Window]
    poll_seconds: float = 0.5
    deadline_seconds: float = 3600.0
    """How long a wait lasts that names no deadline of its own."""
    windows: dict[str, httpx.Client] = field(default_factory=dict)

    def _call(self, project: str, method: str, path: str, *expected: int, refused=SmokeFailed, **request: Any) -> Any:
        try:
            response = self.windows[project].request(method, path, **request)
        except httpx.HTTPError as error:
            raise SmokeFailed(f"{method} {path}: {error!r}") from error
        if response.status_code not in (expected or (200,)):
            raise refused(f"{method} {path}: HTTP {response.status_code} {response.text}")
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
        return self._call(project, "GET", f"/api/projects/{project}")["revision"]

    def row(self, project: str, step: str) -> dict:
        revision = self.revision(project)
        rows = self._call(project, "GET", f"/api/projects/{project}/train-runs", params={"revision": revision})["rows"]
        (row,) = (row for row in rows if row["key"]["step"] == step)
        return row | {"revision": revision}

    def quote(self, project: str, step: str, target: str, *, continues: str | None = None) -> dict:
        row = self.row(project, step)
        body = {"revision": row["revision"], "run_keys": [row["key"]], "target": target}
        if continues is not None:
            body["continues"] = continues
        return self._call(
            project, "POST", f"/api/projects/{project}/train-runs/quote", refused=QuoteRefused, json=body, timeout=120,
        )

    def approve(self, project: str, quote: dict) -> UUID:
        receipt = self._call(
            project, "POST", f"/api/projects/{project}/train-runs/approve", 202, json={"quote": quote["id"]},
            timeout=APPROVAL_SECONDS,
        )
        return UUID(receipt["session_id"])

    def resume_here(self, project: str, job_id: str, token: str) -> str:
        return self._call(project, "POST", f"/api/jobs/{job_id}/resume", 202, json={"token": token})["job_id"]

    def jobs(self, project: str) -> list[dict]:
        return self._call(project, "GET", "/api/jobs", params={"project": project})["jobs"]

    def job(self, project: str, job_id: str) -> dict | None:
        return next((job for job in self.jobs(project) if job["job_id"] == job_id), None)

    def spending(self, project: str) -> dict | None:
        """How machine spending is approved, and in budget mode what is spent and held."""
        return self._call(project, "GET", "/api/jobs", params={"project": project}).get("spending")

    def sessions(self, project: str) -> dict[UUID, dict]:
        """The app's machines, as the window of ``project`` lists them."""
        listed = self._call(project, "GET", "/api/sessions")
        return {UUID(item["id"]): item for item in listed if item["id"] != "local"}

    def close(self, project: str, session: UUID, *, timeout: float = 60) -> None:
        self._call(project, "POST", f"/api/sessions/{session}/close", 204, timeout=timeout)

    def wait[T](self, what: str, read: Callable[[], T | None], *, until_ms: Callable[[], int | None] | None = None) -> T:
        """Poll ``read`` until it returns a value, until ``until_ms`` (Unix ms, read at each poll), or for
        ``deadline_seconds`` while it gives none."""
        fixed = _now_ms() + int(self.deadline_seconds * 1000)
        while (value := read()) is None:
            limit = (until_ms() if until_ms is not None else None) or fixed
            if _now_ms() > limit:
                raise SmokeFailed(f"Timed out waiting for {what}.")
            time.sleep(self.poll_seconds)
        return value


def outside[T](what: str, read: Callable[[], T]) -> T:
    """``read`` from the app's records or the provider, whose failures are the smoke's."""
    try:
        return read()
    except Exception as error:
        raise SmokeFailed(f"{what}: {type(error).__name__}: {error}") from error


@dataclass(frozen=True)
class Holding:
    """What one session's driver record says it may own at the provider."""

    intent: str
    venue: ProviderResource | None
    closed: bool


def driver_holdings(controller: Path) -> dict[UUID, Holding]:
    """The sessions of the session driver rooted at ``controller``, read without taking ownership of them."""
    from feedbax.orchestration.session import session_records

    if not (controller / "sessions.sqlite3").is_file():
        return {}
    return {
        record.launch.request.id: Holding(record.launch.intent, record.venue, record.phase == "closed")
        for record in session_records(controller)
    }


def driver_publications(controller: Path, session: UUID, attempt: str) -> dict[int, float]:
    """The machine's publication time of each checkpoint of ``attempt``, from the events the session driver rooted at
    ``controller`` recorded, read without taking ownership of them."""
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(f"{(controller / 'sessions.sqlite3').as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute(
            """SELECT json_extract(event, '$.data.key'), json_extract(event, '$.time') FROM session_events
               WHERE session=? AND json_extract(event, '$.job_id')=? AND json_extract(event, '$.kind')='publication'""",
            (str(session), attempt),
        ).fetchall()
    return {int(key.removeprefix("checkpoint:")): float(at) for key, at in rows if key.startswith("checkpoint:")}


@dataclass(frozen=True)
class Machines:
    """The provider, seen from This Mac, for what Studio deliberately does not do: delete a machine mid-Train, and
    list what remains. It reads the app's session records and never writes them."""

    holdings: Callable[[], Mapping[UUID, Holding]]
    remove: Callable[[ProviderResource], None]
    inventory: Callable[[], Sequence[ProviderResource]]
    publications: Callable[[UUID, str], Mapping[int, float]]
    """When the session's machine published each checkpoint of an attempt, by update, in its Unix seconds, as far as
    This Mac observed its events."""
    tries: int = 3
    retry_seconds: float = 5.0

    def delete(self, resource: ProviderResource) -> None:
        """Delete ``resource`` and confirm through the inventory that it is gone, trying up to ``tries`` times."""
        errors = []
        for attempt in range(self.tries):
            if attempt:
                time.sleep(self.retry_seconds)
            try:
                self.remove(resource)
            except Exception as error:
                errors.append(f"{type(error).__name__}: {error}")
            try:
                present = any((item.kind, item.id) == (resource.kind, resource.id) for item in self.inventory())
            except Exception as error:
                errors.append(f"inventory: {type(error).__name__}: {error}")
                continue
            if not present:
                return
        raise SmokeFailed(f"{resource.kind} {resource.id} remains after {self.tries} deletions: {'; '.join(errors)}")

    def end(self, session: UUID) -> None:
        """Delete the session's machine at the provider, without Stop and without the Host's Close."""
        holding = outside("The session records", self.holdings).get(session)
        if holding is None or holding.venue is None:
            raise SmokeFailed(f"Session {session} has no machine.")
        self.delete(holding.venue)

    def remaining(self, sessions: Sequence[UUID]) -> tuple[ProviderResource, ...]:
        """The provider resources of ``sessions`` that still exist, machines first. A session with no driver record
        owns nothing."""
        holdings = outside("The session records", self.holdings)
        intents = {holdings[session].intent for session in sessions if session in holdings}
        owned = [item for item in outside("The provider inventory", self.inventory) if item.intent in intents]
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


# Preflight

@dataclass(frozen=True)
class Installation:
    """The installed Studio, as the deploy sees it."""

    installed_commit: Callable[[], str]
    serving_commit: Callable[[], str]
    window_open: Callable[[], bool]
    """Whether a Studio window is open, which makes a deploy wait to install."""


def preflight(
    studio: Studio, project: str, machines: Machines, installation: Installation, *, commit: str,
    settle_seconds: float = 180,
) -> None:
    """Refuse to quote anything unless Studio is ``commit``, stays so while the smoke runs, spends within a budget
    with over an hour left, and nothing of an earlier run is open. A machine still closing is awaited first."""
    problems = []
    settled = _now_ms() + int(settle_seconds * 1000)
    try:
        studio.wait(
            "machines that are closing to close",
            lambda: True if all(machine["state"] != "closing" for machine in studio.sessions(project).values()) else None,
            until_ms=lambda: settled,
        )
    except SmokeFailed as error:
        problems.append(str(error))
    for what, read in (("installed", installation.installed_commit), ("running", installation.serving_commit)):
        if not (found := read()).startswith(commit):
            problems.append(f"the {what} Studio is {found[:12]}, not {commit}")
    if not installation.window_open():
        problems.append("no Studio window is open, so a deploy could replace Studio during the smoke")
    spending = studio.spending(project) or {"mode": "none"}
    if spending["mode"] != "budget":
        problems.append(f"Studio's machine spending is {spending['mode']}, not a budget")
    elif spending["expires_at_ms"] - _now_ms() <= 3_600_000:
        problems.append("Studio's machine budget ends within an hour")
    for session, machine in studio.sessions(project).items():
        if machine["state"] == "off":
            try:
                studio.close(project, session)
            except SmokeFailed as error:
                problems.append(f"closing machine {session}, which is off: {error}")
    if listed := [f"{session} ({machine['state']})" for session, machine in studio.sessions(project).items() if machine["state"] != "off"]:
        problems.append(f"Studio lists machines that are not off: {', '.join(listed)}")
    if unclosed := [str(session) for session, holding in outside("The session records", machines.holdings).items() if not holding.closed]:
        problems.append(f"sessions are not closed: {', '.join(unclosed)}")
    if owned := [f"{item.kind} {item.id}" for item in outside("The provider inventory", machines.inventory) if item.intent is not None]:
        problems.append(f"the provider lists resources owned by Feedbax: {', '.join(owned)}")
    if problems:
        raise SmokeFailed("Preflight: " + "; ".join(problems) + ".")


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
    k2: int | None = None
    second_sync: Check | None = None
    second_held: tuple[int, ...] | None = None
    continuation: dict[int, Checkpoint] | None = None
    third_held: tuple[int, ...] | None = None
    here: dict[int, Checkpoint] | None = None
    lost: list[Lost] = field(default_factory=list)
    """Each cut's, in order."""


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
            raise SmokeFailed("The smoke is stopping.")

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
            raise SmokeFailed("Studio's machine spending is not a budget.")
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
                    raise SmokeFailed(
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
                    raise SmokeFailed(f"Attempt {job['job_id']} ended {job['status']}: {job.get('reason')}")
                return job["job_id"]
        return None

    def _acquire(self, name: str, project: str, *, continues: str | None = None) -> tuple[UUID, str]:
        """Quote and approve ``name`` until it opens and its Train appears; the session and the attempt."""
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
            session = self._approve(name, project, quote, settle=attempt > 0)
            try:
                train = self._on_machine(session, project, f"the Train on {name}", lambda: self._new_train(project, known, continues))
            except OpeningFailed as failed:
                self.log(f"{name}: {failed}\n{failed.timeline}")
                tries.append(str(failed))
                with self._approval:
                    self._unopened.add(name)
                continue
            machine = self.studio.sessions(project).get(session, {})
            self.log(f"{name}: machine {session} opened:\n{opening_timeline(machine)}")
            return session, train
        raise SmokeFailed(f"{name} did not open in {self.timing.tries} tries: " + " | ".join(tries))

    def _collected(self, project: str, attempt: str, rate: Rate) -> dict | None:
        job = self.studio.job(project, attempt)
        if job is None:
            return None
        rate.observe(job)
        if job["status"] in TERMINAL - {"succeeded"}:
            raise SmokeFailed(f"Attempt {attempt} ended {job['status']}: {job.get('reason')}")
        return job if job["status"] == "succeeded" else None

    def _cut(
        self, name: str, project: str, store: Path, attempt: str, session: UUID, *, origin: int, after: int,
    ) -> tuple[int, Check]:
        """End ``session`` once This Mac holds a checkpoint of ``attempt``, which starts at update ``origin``, at
        ``after`` or later, right after a poll that saw the Train's progress advance: the machine was running then,
        and every publication before that poll was observed. Return the update the interrupted attempt is held at,
        and the check that every checkpoint published ``sync_bound_seconds`` before the deletion is held."""
        sync = SyncLog()
        rate = Rate()

        def ready() -> tuple[int, int] | None:
            job = self.studio.job(project, attempt)
            if job is None:
                return None
            if job["status"] in TERMINAL:
                raise SmokeFailed(f"Attempt {attempt} was {job['status']} before the cut: {job.get('reason')}")
            if job["status"] != "running":
                return None
            rate.observe(job)
            progressed = (job.get("progress") or {}).get("completed_updates", origin)
            held = self.held(store, attempt)
            advanced = sync.observe(time.time(), progressed, held)
            reached = [update for update in held if update >= after]
            return (max(reached), max(progressed, *held)) if reached and advanced else None

        held, progressed = self._on_machine(session, project, f"a held checkpoint at {after} or later", ready)
        deleted = time.time()
        self.machines.end(session)
        self.log(f"{name}: ended the machine at the provider, holding {held} of {progressed} updates; the Train ran {rate.line()}.")

        def interrupted() -> dict | None:
            job = self.studio.job(project, attempt)
            if job is not None and job["status"] in TERMINAL - {"interrupted"}:
                raise SmokeFailed(f"Attempt {attempt} ended {job['status']} after the cut: {job.get('reason')}")
            return job if job is not None and job["status"] == "interrupted" and job["can_resume"] else None

        self._on_machine(session, project, "the interrupted attempt", interrupted)
        kept = self.held(store, attempt)
        at = max(kept)
        if at < held:
            raise SmokeFailed(f"The interrupted attempt is held at {at}, but This Mac held {held} before the cut.")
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
        last = (job.get("progress") or {}).get("total_updates")
        held = self.held(store, attempt)
        if last is None or max(held, default=None) != last:
            raise SmokeFailed(f"Control was collected with checkpoints through {max(held, default=None)}, not the Train's last update {last}.")
        self.control = ControlResult(attempt, self.checkpoints(store, attempt))

    def _cut_arm(self, project: str, store: Path) -> None:
        result = self.cut
        session, first = self._acquire("machine 1", project)
        result.k, result.first_sync = self._cut("cut 1", project, store, first, session, origin=0, after=2 * self.interval)
        self.studio.close(project, session)
        result.before = self.checkpoints(store, first)
        k = result.k
        session, second = self._acquire("machine 2", project, continues=first)
        result.k2, result.second_sync = self._cut("cut 2", project, store, second, session, origin=k, after=k + 2 * self.interval)
        self.studio.close(project, session)
        result.second_held = self.held(store, second)
        result.continuation = self.checkpoints(store, second)
        third = self.studio.resume_here(project, second, "remote-resume-smoke-here")
        rate = Rate()
        until = _now_ms() + int(self.timing.this_mac_seconds * 1000)
        self._wait("the resume on This Mac", lambda: self._collected(project, third, rate), until_ms=lambda: until)
        self.log(f"This Mac: the Train ran {rate.line()}.")
        result.third_held = self.held(store, third)
        result.here = self.checkpoints(store, third)

    def _arm(self, name: str, body: Callable[[], None]) -> None:
        try:
            body()
        except SmokeFailed as error:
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
        except SmokeFailed as error:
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
        if cut.second_held is None or cut.continuation is None or cut.k is None:
            checks.append(Check.unavailable("new machine: resume", no_cut))
        else:
            new = [first_publication(cut.second_held, at=cut.k, interval=self.interval)]
            if reference is None:
                new.append(Check.unavailable("new machine: agreement with control", no_control))
            else:
                new += resume_checks("new machine", reference, cut.continuation, at=cut.k, interval=self.interval,
                                     bound=self.bounds.same_gpu, judged=agrees)
            agrees = agrees and all(check.verdict == "pass" for check in new)
            checks += new
        if cut.third_held is None or cut.here is None or cut.k2 is None:
            checks.append(Check.unavailable("This Mac: resume", no_cut))
            return baseline, tuple(checks)
        checks.append(first_publication(cut.third_held, at=cut.k2, interval=self.interval))
        if reference is None:
            checks.append(Check.unavailable("This Mac: agreement with control", no_control))
            return baseline, tuple(checks)
        here, end, k2, bound = cut.here, max(reference), cut.k2, self.bounds.first_loss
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

    def _listing(self, projects: set[str]) -> dict[UUID, dict]:
        listed: dict[UUID, dict] = {}
        for project in projects:
            try:
                listed |= self.studio.sessions(project)
            except SmokeFailed as error:
                self.log(f"Teardown: listing machines: {error}")
        return listed

    def teardown(self) -> list[str]:
        """Close every session and delete at the provider whatever remains; each step runs whatever the previous
        one met. Returns what remains at the provider, as failures."""
        self.tearing_down = True
        self._stop.set()
        with self._approval:
            sessions = dict(self.sessions)
        if not sessions:
            return []
        projects = set(sessions.values())
        deadline = time.monotonic() + self.timing.queue_seconds
        while True:
            listed = self._listing(projects)
            queued = [session for session in sessions if listed.get(session, {}).get("state") == "queued"]
            if not queued or time.monotonic() >= deadline:
                break
            time.sleep(self.studio.poll_seconds)
        if queued:
            self.log(f"Teardown: still queued after {self.timing.queue_seconds:g} s: {', '.join(map(str, queued))}")
        for session, project in sessions.items():
            if (machine := listed.get(session)) is None:
                self.log(f"Teardown: Studio does not list machine {session}.")
                continue
            opening = machine["state"] == "opening"
            try:
                self.studio.close(project, session, timeout=self.timing.close_opening_seconds if opening else self.timing.close_seconds)
            except SmokeFailed as error:
                self.log(f"Teardown: closing {session}: {error}")
        try:
            for resource in self.machines.remaining(tuple(sessions)):
                self.log(f"Teardown: deleting {resource.kind} {resource.id} at the provider; its uncollected results are lost.")
                try:
                    self.machines.delete(resource)
                except SmokeFailed as error:
                    self.log(f"Teardown: {error}")
            still = self.machines.remaining(tuple(sessions))
        except SmokeFailed as error:
            return [f"Teardown could not check the provider: {error}. Check RunPod now."]
        if still:
            return [f"Provider resources remain: {', '.join(f'{item.kind} {item.id}' for item in still)}. Delete them now."]
        self.log(f"No machine or secret remains of {len(sessions)} sessions.")
        return []


@contextmanager
def signals_tear_down(smoke: Smoke) -> Iterator[None]:
    """While the smoke runs, SIGTERM, SIGHUP and SIGINT stop it and run its teardown; during teardown they wait."""
    def interrupt(number: int, _frame: Any) -> None:
        if not smoke.tearing_down:
            raise Interrupted(signal.Signals(number).name)

    numbers = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    previous = {number: signal.signal(number, interrupt) for number in numbers}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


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
    from feedbax.desktop.release import AppPaths
    from feedbax.desktop.remote_runs import runpod_credentials, runpod_root, studio_ssh_identity
    from feedbax.orchestration.runpod import SubprocessRunPodTransport
    from feedbax.orchestration.runpod_session_provider import RunPodAcquisition

    paths = AppPaths.resolve()
    machine = read_machines(paths.settings).machines.get(target)
    if machine is None:
        raise SmokeFailed(f"Studio has no machine {target}. Add one in Studio or with `feedbax runpod machines --add`.")
    check_smoke_machine(machine)
    api_key = runpod_credentials(_installed_release()).read()
    if not api_key:
        raise SmokeFailed("Studio has no RunPod account. Connect one with `feedbax runpod connect`.")
    root = runpod_root(paths)
    acquisition = RunPodAcquisition(
        root / "provider", SubprocessRunPodTransport(), api_key=api_key, identity=studio_ssh_identity(paths),
    )
    controller = root / "controller"
    return Machines(
        partial(driver_holdings, controller), acquisition.remove, acquisition.inventory, partial(driver_publications, controller),
    )


INSTALLED_APP = Path.home() / "Applications" / "Feedbax Studio.app"


def _installed_release():
    from feedbax.desktop.release import Release

    return Release.load(INSTALLED_APP / "Contents")


def installed_studio(control: Path) -> Installation:
    """The installed app's release, its running service, and its windows, read as the deploy reads them."""
    from feedbax.desktop.control import call_control

    def serving() -> str:
        try:
            return call_control(control, "health")["runtime"]["source_commit"]
        except OSError as error:
            raise SmokeFailed(f"Studio's control socket did not answer: {error!r}") from error

    def window_open() -> bool:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "desktop"))
        from install import gui_processes

        return bool(gui_processes(INSTALLED_APP))

    return Installation(lambda: _installed_release().document["source_commit"], serving, window_open)


def _commit(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{7,40}", value):
        raise argparse.ArgumentTypeError("a commit of 7 to 40 lowercase hex digits")
    return value


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", type=Path, help="the running Studio app's private control socket; by default the installed app's")
    parser.add_argument("--venue", required=True, help="runpod:<machine>, a machine added in Studio or with `feedbax runpod machines --add`")
    parser.add_argument("--workdir", type=Path, required=True, help="a folder for the project copies and their Stores; Studio must be able to open them")
    parser.add_argument("--commit", type=_commit, help="the commit the installed and running Studio must be; required unless --quote")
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
    control = arguments.control or _installed_control()
    studio = Studio(lambda folder: open_window(control, folder))
    try:
        if arguments.quote:
            folder = arguments.workdir / "control"
            copy_project(subject, folder)
            print(json.dumps(studio.quote(studio.open(folder), arguments.step, target), indent=2))
            return 0
        machines = runpod_machines(target)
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


def _installed_control() -> Path:
    from feedbax.desktop.release import AppPaths

    return AppPaths.resolve().control / "service.sock"


if __name__ == "__main__":
    sys.exit(main())
